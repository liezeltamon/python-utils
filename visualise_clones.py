# %%
"""
Clone Visualisation Module

Tools for inspecting V(D)J clone calling:

1) Distance QC
   - plot_distance_distributions:
       * Computes Hamming distances within clones and between clones
       * Visualises both as:
           - left half: violin (distribution)
           - right half: boxplot (median/IQR) with jittered points
           - horizontal red line at max_distance
       * QC goal:
           - within-clone distances mostly ≤ max_distance
           - between-clone distances > max_distance

2) Graph-based visualisation (sequence similarity)
   - build_sequence_graph_by_clone:
       * Vertices = sequences (collapsed identical or per-cell)
       * Edges    = pairs of sequences with Hamming distance ≤ max_distance
       * Hamming distance uses only sequences (clone IDs are not used)
       * Optional: restrict to top N clones by number of cells
   - draw_graph_by_clone:
       * Node colour = clone_id
       * Node size   = n_cells (collapsed count)
       * Node label  = clone_id
       * Legend      = clone colour mapping

3) Pie-node visualisation
   - draw_graph_with_pie_nodes:
       * Uses same graph + node_df
       * Nodes are drawn as pies (categorical metadata) or coloured circles
         (numeric metadata) instead of plain dots.
       * Legend      = metadata category colours (or colourbar for numeric).

Typical usage:

    from clone_vis import (
        plot_distance_distributions,
        build_sequence_graph_by_clone,
        draw_graph_by_clone,
        draw_graph_with_pie_nodes,
    )

    # df has: sequence_alignment, clone_id, sample_id, ...
    plot_distance_distributions(
        df,
        sequence_col="sequence_alignment",
        clone_col="clone_id",
        max_distance=1,
    )

    g, node_df = build_sequence_graph_by_clone(
        df,
        sequence_col="sequence_alignment",
        clone_col="clone_id",
        max_distance=1,
        collapse_identical=True,
        meta_col="sample_id",
        top_n_clones=50,  # or None for all clones
    )

    draw_graph_by_clone(g, out_path="clone_graph.png")

    draw_graph_with_pie_nodes(
        g,
        node_df,
        meta_list_col="meta_list",
        meta_is_numeric=False,
        out_path="clone_graph_pies.png",
    )
"""

import numpy as np
import pandas as pd
import Levenshtein
from collections import Counter
from typing import List, Tuple, Optional

import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.patches import Wedge, Circle
from matplotlib.lines import Line2D

from graph_tool.all import Graph, sfdp_layout

# ----------------------------------------------------------------------
# Basic helper
# ----------------------------------------------------------------------

def single_pair_distance(s1: str, s2: str, metric: str) -> Optional[float]:
    """
    Calculates distance for a single pair based on the metric.
    Returns None if distance > max_distance (or if Hamming fails length check).
    """
    if metric == "hamming":
        if len(s1) != len(s2):
        #    raise ValueError("Hamming distance requires equal-length strings.")
            # The downstream functions rely on skipping pairs with mismatched lengths.
            return None
        return float(sum(c1 != c2 for c1, c2 in zip(s1, s2)))
        
    elif metric == "levenshtein":
        # Use Levenshtein library for fast single-pair calculation
        return float(Levenshtein.distance(s1, s2))
        
    else:
        raise ValueError(f"Unknown metric: {metric}.")

# ----------------------------------------------------------------------
# 1) Distance QC: within-clone vs between-clone histograms
# ----------------------------------------------------------------------

def plot_distance_distributions(
    df: pd.DataFrame,
    sequence_col: str = "sequence_alignment",
    clone_col: str = "clone_id",
    max_between_pairs: int = 20000,
    max_distance: int = 1,
    metric: str = "hamming",
    out_path: Optional[str] = None,
) -> None:
    """
    QC plot for Hamming distance distributions:
        - within clones
        - between clones

    For clone-calling sanity check:
      - You want WITHIN-clone distances mostly <= max_distance
      - You want BETWEEN-clone distances > max_distance

    Visual style (per group):
        - left half: violin (distribution)
        - right half: boxplot (median/IQR)
        - jittered points over the box side
        - horizontal line at y = max_distance
    """

    # Clean up and ensure string
    df = df.dropna(subset=[sequence_col, clone_col]).copy()
    df[sequence_col] = df[sequence_col].astype(str)
    df[clone_col] = df[clone_col].astype(str)

    # ---------------------------------------------------------------
    # Within-clone distances
    # ---------------------------------------------------------------
    within_dists = []

    for _, sub in df.groupby(clone_col):
        seqs = sub[sequence_col].tolist()
        if len(seqs) < 2:
            continue
        n = len(seqs)
        for i in range(n):
            for j in range(i + 1, n):
                s1, s2 = seqs[i], seqs[j]
                if len(s1) != len(s2):
                    continue
                d = single_pair_distance(s1, s2, metric=metric)
                within_dists.append(d)

    within_dists = np.array(within_dists, dtype=float)

    # ---------------------------------------------------------------
    # Between-clone distances (sampled)
    # ---------------------------------------------------------------
    rep_df = df.drop_duplicates(subset=[clone_col])
    rep_seqs = rep_df[sequence_col].tolist()
    m = len(rep_seqs)

    between_pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]

    if len(between_pairs) > max_between_pairs:
        idxs = np.random.choice(len(between_pairs), size=max_between_pairs, replace=False)
        between_pairs = [between_pairs[k] for k in idxs]

    between_dists = []
    for i, j in between_pairs:
        s1, s2 = rep_seqs[i], rep_seqs[j]
        if len(s1) != len(s2):
            continue
        d = single_pair_distance(s1, s2, metric=metric)
        between_dists.append(d)

    between_dists = np.array(between_dists, dtype=float)

    # ---------------------------------------------------------------
    # Prepare data for plotting
    # ---------------------------------------------------------------
    data = []
    labels = []

    if len(within_dists) > 0:
        data.append(within_dists)
        labels.append("Within clones")

    if len(between_dists) > 0:
        data.append(between_dists)
        labels.append("Between clones")

    if not data:
        raise ValueError("No distance data available to plot.")

    n_groups = len(data)
    base_positions = np.arange(1, n_groups + 1)

    # positions for each component: violin slightly left, box + jitter slightly right
    violin_positions = base_positions - 0.15
    box_positions = base_positions + 0.15

    # ---------------------------------------------------------------
    # Plot: half violin, half box, with jittered points
    # ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))

    # Violin plots (left side)
    vp = ax.violinplot(
        data,
        positions=violin_positions,
        showmeans=True,
        showextrema=True,
        showmedians=False,
        widths=0.25,
    )
    for pc in vp['bodies']:
        pc.set_alpha(0.5)

    # Boxplots (right side)
    bp = ax.boxplot(
        data,
        positions=box_positions,
        widths=0.2,
        patch_artist=True,
        showmeans=True,
        manage_ticks=False,
    )
    for patch in bp['boxes']:
        patch.set_alpha(0.7)

    # Jittered points on the box side
    rng = np.random.default_rng()
    for x_pos, vals in zip(box_positions, data):
        if len(vals) == 0:
            continue
        x_jitter = x_pos + rng.normal(loc=0.0, scale=0.03, size=len(vals))
        ax.scatter(
            x_jitter,
            vals,
            s=8,
            alpha=0.4,
            color="black",
            zorder=3,
        )

    # Horizontal line at y = max_distance (your clone-calling cutoff)
    cutoff_line = ax.axhline(
        y=max_distance,
        color="red",
        linestyle="--",
        linewidth=1,
        label=f"max_distance = {max_distance}",
    )

    # X labels centered between violin and box
    ax.set_xticks(base_positions)
    ax.set_xticklabels(labels, rotation=0)

    ax.set_ylabel("Hamming distance")
    ax.set_title("Within vs between distance distributions")

    # QC numbers
    n_between_le = int(np.sum(between_dists <= max_distance)) if len(between_dists) > 0 else 0
    n_within_gt = int(np.sum(within_dists > max_distance)) if len(within_dists) > 0 else 0
    max_within = float(np.max(within_dists)) if len(within_dists) > 0 else float("nan")

    subtitle = (
        f"Between ≤ {max_distance}: {n_between_le} pairs; "
        f"Within > {max_distance}: {n_within_gt} pairs; "
        f"max(within) = {max_within:.1f}"
    )
    ax.text(
        0.02,
        0.98,
        subtitle,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )

    # Legend: only max_distance line, on the left
    ax.legend(
        handles=[cutoff_line],
        loc="upper left",
        frameon=False,
    )

    plt.tight_layout()

    if out_path is None:
        plt.show()
    else:
        plt.savefig(out_path, dpi=150)
        plt.close(fig)

    # Also print QC numbers to the console/log
    print(f"[distance QC] Between-clone pairs with distance ≤ {max_distance}: {n_between_le}")
    print(f"[distance QC] Within-clone pairs with distance > {max_distance}: {n_within_gt}")
    print(f"[distance QC] Max within-clone distance: {max_within:.1f}")

# ----------------------------------------------------------------------
# 2) Graph-based visualisation: normal nodes
# ----------------------------------------------------------------------

def _majority_clone(clones: List[str]) -> Tuple[str, str]:
    """
    Given a list of clone IDs, return:
        - majority clone_id
        - summary string "cloneA:3,cloneB:1,..."
    """
    if not clones:
        return "NA", "NA"
    c = Counter(clones)
    maj = c.most_common(1)[0][0]
    summary = ",".join(f"{k}:{v}" for k, v in c.items())
    return maj, summary


def build_sequence_graph_by_clone(
    df: pd.DataFrame,
    sequence_col: str = "sequence_alignment",
    clone_col: str = "clone_id",
    max_distance: int = 1,
    collapse_identical: bool = True,
    meta_col: Optional[str] = None,
    top_n_clones: Optional[int] = None,
    metric: str = "hamming",
) -> Tuple[Graph, pd.DataFrame]:
    """
    Build a graph-tool Graph where:
        - vertices represent sequences (collapsed or per-row)
        - edges connect sequences with Hamming distance <= max_distance
        - vertex properties:
            - sequence (string)
            - clone_id (string)
            - n_cells (int)
            - clone_rank (int)   <-- NEW: global rank by clone size
        - optional meta_list per vertex (list of metadata values), if meta_col given
    """

    # Drop rows without sequence or clone ID
    df = df.dropna(subset=[sequence_col, clone_col]).copy()
    df[sequence_col] = df[sequence_col].astype(str)
    df[clone_col] = df[clone_col].astype(str)
    if meta_col is not None:
        df[meta_col] = df[meta_col].astype(str)

    # --- NEW: global clone ranking from value_counts (before any filtering)
    global_clone_counts = df[clone_col].value_counts()
    # rank 0 = biggest clone, 1 = second, etc.
    global_clone_rank = {clone_id: rank for rank, clone_id in enumerate(global_clone_counts.index)}

    # Optionally restrict to top N clones by cell count (still using global ordering)
    if top_n_clones is not None:
        top_clones = global_clone_counts.head(top_n_clones).index
        df = df[df[clone_col].isin(top_clones)].copy()

    # ------------------------------------------------------------------
    # Define vertices
    # ------------------------------------------------------------------
    if collapse_identical:
        agg_dict = {clone_col: list}
        if meta_col is not None:
            agg_dict[meta_col] = list

        grouped = (
            df.groupby(sequence_col)
              .agg(agg_dict)
              .reset_index()
        )

        grouped = grouped.rename(columns={clone_col: "clone_list"})
        grouped["n_cells"] = grouped["clone_list"].apply(len)

        # majority clone + summary
        grouped["clone_id"], grouped["clone_summary"] = zip(
            *grouped["clone_list"].apply(_majority_clone)
        )

        # meta_list if provided
        if meta_col is not None:
            grouped = grouped.rename(columns={meta_col: "meta_list"})
        else:
            grouped["meta_list"] = [[] for _ in range(len(grouped))]

        node_df = grouped[[sequence_col, "n_cells", "clone_id", "clone_summary", "meta_list"]].copy()

    else:
        # one node per row
        node_df = df[[sequence_col, clone_col]].copy()
        node_df["n_cells"] = 1
        node_df["clone_summary"] = node_df[clone_col]
        node_df = node_df.rename(columns={clone_col: "clone_id"})

        if meta_col is not None:
            node_df["meta_list"] = df[meta_col].apply(lambda x: [x])
        else:
            node_df["meta_list"] = [[] for _ in range(len(node_df))]

    # ------------------------------------------------------------------
    # Build graph-tool Graph and attach vertex properties
    # ------------------------------------------------------------------
    g = Graph(directed=False)

    v_sequence = g.new_vertex_property("string")
    v_clone = g.new_vertex_property("string")
    v_ncells = g.new_vertex_property("int")
    v_clonerank = g.new_vertex_property("int")   # <-- NEW

    vertices = []
    seqs = node_df[sequence_col].tolist()

    for _, row in node_df.iterrows():
        v = g.add_vertex()
        cid = row["clone_id"]

        v_sequence[v] = row[sequence_col]
        v_clone[v] = cid
        v_ncells[v] = int(row["n_cells"])
        # clone_rank from global ranking (fallback to large rank if missing, just in case)
        v_clonerank[v] = int(global_clone_rank.get(cid, 10**9))

        vertices.append(v)

    g.vp["sequence"] = v_sequence
    g.vp["clone_id"] = v_clone
    g.vp["n_cells"] = v_ncells
    g.vp["clone_rank"] = v_clonerank  # <-- NEW

    # ------------------------------------------------------------------
    # Add edges based on Hamming distance (sequence-only, clone-agnostic)
    # ------------------------------------------------------------------
    n = len(vertices)
    for i in range(n):
        si = seqs[i]
        for j in range(i + 1, n):
            sj = seqs[j]
            if len(si) != len(sj):
                continue
            d = single_pair_distance(si, sj, metric=metric)
            if d <= max_distance:
                g.add_edge(vertices[i], vertices[j])

    return g, node_df

def draw_graph_by_clone(
    g: Graph,
    out_path: str = "sequence_graph_by_clone.png",
    label_font_size: int = 10,
) -> None:
    """
    Draw the sequence graph with normal nodes using matplotlib:

    - Node colour = clone_id (stable across top_n_clones, based on global rank)
    - Node size   = n_cells
    - Node label  = clone_id
    - Legend      = clone ID → colour mapping, ordered by global clone size
    """

    # Layout
    pos = sfdp_layout(g)

    # Extract positions
    vertex_positions = {}
    for v in g.vertices():
        x, y = pos[v]
        vertex_positions[int(v)] = (float(x), float(y))

    v_clone = g.vp["clone_id"]
    v_ncells = g.vp["n_cells"]
    v_clonerank = g.vp["clone_rank"]  # <-- NEW

    # ------------------------------------------------------------------
    # Determine clone order and colours based on global clone_rank
    # ------------------------------------------------------------------
    # collect minimal rank per clone_id (should be identical for all nodes of a clone)
    clone_rank_map = {}
    for v in g.vertices():
        cid = v_clone[v]
        r = int(v_clonerank[v])
        if cid not in clone_rank_map or r < clone_rank_map[cid]:
            clone_rank_map[cid] = r

    # clone_vals ordered from smallest rank (most abundant) to largest
    clone_vals = [c for c, _ in sorted(clone_rank_map.items(), key=lambda x: x[1])]

    # fixed tab20 palette (no dependence on number of clones)
    cmap = cm.get_cmap("tab20")
    color_map = {cid: cmap(rank % cmap.N) for cid, rank in clone_rank_map.items()}

    # collect arrays for plotting
    xs, ys, colors, sizes, labels = [], [], [], [], []

    for v in g.vertices():
        idx = int(v)
        x, y = vertex_positions[idx]
        xs.append(x)
        ys.append(y)
        labels.append(v_clone[v])

    # sizes based on n_cells
    ncells = np.array([v_ncells[v] for v in g.vertices()], dtype=float)
    sizes = 50 + 200 * (ncells - ncells.min()) / max(1, (ncells.max() - ncells.min()))

    for v in g.vertices():
        colors.append(color_map[v_clone[v]])

    fig, ax = plt.subplots(figsize=(8, 8))

    # Draw edges
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        x1, y1 = vertex_positions[u]
        x2, y2 = vertex_positions[v]
        ax.plot([x1, x2], [y1, y2], linewidth=0.5, color="lightgray", zorder=1)

    # Draw nodes
    ax.scatter(xs, ys, s=sizes, c=colors, edgecolors="black", linewidths=0.5, zorder=2)

    # Labels
    for (x, y, lab) in zip(xs, ys, labels):
        ax.text(x, y, lab, ha="center", va="center", fontsize=label_font_size, zorder=3)

    ax.set_aspect("equal")
    ax.axis("off")

    # Legend ordered by global clone size
    handles = []
    for clone in clone_vals:
        handles.append(
            Line2D(
                [0], [0],
                marker="o",
                color="w",
                markerfacecolor=color_map[clone],
                markersize=8,
                label=clone,
            )
        )

    ax.legend(
        handles=handles,
        title="Clone ID (largest → smallest)",
        loc="upper right",
        bbox_to_anchor=(1.3, 1.0),
        frameon=False,
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

# ----------------------------------------------------------------------
# 3) Graph with pie nodes
# ----------------------------------------------------------------------

def draw_graph_with_pie_nodes(
    g: Graph,
    node_df: pd.DataFrame,
    sequence_col: str = "sequence_alignment",
    meta_list_col: str = "meta_list",
    meta_is_numeric: bool = False,
    out_path: str = "sequence_graph_pies.png",
    node_base_size: float = 0.05,
    label_font_size: int = 8,
) -> None:
    """
    Draw a graph-like plot where nodes are pie charts (or coloured circles).

    Assumptions
    -----------
    - Vertices in `g` were added in the same order as node_df rows
      (true for build_sequence_graph_by_clone).
    - node_df contains:
        - sequence_col
        - "n_cells"
        - "clone_id"
        - meta_list_col: list of metadata values per node

    Parameters
    ----------
    g : graph_tool.Graph
        Graph built from sequences (edges based on Hamming distance).
    node_df : pd.DataFrame
        Per-vertex table aligned with graph vertices.
    sequence_col : str
        Column name for sequence ID (only used for sanity).
    meta_list_col : str
        Column in node_df that stores a list of metadata values per node.
        - If meta_is_numeric=False: treated as categorical for pie slices.
        - If meta_is_numeric=True: numeric, mean used for colour.
    meta_is_numeric : bool
        If True: each node is a solid circle coloured by mean(meta).
        If False: node is a pie chart with slice proportions by category.
    out_path : str
        Output image file (e.g., "graph_pies.png").
    node_base_size : float
        Base radius multiplier for node size (scaled by log(n_cells+1)).
    label_font_size : int
        Font size for clone_id labels.
    """

    # Layout from graph-tool
    pos = sfdp_layout(g)

    # vertex index -> (x, y)
    vertex_positions = {}
    for v in g.vertices():
        x, y = pos[v]
        vertex_positions[int(v)] = (float(x), float(y))

    # Prepare figure
    fig, ax = plt.subplots(figsize=(8, 8))

    # ---------------------------------------------------------------
    # Draw edges
    # ---------------------------------------------------------------
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        x1, y1 = vertex_positions[u]
        x2, y2 = vertex_positions[v]
        ax.plot([x1, x2], [y1, y2], linewidth=0.5, color="lightgray", zorder=1)

    node_df = node_df.reset_index(drop=True)

    # n_cells to scale node size
    n_cells_arr = node_df["n_cells"].to_numpy(dtype=float)
    n_cells_arr[n_cells_arr <= 0] = 1.0
    size_scale = np.log1p(n_cells_arr)  # log scaling

    # ---------------------------------------------------------------
    # Prepare colour mapping based on metadata
    # ---------------------------------------------------------------
    if meta_is_numeric:
        # numeric: colour by mean
        means = []
        for vals in node_df[meta_list_col]:
            if isinstance(vals, (list, tuple, np.ndarray)):
                if len(vals) == 0:
                    means.append(np.nan)
                else:
                    means.append(np.mean(pd.to_numeric(vals)))
            else:
                means.append(float(vals))
        means = np.array(means, dtype=float)

        finite_mask = np.isfinite(means)
        if finite_mask.any():
            vmin, vmax = means[finite_mask].min(), means[finite_mask].max()
            if vmin == vmax:
                vmin -= 0.5
                vmax += 0.5
            normed = (means - vmin) / (vmax - vmin)
        else:
            normed = np.zeros_like(means)
        cmap = plt.cm.viridis

    else:
        # categorical: one colour per category
        all_cats = []
        for vals in node_df[meta_list_col]:
            if isinstance(vals, (list, tuple, np.ndarray)):
                all_cats.extend(vals)
            else:
                all_cats.append(vals)
        all_cats = [c for c in all_cats if c is not None and c == c]
        unique_cats = sorted(set(all_cats))
        cmap = plt.cm.tab20
        cat_to_color = {cat: cmap(i % cmap.N) for i, cat in enumerate(unique_cats)}

    # ---------------------------------------------------------------
    # Draw nodes
    # ---------------------------------------------------------------
    for idx, row in node_df.iterrows():
        x, y = vertex_positions[idx]
        radius = node_base_size * size_scale[idx]

        if meta_is_numeric:
            # Solid circle coloured by mean(meta_list)
            color = cmap(normed[idx])
            patch = Circle(
                (x, y),
                radius=radius,
                facecolor=color,
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
            )
            ax.add_patch(patch)
        else:
            # Pie chart for categorical metadata
            vals = row[meta_list_col]
            if not isinstance(vals, (list, tuple, np.ndarray)):
                vals = [vals]
            vals = [v for v in vals if v is not None and v == v]

            if len(vals) == 0:
                patch = Circle(
                    (x, y),
                    radius=radius,
                    facecolor="lightgrey",
                    edgecolor="black",
                    linewidth=0.5,
                    zorder=3,
                )
                ax.add_patch(patch)
            else:
                counts = Counter(vals)
                total = sum(counts.values())
                start_angle = 0.0
                for cat, count in counts.items():
                    frac = count / total
                    theta1 = start_angle
                    theta2 = start_angle + 360.0 * frac
                    wedge = Wedge(
                        center=(x, y),
                        r=radius,
                        theta1=theta1,
                        theta2=theta2,
                        facecolor=cat_to_color.get(cat, "lightgrey"),
                        edgecolor="black",
                        linewidth=0.3,
                        zorder=3,
                    )
                    ax.add_patch(wedge)
                    start_angle = theta2

        # Label with clone_id
        clone_id = g.vp["clone_id"][g.vertex(idx)]
        ax.text(
            x,
            y,
            clone_id,
            ha="center",
            va="center",
            fontsize=label_font_size,
            zorder=4,
        )

    ax.set_aspect("equal")
    ax.axis("off")

    # ---------------------------------------------------------------
    # Legend
    # ---------------------------------------------------------------
    if meta_is_numeric:
        # colourbar for numeric meta
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Mean metadata value")
    else:
        # legend for categorical categories
        handles = []
        for cat in unique_cats:
            handles.append(
                Line2D(
                    [0], [0],
                    marker="o",
                    color="w",
                    markerfacecolor=cat_to_color[cat],
                    markersize=8,
                    label=cat,
                )
            )
        ax.legend(
            handles=handles,
            title="Metadata category",
            loc="upper right",
            bbox_to_anchor=(1.4, 1.0),
            frameon=False,
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

# ----------------------------------------------------------------------
# Example usage
# ----------------------------------------------------------------------

if __name__ == "__main__":
    # Simulated sequences / clones / samples / numeric meta
    sim_sequences = [
        "ACGTTGCAAA",  # cloneA
        "ACGTTGCAAA",  # cloneA
        "ACGTTGCAAT",  # cloneA (1 nt diff)
        "ACGTTGCTAT",  # cloneB (2 nt diff from A, separate clone)

        "GCGTTGCAAA",  # cloneC
        "GCGTTGCAAT",  # cloneC

        "TTTTTTTTTT",  # cloneD
        "TTTTTTTTTA",  # cloneD

        "CCCCCCCCCC",  # cloneE
        "CCCCCCCCCA",  # cloneE
    ]

    sim_clone_id = [
        "cloneA",
        "cloneA",
        "cloneA",
        "cloneB",
        "cloneC",
        "cloneC",
        "cloneD",
        "cloneD",
        "cloneE",
        "cloneE",
    ]

    # categorical metadata for pies (e.g. sample_id)
    sim_sample_id = [
        "S1",
        "S2",
        "S2",
        "S2",
        "S1",
        "S3",
        "S2",
        "S3",
        "S1",
        "S2",
    ]

    # numeric metadata example (e.g. UMI count)
    sim_numeric = [
        0.2,
        0.3,
        0.25,
        0.5,
        0.7,
        0.65,
        1.0,
        0.9,
        0.4,
        0.45,
    ]

    df_sim = pd.DataFrame({
        "sequence_alignment": sim_sequences,
        "clone_id": sim_clone_id,
        "sample_id": sim_sample_id,
        "numeric_meta": sim_numeric,
    })

    print("Simulated dataframe:")
    print(df_sim)

    # 1) Distance QC (all clones) with violin/box/jitter plot
    plot_distance_distributions(
        df_sim,
        sequence_col="sequence_alignment",
        clone_col="clone_id",
        max_between_pairs=20000,
        max_distance=1,
        out_path="sim_clone_distance_QC.png",
    )
    print("Saved distance QC plot to sim_clone_distance_QC.png")

    # 2) Graph (normal nodes, coloured by clone), restricting to top N clones if desired
    g, node_df = build_sequence_graph_by_clone(
        df_sim,
        sequence_col="sequence_alignment",
        clone_col="clone_id",
        max_distance=1,
        collapse_identical=True,
        meta_col="sample_id",   # for pies later (categorical)
        top_n_clones=None,      # or e.g. 3 to show only top 3 clones
    )

    print("\nNode table used for graph (categorical meta_list):")
    print(node_df)

    draw_graph_by_clone(
        g,
        out_path="sim_graph_by_clone.png",
        label_font_size=10,
    )
    print("Saved graph (normal nodes) to sim_graph_by_clone.png")

    # 3) Graph with pie nodes for categorical metadata (sample_id)
    draw_graph_with_pie_nodes(
        g,
        node_df,
        sequence_col="sequence_alignment",
        meta_list_col="meta_list",  # created from sample_id
        meta_is_numeric=False,
        out_path="sim_graph_pies_samples.png",
        node_base_size=0.06,
        label_font_size=8,
    )
    print("Saved graph with pie nodes (sample_id) to sim_graph_pies_samples.png")

    # 4) Graph with pie-style nodes for numeric metadata (mean per node)
    g_num, node_df_num = build_sequence_graph_by_clone(
        df_sim,
        sequence_col="sequence_alignment",
        clone_col="clone_id",
        max_distance=1,
        collapse_identical=True,
        meta_col="numeric_meta",  # numeric
        top_n_clones=None,
    )

    print("\nNode table used for graph (numeric meta_list):")
    print(node_df_num)

    draw_graph_with_pie_nodes(
        g_num,
        node_df_num,
        sequence_col="sequence_alignment",
        meta_list_col="meta_list",
        meta_is_numeric=True,
        out_path="sim_graph_numeric_mean.png",
        node_base_size=0.06,
        label_font_size=8,
    )
    print("Saved graph with numeric-mean colouring to sim_graph_numeric_mean.png")
