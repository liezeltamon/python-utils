"""Plots and orchestration for distribution-based cutoff selection."""

import os
import re

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

from ..distribution_testing.cutoffs import (
    gmm_cutoff,
    quantile_cutoff,
    valley_cutoff,
)


def _sanitize(name, default="marker"):
    name = str(name) if name is not None else default
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)

# ----- Method 1: GMM -----

def plot_distribution(x, cutoff, method, valleys_info=None, bins=80,
                      out_dir=None, basename="marker", dpi=300, show=True,
                      ax=None, legend=True):
    """Plot histogram, KDE, and cutoff. If valleys_info is provided, plot all valleys.
       If out_dir is given, save PNG to that folder."""
    xs = np.linspace(np.min(x), np.max(x), 512)
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    ax.hist(x, bins=bins, density=True, alpha=0.3, edgecolor="black", label="data")
    ax.plot(xs, gaussian_kde(x)(xs), lw=2, color="orange", label="density (KDE)")

    if valleys_info is not None:
        xs_kde, ys_kde, valleys = valleys_info
        if valleys:
            ax.scatter(xs_kde[valleys], ys_kde[valleys], color="purple", s=50, label="all valleys")
            for v in valleys:
                ax.axvline(xs_kde[v], color="purple", ls=":", lw=1, alpha=0.5)

    ax.axvline(cutoff, color="r", ls="--", lw=2, label=f"chosen cutoff={cutoff:.2f}")
    ax.set_title(f"{method.upper()} split" + (" (valleys shown)" if method == "valley" else ""))
    ax.set_xlabel("value")
    ax.set_ylabel("density")
    if legend:
        ax.legend()

    if out_dir and created_fig:
        os.makedirs(out_dir, exist_ok=True)
        fname = f"{_sanitize(basename)}__{method}.png"
        fig.savefig(os.path.join(out_dir, fname), bbox_inches="tight", dpi=dpi)

    if created_fig:
        if show:
            plt.show()
        else:
            plt.close(fig)

    print(f"Chosen cutoff ≈ {cutoff:.3f}")

# ----- Main function -----

def split_and_plot(series, method="gmm", bins=80, out_dir=None, show=True, dpi=300,
                   ax=None, legend=True):
    """Compute and visualize cutoff using chosen method: 'gmm', 'valley', or 'q0.95' (quantile)."""

    # Check if method is quantile (format: q0.95, q0.90, etc.)
    # Pattern: q followed by a number between 0 and 1
    if re.match(r"^q\d+\.?\d*$", method):
        try:
            q_value = float(method[1:])  # Extract number after 'q'
            if not 0 <= q_value <= 1:
                raise ValueError(f"Quantile value must be between 0 and 1, got {q_value}")
            cutoff, x, valleys_info = quantile_cutoff(series, q=q_value)
            method_display = f"quantile_{q_value}"
        except (ValueError, IndexError) as e:
            raise ValueError(f"Invalid quantile format: {method}. Use format like 'q0.95'") from e
    elif method == "gmm":
        cutoff, x, valleys_info = gmm_cutoff(series)
        method_display = method
    elif method == "valley":
        cutoff, x, valleys_info = valley_cutoff(series)
        method_display = method
    else:
        raise ValueError("method must be 'gmm', 'valley', or 'q<value>' (e.g., 'q0.95')")

    plot_distribution(
        x=x,
        cutoff=cutoff,
        method=method_display,
        valleys_info=valleys_info,
        bins=bins,
        out_dir=out_dir,
        basename=(series.name if hasattr(series, "name") else "marker"),
        dpi=dpi,
        show=show,
        ax=ax,
        legend=legend,
    )
    return cutoff

# %% Function for biological sequence validation

#from Bio.Seq import Seq
#from skbio import DNA, Protein

# Recognises upper case only by default
