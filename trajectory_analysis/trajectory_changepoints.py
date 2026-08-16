"""Reusable multivariate change-point detection for ordered trajectories.

The functions in this module are deliberately agnostic to pseudotime. They can
be used for any sample-by-feature table paired with a numeric ordering variable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd


PenaltyMode = Literal["absolute", "multiplier"]
OverlapAction = Literal["error", "shrink"]


@dataclass(frozen=True)
class PreparedTrajectory:
    """Validated, ordered, and transformed trajectory data."""

    samples: pd.DataFrame
    standardized_signal: np.ndarray
    analysis_signal: np.ndarray
    retained_features: tuple[str, ...]
    removed_constant_features: tuple[str, ...]
    n_components: int
    explained_variance: float


@dataclass(frozen=True)
class PenaltyEvaluation:
    """PELT results across a penalty grid."""

    summary: pd.DataFrame
    breakpoints: pd.DataFrame
    segmentations: dict[float, tuple[int, ...]]
    base_penalty: float


@dataclass(frozen=True)
class FinalSegmentation:
    """Final disjoint PELT stages with overlaid, disjoint transitions."""

    sample_assignments: pd.DataFrame
    breakpoint_boundaries: pd.DataFrame
    stage_summary: pd.DataFrame
    region_summary: pd.DataFrame
    internal_breakpoints: tuple[int, ...]
    effective_transition_half_width: int


def prepare_ordered_feature_data(
    feature_table: pd.DataFrame,
    ordering_table: pd.DataFrame,
    *,
    feature_sample_col: str,
    ordering_sample_col: str,
    ordering_value_col: str,
    excluded_feature_cols: Sequence[str] = (),
    ordering_method_col: str | None = None,
    ordering_method: str | None = None,
    use_pca: bool = True,
    pca_variance: float = 0.80,
    require_all_feature_samples: bool = True,
) -> PreparedTrajectory:
    """Validate, match, order, standardise, and optionally PCA-transform data.

    No imputation or trajectory-association feature selection is performed.
    Constant features are removed before z-scoring.
    """

    _require_columns(feature_table, [feature_sample_col], "feature table")
    required_ordering = [ordering_sample_col, ordering_value_col]
    if ordering_method_col is not None:
        required_ordering.append(ordering_method_col)
    _require_columns(ordering_table, required_ordering, "ordering table")

    feature_table = feature_table.copy()
    ordering_table = ordering_table.copy()
    _validate_sample_ids(feature_table, feature_sample_col, "feature table")

    if ordering_method_col is not None:
        available_methods = (
            ordering_table[ordering_method_col].dropna().astype(str).unique()
        )
        if ordering_method is None:
            if len(available_methods) != 1:
                raise ValueError(
                    "ordering_method must be specified when the ordering "
                    f"table contains {len(available_methods)} methods."
                )
            ordering_method = str(available_methods[0])
        ordering_table = ordering_table.loc[
            ordering_table[ordering_method_col].astype(str)
            == str(ordering_method)
        ].copy()
        if ordering_table.empty:
            raise ValueError(
                f"Ordering method {ordering_method!r} was not found."
            )

    _validate_sample_ids(
        ordering_table, ordering_sample_col, "selected ordering table"
    )
    ordering_values = _strict_numeric_series(
        ordering_table[ordering_value_col],
        f"ordering column {ordering_value_col!r}",
    )
    ordering_table[ordering_value_col] = ordering_values

    excluded = set(excluded_feature_cols) | {feature_sample_col}
    feature_cols = [
        column for column in feature_table.columns if column not in excluded
    ]
    if not feature_cols:
        raise ValueError("No feature columns remain after exclusions.")

    numeric_features = pd.DataFrame(index=feature_table.index)
    non_numeric: list[str] = []
    for column in feature_cols:
        try:
            numeric_features[column] = pd.to_numeric(
                feature_table[column], errors="raise"
            )
        except (TypeError, ValueError):
            non_numeric.append(column)
    if non_numeric:
        preview = ", ".join(non_numeric[:10])
        suffix = " ..." if len(non_numeric) > 10 else ""
        raise ValueError(
            f"Feature columns must be numeric; invalid columns: {preview}{suffix}"
        )
    values = numeric_features.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad_count = int((~np.isfinite(values)).sum())
        raise ValueError(
            "Feature table contains missing or non-finite values "
            f"({bad_count} cells); imputation is intentionally disabled."
        )

    matched = feature_table[[feature_sample_col]].copy()
    matched[feature_sample_col] = matched[feature_sample_col].astype(str)
    matched = matched.join(numeric_features)
    ordering_for_join = ordering_table[
        [ordering_sample_col, ordering_value_col]
    ].copy()
    ordering_for_join[ordering_sample_col] = ordering_for_join[
        ordering_sample_col
    ].astype(str)
    matched = matched.merge(
        ordering_for_join,
        left_on=feature_sample_col,
        right_on=ordering_sample_col,
        how="left" if require_all_feature_samples else "inner",
        validate="one_to_one",
    )
    if matched.empty:
        raise ValueError("No samples overlap between the two input tables.")
    if matched[ordering_value_col].isna().any():
        missing_ids = matched.loc[
            matched[ordering_value_col].isna(), feature_sample_col
        ].tolist()
        raise ValueError(
            "Feature-table samples lack an ordering value: "
            f"{missing_ids[:10]}"
        )

    matched = matched.sort_values(
        [ordering_value_col, feature_sample_col], kind="stable"
    ).reset_index(drop=True)
    matched.insert(0, "ordered_position", np.arange(1, len(matched) + 1))
    matched = matched.rename(
        columns={
            feature_sample_col: "sample_id",
            ordering_value_col: "ordering_value",
        }
    )
    if (
        ordering_sample_col in matched.columns
        and ordering_sample_col != feature_sample_col
    ):
        matched = matched.drop(columns=ordering_sample_col)

    ordered_values = matched[feature_cols].to_numpy(dtype=float)
    feature_sd = ordered_values.std(axis=0, ddof=0)
    constant_mask = (~np.isfinite(feature_sd)) | np.isclose(feature_sd, 0.0)
    retained_features = tuple(
        np.asarray(feature_cols, dtype=object)[~constant_mask].astype(str)
    )
    removed_features = tuple(
        np.asarray(feature_cols, dtype=object)[constant_mask].astype(str)
    )
    if not retained_features:
        raise ValueError("Every feature is constant across matched samples.")

    retained_values = ordered_values[:, ~constant_mask]
    standardized_signal = (
        retained_values - retained_values.mean(axis=0)
    ) / retained_values.std(axis=0, ddof=0)

    analysis_signal = standardized_signal
    n_components = standardized_signal.shape[1]
    explained_variance = 1.0
    if use_pca:
        if not 0 < pca_variance <= 1:
            raise ValueError("pca_variance must be in the interval (0, 1].")
        try:
            from sklearn.decomposition import PCA
        except ImportError as error:
            raise ImportError(
                "PCA requires scikit-learn. Install it in the active "
                "environment or set use_pca=False."
            ) from error
        pca_components: float | None = (
            None if np.isclose(pca_variance, 1.0) else pca_variance
        )
        pca = PCA(n_components=pca_components, svd_solver="full")
        analysis_signal = pca.fit_transform(standardized_signal)
        n_components = int(analysis_signal.shape[1])
        explained_variance = float(pca.explained_variance_ratio_.sum())

    sample_columns = ["ordered_position", "sample_id", "ordering_value"]
    return PreparedTrajectory(
        samples=matched[sample_columns].copy(),
        standardized_signal=standardized_signal,
        analysis_signal=np.asarray(analysis_signal, dtype=float),
        retained_features=retained_features,
        removed_constant_features=removed_features,
        n_components=n_components,
        explained_variance=explained_variance,
    )


def evaluate_pelt_penalties(
    signal: np.ndarray,
    ordering_values: Sequence[float],
    *,
    penalty_grid: Sequence[float] = (0.5, 1.0, 2.0),
    penalty_mode: PenaltyMode = "multiplier",
    min_stage_size: int = 1,
    stability_tolerance: int = 1,
) -> PenaltyEvaluation:
    """Run multivariate L2 PELT over a penalty grid and assess local stability.

    In ``multiplier`` mode, each value multiplies the transparent reference
    penalty ``n_dimensions * log(n_samples)``. In ``absolute`` mode, values are
    passed directly to :meth:`ruptures.Pelt.predict`.
    """

    signal = _validate_signal(signal)
    ordering = np.asarray(ordering_values, dtype=float)
    if ordering.shape != (signal.shape[0],) or not np.isfinite(ordering).all():
        raise ValueError(
            "ordering_values must contain one finite value per signal row."
        )
    if min_stage_size < 1:
        raise ValueError("min_stage_size must be at least 1.")
    if stability_tolerance < 0:
        raise ValueError("stability_tolerance cannot be negative.")
    if min_stage_size > signal.shape[0]:
        raise ValueError("min_stage_size exceeds the number of samples.")
    penalties = _validate_penalty_grid(penalty_grid)
    if penalty_mode not in {"absolute", "multiplier"}:
        raise ValueError("penalty_mode must be 'absolute' or 'multiplier'.")

    base_penalty = float(signal.shape[1] * np.log(signal.shape[0]))
    applied_penalties = (
        penalties * base_penalty if penalty_mode == "multiplier" else penalties
    )
    segmentations: dict[float, tuple[int, ...]] = {}
    summary_rows: list[dict[str, object]] = []
    breakpoint_rows: list[dict[str, object]] = []

    for penalty_input, penalty_applied in zip(penalties, applied_penalties):
        internal = run_pelt(
            signal,
            penalty=float(penalty_applied),
            min_stage_size=min_stage_size,
        )
        segmentations[float(penalty_input)] = internal
        ends = (*internal, signal.shape[0])
        starts = (0, *internal)
        sizes = tuple(end - start for start, end in zip(starts, ends))
        breakpoint_midpoints = [
            _boundary_midpoint(ordering, position) for position in internal
        ]
        summary_rows.append(
            {
                "penalty_input": float(penalty_input),
                "penalty_applied": float(penalty_applied),
                "penalty_mode": penalty_mode,
                "base_penalty": base_penalty,
                "n_stages": len(internal) + 1,
                "n_internal_breakpoints": len(internal),
                "internal_breakpoint_positions": _join_numbers(internal),
                "breakpoint_ordering_values": _join_numbers(
                    breakpoint_midpoints
                ),
                "stage_sample_counts": _join_numbers(sizes),
            }
        )
        for number, position in enumerate(internal, start=1):
            breakpoint_rows.append(
                _breakpoint_record(
                    ordering,
                    position=position,
                    breakpoint_number=number,
                    penalty_input=float(penalty_input),
                    penalty_applied=float(penalty_applied),
                )
            )

    summary = pd.DataFrame(summary_rows).sort_values(
        "penalty_applied"
    ).reset_index(drop=True)
    summary = _add_adjacent_penalty_stability(
        summary,
        segmentations,
        stability_tolerance=stability_tolerance,
    )
    breakpoint_columns = [
        "breakpoint_number",
        "ordered_position",
        "left_sample_position",
        "right_sample_position",
        "left_ordering_value",
        "right_ordering_value",
        "boundary_ordering_value_midpoint",
        "penalty_input",
        "penalty_applied",
    ]
    return PenaltyEvaluation(
        summary=summary,
        breakpoints=pd.DataFrame(
            breakpoint_rows, columns=breakpoint_columns
        ),
        segmentations=segmentations,
        base_penalty=base_penalty,
    )


def run_pelt(
    signal: np.ndarray,
    *,
    penalty: float,
    min_stage_size: int = 1,
) -> tuple[int, ...]:
    """Run multivariate PELT with an L2 cost and return internal positions."""

    signal = _validate_signal(signal)
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("penalty must be a finite positive number.")
    if min_stage_size < 1:
        raise ValueError("min_stage_size must be at least 1.")
    try:
        import ruptures as rpt
    except ImportError as error:
        raise ImportError(
            "This analysis requires the 'ruptures' package. Install ruptures "
            "in the Python environment used to run the application script."
        ) from error

    breakpoints = rpt.Pelt(
        model="l2",
        min_size=min_stage_size,
        jump=1,
    ).fit(signal).predict(pen=float(penalty))
    return tuple(int(position) for position in breakpoints[:-1])


def select_final_segmentation(
    prepared: PreparedTrajectory,
    evaluation: PenaltyEvaluation,
    *,
    final_penalty: float,
    penalty_mode: PenaltyMode = "multiplier",
    min_stage_size: int = 1,
    transition_half_width: int = 0,
    minimum_core_size: int = 1,
    overlap_action: OverlapAction = "error",
) -> FinalSegmentation:
    """Build disjoint PELT stages plus transition windows overlaid on stages.

    A half-width of ``h`` assigns ``h`` samples on each side of a breakpoint to
    its transition without removing them from their PELT stage. With
    ``overlap_action`` set to ``"shrink"``, a common half-width is reduced only
    as much as needed to keep transitions mutually disjoint and leave at least
    ``minimum_core_size`` non-transition samples in every stage.
    """

    if not np.isfinite(final_penalty) or final_penalty <= 0:
        raise ValueError("final_penalty must be a finite positive number.")
    if transition_half_width < 0:
        raise ValueError("transition_half_width cannot be negative.")
    if minimum_core_size < 1:
        raise ValueError("minimum_core_size must be at least 1.")
    if overlap_action not in {"error", "shrink"}:
        raise ValueError("overlap_action must be 'error' or 'shrink'.")
    if penalty_mode not in {"absolute", "multiplier"}:
        raise ValueError("penalty_mode must be 'absolute' or 'multiplier'.")

    input_penalty = float(final_penalty)
    internal = evaluation.segmentations.get(input_penalty)
    if internal is None:
        applied = (
            input_penalty * evaluation.base_penalty
            if penalty_mode == "multiplier"
            else input_penalty
        )
        internal = run_pelt(
            prepared.analysis_signal,
            penalty=applied,
            min_stage_size=min_stage_size,
        )

    n_samples = len(prepared.samples)
    effective_width = _resolve_transition_half_width(
        internal,
        n_samples=n_samples,
        requested_half_width=transition_half_width,
        minimum_core_size=minimum_core_size,
        overlap_action=overlap_action,
    )
    ordering = prepared.samples["ordering_value"].to_numpy(dtype=float)
    stage_assignments = _assign_pelt_stages(n_samples, internal)
    breakpoint_boundaries = pd.DataFrame(
        [
            _breakpoint_record(
                ordering,
                position=position,
                breakpoint_number=number,
            )
            for number, position in enumerate(internal, start=1)
        ],
        columns=[
            "breakpoint_number",
            "ordered_position",
            "left_sample_position",
            "right_sample_position",
            "left_ordering_value",
            "right_ordering_value",
            "boundary_ordering_value_midpoint",
        ],
    )
    stage_summary = _summarise_pelt_stages(
        prepared.samples, stage_assignments
    )
    region_summary, transition_assignments = (
        _build_regions(
            prepared.samples,
            internal,
            transition_half_width=effective_width,
        )
    )

    sample_assignments = prepared.samples.copy()
    sample_assignments["pelt_stage"] = stage_assignments
    sample_assignments["transition"] = transition_assignments
    return FinalSegmentation(
        sample_assignments=sample_assignments,
        breakpoint_boundaries=breakpoint_boundaries,
        stage_summary=stage_summary,
        region_summary=region_summary,
        internal_breakpoints=internal,
        effective_transition_half_width=effective_width,
    )


def plot_penalty_stability(
    evaluation: PenaltyEvaluation,
    output_path: str | Path,
) -> None:
    """Plot stage count and breakpoint locations across candidate penalties."""

    import matplotlib.pyplot as plt

    summary = evaluation.summary.sort_values("penalty_applied")
    breakpoints = evaluation.breakpoints
    figure, axes = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True, constrained_layout=True
    )
    axes[0].plot(
        summary["penalty_applied"],
        summary["n_stages"],
        marker="o",
        color="black",
    )
    axes[0].set_ylabel("Number of stages")
    axes[0].set_title("PELT penalty stability")
    if not breakpoints.empty:
        axes[1].scatter(
            breakpoints["penalty_applied"],
            breakpoints["ordered_position"],
            color="tab:blue",
            s=35,
        )
    axes[1].set_xlabel("Applied PELT penalty")
    axes[1].set_ylabel("Internal breakpoint position")
    if (summary["penalty_applied"] > 0).all():
        axes[0].set_xscale("log")
        axes[1].set_xscale("log")
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def plot_final_regions(
    final: FinalSegmentation,
    output_path: str | Path,
) -> None:
    """Plot PELT stage windows and overlaid transitions with sample counts."""

    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    samples = final.sample_assignments
    regions = final.region_summary
    figure, axis = plt.subplots(figsize=(12, 3.6), constrained_layout=True)
    colors = {"stage": "#4C78A8", "transition": "#F2CF5B"}
    stages = regions.loc[regions["region_type"].eq("stage")]
    transitions = regions.loc[regions["region_type"].eq("transition")]
    for row in stages.itertuples(index=False):
        axis.axvspan(
            row.start_ordered_position - 0.5,
            row.end_ordered_position + 0.5,
            color=colors[row.region_type],
            alpha=0.50,
            linewidth=0,
        )
        midpoint = (
            row.start_ordered_position + row.end_ordered_position
        ) / 2
        axis.text(
            midpoint,
            1.10,
            f"{row.region_label}\nn={row.n_samples}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for row in transitions.itertuples(index=False):
        axis.axvspan(
            row.start_ordered_position - 0.5,
            row.end_ordered_position + 0.5,
            ymin=0.08,
            ymax=0.42,
            color=colors[row.region_type],
            alpha=0.90,
            linewidth=0,
            zorder=2,
        )
        midpoint = (
            row.start_ordered_position + row.end_ordered_position
        ) / 2
        axis.text(
            midpoint,
            0.45,
            f"{row.region_label}\nn={row.n_samples}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axis.scatter(
        samples["ordered_position"],
        np.zeros(len(samples)),
        c="black",
        s=18,
        zorder=3,
    )
    for position in final.internal_breakpoints:
        axis.axvline(position + 0.5, color="firebrick", linestyle="--")
    axis.set(
        xlabel="Ordered sample position (increasing numeric ordering value)",
        yticks=[],
        ylim=(-0.25, 1.55),
        title="Final PELT stages and transition windows",
    )
    axis.legend(
        handles=[
            Patch(facecolor=colors["stage"], alpha=0.50, label="PELT stage"),
            Patch(facecolor=colors["transition"], alpha=0.50, label="Transition"),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
    )
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def _require_columns(
    table: pd.DataFrame, columns: Sequence[str], table_name: str
) -> None:
    missing = sorted(set(columns) - set(table.columns))
    if missing:
        raise ValueError(f"{table_name} is missing columns: {missing}")


def _validate_sample_ids(
    table: pd.DataFrame, sample_col: str, table_name: str
) -> None:
    if table[sample_col].isna().any():
        raise ValueError(f"{table_name} contains missing sample IDs.")
    if table[sample_col].astype(str).duplicated().any():
        raise ValueError(f"{table_name} contains duplicate sample IDs.")


def _strict_numeric_series(series: pd.Series, label: str) -> pd.Series:
    try:
        numeric = pd.to_numeric(series, errors="raise").astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be numeric.") from error
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(f"{label} contains missing or non-finite values.")
    return numeric


def _validate_signal(signal: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 2 or signal.shape[0] < 2 or signal.shape[1] < 1:
        raise ValueError(
            "signal must be a two-dimensional array with at least two rows "
            "and one column."
        )
    if not np.isfinite(signal).all():
        raise ValueError("signal contains missing or non-finite values.")
    return signal


def _validate_penalty_grid(values: Sequence[float]) -> np.ndarray:
    penalties = np.asarray(tuple(values), dtype=float)
    if penalties.ndim != 1 or penalties.size == 0:
        raise ValueError("penalty_grid must contain at least one value.")
    if not np.isfinite(penalties).all() or (penalties <= 0).any():
        raise ValueError("Every penalty-grid value must be finite and positive.")
    return np.unique(penalties)


def _boundary_midpoint(ordering: np.ndarray, position: int) -> float:
    return float((ordering[position - 1] + ordering[position]) / 2)


def _breakpoint_record(
    ordering: np.ndarray,
    *,
    position: int,
    breakpoint_number: int,
    penalty_input: float | None = None,
    penalty_applied: float | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "breakpoint_number": breakpoint_number,
        "ordered_position": position,
        "left_sample_position": position,
        "right_sample_position": position + 1,
        "left_ordering_value": float(ordering[position - 1]),
        "right_ordering_value": float(ordering[position]),
        "boundary_ordering_value_midpoint": _boundary_midpoint(
            ordering, position
        ),
    }
    if penalty_input is not None:
        record["penalty_input"] = penalty_input
    if penalty_applied is not None:
        record["penalty_applied"] = penalty_applied
    return record


def _join_numbers(values: Sequence[float | int]) -> str:
    return ";".join(f"{value:.10g}" for value in values)


def _breakpoint_shift(
    first: tuple[int, ...], second: tuple[int, ...]
) -> tuple[float, float]:
    if len(first) != len(second):
        return np.nan, np.nan
    if not first:
        return 0.0, 0.0
    shifts = np.abs(np.asarray(first) - np.asarray(second))
    return float(shifts.mean()), float(shifts.max())


def _add_adjacent_penalty_stability(
    summary: pd.DataFrame,
    segmentations: dict[float, tuple[int, ...]],
    *,
    stability_tolerance: int,
) -> pd.DataFrame:
    previous_same: list[object] = []
    previous_mean: list[float] = []
    previous_max: list[float] = []
    previous_stable: list[object] = []
    ordered_inputs = summary["penalty_input"].tolist()
    for index, penalty_input in enumerate(ordered_inputs):
        if index == 0:
            previous_same.append(pd.NA)
            previous_mean.append(np.nan)
            previous_max.append(np.nan)
            previous_stable.append(pd.NA)
            continue
        current = segmentations[float(penalty_input)]
        previous = segmentations[float(ordered_inputs[index - 1])]
        same_count = len(current) == len(previous)
        mean_shift, max_shift = _breakpoint_shift(previous, current)
        previous_same.append(same_count)
        previous_mean.append(mean_shift)
        previous_max.append(max_shift)
        previous_stable.append(
            bool(same_count and max_shift <= stability_tolerance)
        )
    summary = summary.copy()
    summary["same_stage_count_as_previous"] = previous_same
    summary["mean_breakpoint_shift_from_previous"] = previous_mean
    summary["max_breakpoint_shift_from_previous"] = previous_max
    summary["stable_with_previous"] = previous_stable
    return summary


def _assign_pelt_stages(
    n_samples: int, internal: tuple[int, ...]
) -> np.ndarray:
    stage = np.empty(n_samples, dtype=int)
    for number, (start, end) in enumerate(
        zip((0, *internal), (*internal, n_samples)), start=1
    ):
        stage[start:end] = number
    return stage


def _resolve_transition_half_width(
    internal: tuple[int, ...],
    *,
    n_samples: int,
    requested_half_width: int,
    minimum_core_size: int,
    overlap_action: OverlapAction,
) -> int:
    if requested_half_width == 0 or not internal:
        return 0
    limits = [
        internal[0] - minimum_core_size,
        n_samples - internal[-1] - minimum_core_size,
    ]
    limits.extend(
        (right - left - minimum_core_size) // 2
        for left, right in zip(internal[:-1], internal[1:])
    )
    maximum_width = max(0, min(limits))
    if requested_half_width <= maximum_width:
        return requested_half_width
    message = (
        f"transition_half_width={requested_half_width} would overlap regions "
        f"or leave fewer than minimum_core_size={minimum_core_size} samples "
        f"in a core stage; maximum valid common half-width is {maximum_width}."
    )
    if overlap_action == "error":
        raise ValueError(message)
    return maximum_width


def _summarise_pelt_stages(
    samples: pd.DataFrame, stage_assignments: np.ndarray
) -> pd.DataFrame:
    table = samples.copy()
    table["stage_number"] = stage_assignments
    return (
        table.groupby("stage_number", sort=True)
        .agg(
            start_ordered_position=("ordered_position", "min"),
            end_ordered_position=("ordered_position", "max"),
            minimum_ordering_value=("ordering_value", "min"),
            maximum_ordering_value=("ordering_value", "max"),
            n_samples=("sample_id", "size"),
        )
        .reset_index()
    )


def _build_regions(
    samples: pd.DataFrame,
    internal: tuple[int, ...],
    *,
    transition_half_width: int,
) -> tuple[pd.DataFrame, pd.Series]:
    n_samples = len(samples)
    region_specs: list[tuple[str, str, int, int]] = []
    for stage_number, (start, end) in enumerate(
        zip((1, *(position + 1 for position in internal)), (*internal, n_samples)),
        start=1,
    ):
        region_specs.append(
            (f"stage_{stage_number}", "stage", start, end)
        )
    if transition_half_width > 0:
        for index, breakpoint in enumerate(internal, start=1):
            region_specs.append(
                (
                    f"transition_{index}",
                    "transition",
                    breakpoint - transition_half_width + 1,
                    breakpoint + transition_half_width,
                )
            )

    region_rows: list[dict[str, object]] = []
    transition = pd.Series(pd.NA, index=samples.index, dtype="string")
    for label, region_type, region_start, region_end in region_specs:
        mask = samples["ordered_position"].between(region_start, region_end)
        if region_type == "transition":
            transition.loc[mask] = label
        values = samples.loc[mask, "ordering_value"]
        region_rows.append(
            {
                "region_label": label,
                "region_type": region_type,
                "start_ordered_position": region_start,
                "end_ordered_position": region_end,
                "minimum_ordering_value": float(values.min()),
                "maximum_ordering_value": float(values.max()),
                "n_samples": int(mask.sum()),
            }
        )
    return pd.DataFrame(region_rows), transition
