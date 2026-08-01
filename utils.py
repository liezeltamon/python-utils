# General utility functions

from __future__ import annotations  # utils.py uses `X | Y` union type hints (Python 3.10+), but we're on 3.9

import os, re
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from scipy.stats import gaussian_kde
from scipy.signal import find_peaks
from functools import reduce
from typing import Optional, List, Union
#from skbio import DNA, Protein

# %% Pandas data manipulation functions

#import pandas as pd
#import janitor

def preprocess_features(feature_matrix, missingness_threshold=0.4, min_unique_values=None):
    """
    Python equivalent of vdjremix::preprocess_features().

    Keep feature columns with missing fraction <= missingness_threshold and
    at least min_unique_values unique non-missing values. When
    min_unique_values is None, require at least 2 unique values or at least
    5% of samples, whichever is higher.
    """
    if isinstance(feature_matrix, pd.DataFrame):
        n_samples = feature_matrix.shape[0]
        if min_unique_values is None:
            min_unique_values = max(2, int(np.ceil(0.05 * n_samples)))
        elif isinstance(min_unique_values, float) and 0 < min_unique_values < 1:
            min_unique_values = int(np.ceil(min_unique_values * n_samples))
        else:
            min_unique_values = int(min_unique_values)

        missing_fraction = feature_matrix.isna().mean(axis=0)
        n_unique_non_na = feature_matrix.apply(lambda col: col.dropna().nunique(), axis=0)
        keep_cols = (missing_fraction <= missingness_threshold) & (
            n_unique_non_na >= min_unique_values
        )
        return feature_matrix.loc[:, keep_cols]

    mat = np.asarray(feature_matrix)
    if mat.ndim != 2:
        raise ValueError("feature_matrix must be a pandas DataFrame or a 2D array-like object")

    n_samples = mat.shape[0]
    if min_unique_values is None:
        min_unique_values = max(2, int(np.ceil(0.05 * n_samples)))
    elif isinstance(min_unique_values, float) and 0 < min_unique_values < 1:
        min_unique_values = int(np.ceil(min_unique_values * n_samples))
    else:
        min_unique_values = int(min_unique_values)

    missing_fraction = pd.isna(mat).mean(axis=0)
    keep_unique = np.array([
        pd.Series(mat[:, col_index]).dropna().nunique() >= min_unique_values
        for col_index in range(mat.shape[1])
    ])
    keep_cols = (missing_fraction <= missingness_threshold) & keep_unique
    return mat[:, keep_cols]


#import pandas as pd
def compute_group_prop_complete(
    df, grouping_keys, counted_key, as_percentage: bool = False,
    counted_universe=None
):
    """
    Calculate counts and within-group proportions for a categorical column.

    Missing values in `counted_key` are excluded before calculation. If
    `counted_universe` is provided, every group is completed with all supplied
    categories, including categories with zero counts. Observed values outside
    `counted_universe` are ignored.

    Parameters:
        df (pd.DataFrame): Input DataFrame.
        grouping_keys (list[str]): Columns defining the groups.
        counted_key (str): Categorical column to count.
        as_percentage (bool): If True, return proportions on a 0-100 scale.
        counted_universe (list-like, optional): Categories to force into output.

    Returns:
        pd.DataFrame: Long-format DataFrame with grouping columns, counted_key,
        count, and prop.

    Raises:
        AssertionError: If category completion fails, row count is unexpected,
        or any group has zero total count across retained categories.
    """

    df_dropmissing = df[df[counted_key].notna()].copy()

    # Force complete label universe when requested

    if counted_universe is not None:
        assert not pd.Index(counted_universe).duplicated().any(), (
            "counted_universe contains duplicate categories."
        )
    counted = df_dropmissing[counted_key]
    if counted_universe is not None:
        counted = pd.Categorical(
            counted,
            categories=counted_universe
        )
    
    counts_df = pd.crosstab(
        #[df[grouping_keys[0]], df[grouping_keys[1]]],
        [df_dropmissing[key] for key in grouping_keys],
        counted,
        dropna=False # Keep categories with zero counts
    ).reset_index()

    prop_df = counts_df.melt(
        id_vars=grouping_keys,
        var_name=counted_key,
        value_name="count"
    )
    prop_df["prop"] = (
        prop_df.groupby(grouping_keys)["count"]
            .transform(lambda x: x / x.sum())
    )
            
    assert prop_df[counted_key].value_counts().unique().shape[0] == 1, "Error in completing the DataFrame, not all counted levels appear in all groups."
    assert not prop_df["prop"].isna().any(), (
        f"Some groups have zero total count across all {counted_key} categories."
    )

    if as_percentage:
        prop_df["prop"] = prop_df["prop"] * 100

    # Assert that length of unique rows df[grouping_keys] equal to number of unique grouping combinations * unique counted_key
    n_unique_groupings = df_dropmissing[grouping_keys].drop_duplicates().shape[0]

    # Use counted_universe size if supplied
    n_unique_counted = (
        len(counted_universe)
        if counted_universe is not None
        else df_dropmissing[counted_key].nunique()
    )
    
    expected_rows = n_unique_groupings * n_unique_counted
    actual_rows = prop_df.shape[0]
    assert expected_rows ==  actual_rows, (
        f"Error in computing proportions: expected {expected_rows} rows "
        f"({n_unique_groupings} unique groupings * {n_unique_counted} unique counted_key), "
        f"but got {actual_rows} rows."
    )

    return prop_df

#import pandas as pd
#import janitor # Needs janitor for complete unlike compute_group_prop_complete
def compute_group_prop(
    df, grouping_keys, counted_key, complete = True,
):
    """
    Calculate proportions of a column in a DataFrame grouped based on grouping keys.

    Parameters:
        df (pd.DataFrame): Input DataFrame.
        grouping_keys (list): List of column names to group by.
        counted_key (str): Column name to use for counting and deriving proportions.
        complete (bool): If True, complete the DataFrame with missing combinations of grouping_keys and counted_key.
    Returns:
        pd.DataFrame: Processed DataFrame with counts and proportions of counted_key per group formed by grouping_keys.
    """

    df = df[grouping_keys + [counted_key]]
    prop_df = df.groupby(grouping_keys + [counted_key]).size().reset_index(name="count")
    prop_df["prop"] = prop_df.groupby(grouping_keys)["count"].transform(lambda x: x / x.sum())
    if complete:
        prop_df = prop_df.complete(
            counted_key, *grouping_keys,
            fill_value={"count": 0, "prop": 0}
        )
        prop_df["grouping_id"] = prop_df[grouping_keys].apply(
            lambda row: ".".join(row.values.astype(str)), axis=1
        )
    assert prop_df[counted_key].value_counts().unique().shape[0] == 1, "Error in completing the DataFrame"
    return prop_df

#import pandas as pd
def aggregate_by(df, meta, groupby, aggfunc):
    """
    Group df (obs x features) by group(s) in meta and aggregate with aggfunc.
    """
    meta = meta.loc[df.index]
    #combined = pd.concat([meta[groupby], df], axis=1)
    combined = pd.merge(
        meta[groupby], df, left_index=True, right_index=True, how="right"
    )
    return combined.groupby(groupby).agg(aggfunc)

# Append metadata from multiple CSVs

#import os
#import warnings
#import pandas as pd
#from functools import reduce
#from typing import Optional, List, Union

def merge_dfs(df_list, **kwargs):
    def pairwise_merge_dfs(left, right):
        return pd.merge(left, right, **kwargs)
    return reduce(pairwise_merge_dfs, df_list)

def append_metadata(
    df: pd.DataFrame,
    index_col: Union[str, int], #= "index_unique"
    append_metadata_paths: Optional[List[str]] = None,
    append_metadata_dfs: Optional[List[pd.DataFrame]] = None
    #**kwargs
):
    """
    Append multiple CSV tables into `df` by index.

    - Reads each CSV with `index_col` as index (keep_default_na=False)
    - Merges all CSVs together with `merge_dfs(..., how='left')`
    - Drops overlapping columns from `df` so appended values replace them
    - Left-merge the combined metadata onto `df`
    - Asserts row count unchanged and index order preserved of original `df`
    - Should not happen but warns about columns ending in '.duplicate' in case it already exists in any of the CSVs
    """

    if append_metadata_paths is None and not append_metadata_dfs:
        return df

    n_row_orig = df.shape[0]
    idx_orig = df.index

    sources = []
    append_df_lst = []
    if append_metadata_paths:
        sources.extend(append_metadata_paths)
    if append_metadata_dfs:
        sources.extend(append_metadata_dfs)

    for i, src in enumerate(sources):
        if isinstance(src, pd.DataFrame):
            tmp_df = src
            label = f"df[{i}]"
        elif isinstance(src, str):
            if not os.path.exists(src):
                raise FileNotFoundError(f"append_metadata(): File not found: {src}")
            tmp_df = pd.read_csv(src, keep_default_na=False, index_col=index_col)
            label = src
        else:
            raise TypeError(f"append_metadata(): Unsupported source type at position {i}: {type(src)!r}")

        assert not tmp_df.index.duplicated().any(), f"append_metadata(): Duplicate index in {label}"
        append_df_lst.append(tmp_df)

    if len(append_df_lst) == 0:
        return df

    append_df = merge_dfs(
        append_df_lst, left_index=True, right_index=True, how="outer", suffixes=("", ".duplicate")
    )
    # Drops rows not in df index streamlining the merge later
    append_df = append_df.reindex(df.index)

    shared_cols = df.columns.intersection(append_df.columns).tolist()
    df = df.drop(columns=shared_cols, inplace=False)
    df = df.merge(append_df, left_index=True, right_index=True, how="left")

    assert n_row_orig == df.shape[0], "append_metadata(): Number of rows changed after merging metadata"
    assert df.index.equals(idx_orig), "append_metadata(): Index order changed after merging metadata"

    # added _x and _y, which are the default suffixes of pd.merge
    duplicated_columns = df.columns[df.columns.str.endswith(('.duplicate', '_x', '_y'))].to_list()
    if len(duplicated_columns) > 0:
        warnings.warn(
            f"append_metadata(): Duplicated columns found after merging metadata: {duplicated_columns}"
        )

    return df

# %% Calculation functions

#import numpy as np
# More robust to outliers than mean
def tukey_trimean(x):
    q1 = np.percentile(x, 25)
    q2 = np.percentile(x, 50)
    q3 = np.percentile(x, 75)
    return (q1 + 2*q2 + q3) / 4

def get_broader_label(df, src_col, prefix_mapping):
    """
    Return broader labels by prefix matching values in a source column.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame
    src_col : str
        Source column name to check prefixes
    prefix_mapping : dict
        Dictionary mapping prefixes to broader labels
        e.g. {"myeloid.": "myeloid", "b.": "b", "nk.": "tnk", "t.": "tnk"}
        Note: More specific prefixes are checked first (sorted by length, longest first)
    
    Returns
    -------
    pd.Series
        Series of broader labels aligned to df.index.
    """
    # Sort prefixes by length (longest first) to match more specific patterns first
    sorted_prefixes = sorted(prefix_mapping.keys(), key=len, reverse=True)
    
    def _get_label(value):
        if pd.isna(value):
            return pd.NA
        value_str = str(value)
        for prefix in sorted_prefixes:
            if value_str.startswith(prefix):
                return prefix_mapping[prefix]
        return pd.NA
    
    return df[src_col].apply(_get_label)

# %% Rule-based categorisation of items based on presence/absence of features

#import pandas as pd
#import numpy as np

def assign_labels(criteria_dict, df):
    """
    Test each item against each label criteria.
    
    Parameters
    ----------
    criteria_dict : dict
        Dictionary mapping labels to criteria.
        Each label has a dict of criteria types ("all", "any", "none") 
        mapping to lists of features.
        
        Example:
            {
                "label_a": {
                    "all": ["feature1", "feature2"],
                    "any": ["feature3"]
            }
    df : pd.DataFrame
        DataFrame where rows are items and columns are features.
        Values must be 1 (presence) or 0 (absence).
    
    Returns
    -------
    pd.DataFrame
        DataFrame with shape (n_items, n_labels) where:
        - Rows are items (same index as input df)
        - Columns are labels
        - Values are 1 (item matches criteria) or 0 (doesn't match)
    
    Raises
    ------
    ValueError
        If df contains values other than 0 and 1.
    TypeError
        If criteria_dict or df are not the expected types.
    
    Notes
    -----
    - Multiple criterion groups within a label use OR logic
    - Missing features in the dataframe are silently ignored
    - Empty feature lists are skipped
    """
    # Input validation
    if not isinstance(criteria_dict, dict):
        raise TypeError("criteria_dict must be a dictionary")
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.empty:
        return pd.DataFrame(index=df.index)
    
    # Validate df contains only 0 and 1
    if not df.isin([0, 1]).all().all():
        raise ValueError("DataFrame must contain only 0 and 1 values")
    
    # Pre-allocate result dictionary for better performance
    result_dict = {}
    df_columns_set = set(df.columns)
    
    for label, criteria in criteria_dict.items():
        if not isinstance(criteria, dict):
            continue
            
        # Start with all False mask
        mask = pd.Series(False, index=df.index)
        
        # Process each criterion type
        for criterion_type, features in criteria.items():
            if not features or not isinstance(features, (list, tuple)):
                continue
            
            # Filter available features using set intersection
            available_features = [f for f in features if f in df_columns_set]
            
            if not available_features:
                continue
            
            # Apply criterion based on type
            if criterion_type == "all":
                criterion_mask = (df[available_features] == 1).all(axis=1)
            elif criterion_type == "any":
                criterion_mask = (df[available_features] == 1).any(axis=1)
            elif criterion_type == "none":
                criterion_mask = (df[available_features] == 0).all(axis=1)
            else:
                # Skip unknown criterion types
                continue
            
            # Use in-place OR operation
            mask |= criterion_mask
        
        # Store as int for faster DataFrame construction
        result_dict[label] = mask.astype(np.int8)
    
    # Construct DataFrame once from dict
    return pd.DataFrame(result_dict, index=df.index)

def categorise_items(assignment_df, sep="_"):
    """
    Helper function to categorise items based on assignment results.
    
    Parameters
                   }
 ----------
    assignment_df : pd.DataFrame
        Output from assign_labels function. Should contain only 0 and 1 values.
    sep : str, optional
        Separator to use when concatenating multiple labels for ambiguous items. Default is "_".
    
    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - "labels": str, single assigned label or status code
        - "labels_string": str, concatenated string of matched labels
        - "n_assigned": int, number of labels matched
    
    Raises
    ------
    TypeError
        If assignment_df is not a pandas DataFrame.
    ValueError
        If assignment_df is empty or contains invalid values.
    
    Notes
    -----
    Status definitions:
    - "unknown": Item matches no labels (n_assigned == 0)
    - "unambiguous": Item matches exactly one label (n_assigned == 1)
    - "ambiguous": Item matches multiple labels (n_assigned > 1)
    
    Label format:
    - Unambiguous: Uses the label name directly, labels_string is same as labels
    - Ambiguous: "z.ambiguous.{item_id}", labels_string concatenates all with "."
    - Unknown: "z.unknown.{item_id}", labels_string is same as labels
    """
    # Input validation
    if not isinstance(assignment_df, pd.DataFrame):
        raise TypeError("assignment_df must be a pandas DataFrame")
    if assignment_df.empty:
        raise ValueError("assignment_df cannot be empty")
    if not assignment_df.isin([0, 1]).all().all():
        raise ValueError("assignment_df must contain only 0 and 1 values")
    
    # Calculate n_assigned
    n_assigned = assignment_df.sum(axis=1)
    
    # Pre-compute matched labels using list comprehension
    columns = assignment_df.columns.tolist()
    matched_labels = [
        [columns[i] for i, val in enumerate(row) if val == 1]
        for row in assignment_df.values
    ]
    matched_labels_series = pd.Series(matched_labels, index=assignment_df.index)
    
    # Pre-allocate series for labels
    labels = pd.Series(index=assignment_df.index, dtype=str)
    labels_string = pd.Series(index=assignment_df.index, dtype=str)
    
    # Process each item
    for idx in assignment_df.index:
        n = n_assigned[idx]
        label_list = matched_labels_series[idx]
        
        if n == 0:
            # Unknown
            labels[idx] = f"z.unknown.{idx}"
            labels_string[idx] = idx
        elif n == 1:
            # Unambiguous
            label = label_list[0]
            labels[idx] = label
            labels_string[idx] = label
        else:
            # Ambiguous
            labels[idx] = f"z.ambiguous.{idx}"
            labels_string[idx] = sep.join(label_list)
            labels[idx] = f"{labels[idx]}.{labels_string[idx]}"
    
    # Construct and return DataFrame
    return pd.DataFrame({
        "labels": labels,
        "labels_string": labels_string,
        "n_assigned": n_assigned
    })


# Example usage of assign_labels and categorise_items

# df = pd.DataFrame({
# "feature1": [1, 1, 0, 1],
# "feature2": [1, 0, 0, 1],
# "feature3": [0, 1, 0, 0],
# "feature4": [0, 0, 0, 1]
# }, index=["item_a", "item_b", "item_c", "item_d"])

# criteria = {
# "type_x": {
#     "all": ["feature1", "feature2"]
# },
# "type_y": {
#     "any": ["feature3", "feature4"]
# }
# }

#assignments = assign_labels(criteria, df)
#summary = categorise_items(assignments)

# %% Functions to identify cutoffs in distributions

#import os, re
#import numpy as np
#import pandas as pd
#import matplotlib.pyplot as plt
#from sklearn.mixture import GaussianMixture
#from scipy.stats import gaussian_kde
#from scipy.signal import find_peaks

# ----- Helpers -----

def _sanitize(name, default="marker"):
    name = str(name) if name is not None else default
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)

# ----- Method 1: GMM -----
def gmm_cutoff(x):
    """Compute cutoff using a 2-component Gaussian Mixture."""
    x = pd.to_numeric(x, errors="coerce").dropna().values.reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, random_state=0).fit(x)
    proba = gmm.predict_proba(x)
    p = np.argsort(x.ravel())
    x_sorted, prob_sorted = x.ravel()[p], proba[p, 0]
    cut_idx = np.argmin(np.abs(prob_sorted - 0.5))
    cutoff = x_sorted[cut_idx]
    return cutoff, x.ravel(), None  # valleys_info=None for consistent interface

# ----- Method 2: Valley -----
def valley_cutoff(x):
    """Compute cutoff as the most relevant valley between peaks."""
    x = pd.to_numeric(x, errors="coerce").dropna().values
    xs = np.linspace(np.min(x), np.max(x), 512)
    kde = gaussian_kde(x)
    ys = kde(xs)

    peaks, _ = find_peaks(ys)
    valleys, _ = find_peaks(-ys)

    # ignore edge valleys
    edge = (xs[-1] - xs[0]) * 0.05
    valleys = [v for v in valleys if xs[0] + edge < xs[v] < xs[-1] - edge]

    # pick valley between two strongest peaks if possible
    if len(peaks) >= 2:
        top2 = np.sort(peaks[np.argsort(ys[peaks])[-2:]])
        valid_valleys = [v for v in valleys if top2[0] < v < top2[1]]
        chosen_idx = valid_valleys[np.argmin(ys[valid_valleys])] if valid_valleys else (
            valleys[np.argmin(ys[valleys])] if valleys else np.nan
        )
    else:
        chosen_idx = valleys[np.argmin(ys[valleys])] if valleys else np.nan

    cutoff = xs[chosen_idx] if not np.isnan(chosen_idx) else np.median(x)
    return cutoff, x, (xs, ys, valleys)

# ----- Method 3: Quantile -----
def quantile_cutoff(x, q=0.95):
    """Compute cutoff as a specific quantile of the data."""
    x = pd.to_numeric(x, errors="coerce").dropna().values
    cutoff = np.quantile(x, q)
    return cutoff, x, None  # valleys_info=None for consistent interface

# ----- Plot -----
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
def is_valid_bioseq(seq, seq_type="auto", canonical_only=False):
    """
    Check if a sequence is valid DNA or Protein.
    
    Parameters
    ----------
    seq : str
        Sequence to validate
    seq_type : str, optional
        Type of sequence to check: 'dna', 'protein', or 'auto' (default)
        'auto' will try DNA first, then protein
    canonical_only : bool, optional
        If True, only allow canonical characters:
        - DNA: A, C, G, T (plus gaps -, .)
        - Protein: 20 standard amino acids (plus gaps -, . and stop *)
        Default is False.
    
    Returns
    -------
    tuple or bool
        If seq_type is 'auto': returns (is_valid, seq_type) where is_valid is bool 
        and seq_type is 'dna', 'protein', or None
        If seq_type is 'dna' or 'protein': returns bool only
    """
    seq_str = str(seq).upper()
    
    # Define canonical character sets
    # Removed period to be strict, but can be present in alignment outputs e.g. from IMGT?
    canonical_dna = set("ACGT-")
    canonical_protein = set("ACDEFGHIKLMNPQRSTVWY*-")  # 20 standard AA + stop + gaps
    
    if seq_type == "auto":
        # Try DNA first
        try:
            DNA(seq_str)
            if canonical_only:
                if set(seq_str).issubset(canonical_dna):
                    return True, "dna"
                # If not canonical DNA, continue to try protein
            else:
                return True, "dna"
        except Exception:
            pass
        
        # Try Protein
        try:
            Protein(seq_str)
            if canonical_only:
                if set(seq_str).issubset(canonical_protein):
                    return True, "protein"
            else:
                return True, "protein"
        except Exception:
            pass
        
        return False, None
    
    elif seq_type == "dna":
        try:
            DNA(seq_str)
            if canonical_only:
                return set(seq_str).issubset(canonical_dna)
            return True
        except Exception:
            return False
    
    elif seq_type == "protein":
        try:
            Protein(seq_str)
            if canonical_only:
                return set(seq_str).issubset(canonical_protein)
            return True
        except Exception:
            return False
    
    else:
        raise ValueError("seq_type must be 'auto', 'dna', or 'protein'")

# # Usage examples:
# # Auto mode - returns tuple
# is_valid, seq_type = is_valid_bioseq("ATCG")
# print(f"Auto mode: Valid={is_valid}, Type={seq_type}")  # Valid=True, Type=dna

# # Specific type - returns bool only
# is_valid = is_valid_bioseq("ATCG", seq_type="dna")
# print(f"DNA mode: {is_valid}")  # True

# # Canonical only
# is_valid = is_valid_bioseq("ATCGN", seq_type="dna", canonical_only=True)
# print(f"DNA canonical: {is_valid}")  # False (N is not canonical)

# is_valid = is_valid_bioseq("ATCG", seq_type="dna", canonical_only=True)
# print(f"DNA canonical: {is_valid}")  # True

# %% Dealing with ambiguous/unknown labels

def clean_labels(
    s: pd.Series,
    remove_types: list[str] | None = None,
    patterns: dict[str, str] | None = None
) -> pd.Series:
    """
    Shared cleanup for label strings.
    
    Parameters
    ----------
    s : pd.Series
        Series of label strings to clean.
    remove_types : list[str], optional
        List of label types to remove. Options: "unknown", "ambiguous".
        If None, removes both by default.
    patterns : dict[str, str], optional
        Custom patterns to apply. Keys are pattern names, values are regex patterns.
        The matched pattern will be replaced with empty string.
    
    Returns
    -------
    pd.Series
        Cleaned label series.
    """
    s = s.copy()
    
    # Default patterns for known label types
    default_patterns = {
        "unknown": r"z\.unknown.*",
        "ambiguous": r"^z\.ambiguous\.\d+\."
    }
    
    # Determine which types to remove
    if remove_types is None:
        remove_types = ["unknown", "ambiguous"]
    
    # Apply default patterns for specified types
    for label_type in remove_types:
        if label_type in default_patterns:
            s = s.str.replace(default_patterns[label_type], "", regex=True)
    
    # Apply any custom patterns
    if patterns:
        for pattern in patterns.values():
            s = s.str.replace(pattern, "", regex=True)
    
    return s
