"""Append metadata tables while preserving the reference row order."""

import os
import warnings
from typing import List, Optional, Union

import pandas as pd

from .merge_dfs import merge_dfs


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
