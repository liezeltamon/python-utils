"""Counts and within-group proportions for categorical observations."""

import pandas as pd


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
