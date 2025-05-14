# General utility functions

import pandas as pd
import janitor

def compute_group_prop(
    df, grouping_keys, counted_key, complete = True,
):
    """
    Calculate proportions of a column in a DataFrame grouped based on grouping keys.

    Parameters:
        df (pd.DataFrame): Input DataFrame.
        grouping_keys (list): List of column names to group by.
        counted_key (str): Column name to use for counting and deriving proportions.
        complete (bool): If True, complete the DataFrame with missing combinations of grouping_keys and label_key.
    Returns:
        pd.DataFrame: Processed DataFrame with counts and proportions of counted_key per group formed by grouping_keys.
    """

    df = df[grouping_keys + [counted_key]]
    prop_df = df.groupby(grouping_keys + [counted_key]).size().reset_index(name="count")
    prop_df["prop"] = prop_df.groupby(grouping_keys)["count"].transform(lambda x: x / x.sum())
    prop_df["counted_id"] = prop_df[counted_key]
    if complete:
        prop_df = prop_df.complete(
            counted_key, *grouping_keys,
            fill_value={"count": 0, "prop": 0}
        )
        prop_df["grouping_id"] = prop_df[grouping_keys].apply(
            lambda row: ".".join(row.values.astype(str)), axis=1
        )
    assert prop_df["counted_id"].value_counts().unique().shape[0] == 1, "Error in completing the DataFrame"
    return prop_df
