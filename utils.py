# General utility functions

# %% Pandas data manipulation functions

import pandas as pd
#import janitor

#import pandas as pd
def compute_group_prop_complete(
    df, grouping_keys, counted_key
):
    """
    Calculate proportions of a column in a DataFrame grouped based on grouping keys.

    Parameters:
        df (pd.DataFrame): Input DataFrame.
        grouping_keys (list): List of column names to group by.
        counted_key (str): Column name to use for counting and deriving proportions.
    Returns:
        pd.DataFrame: Processed DataFrame with counts and proportions of counted_key per group formed by grouping_keys.
    """

    counts_df = pd.crosstab(
        #[df[grouping_keys[0]], df[grouping_keys[1]]],
        [df[key] for key in grouping_keys],
        df[counted_key]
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
    assert prop_df[counted_key].value_counts().unique().shape[0] == 1, "Error in completing the DataFrame"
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

# %% Calculation functions

import numpy as np

#import numpy as np
# More robust to outliers than mean
def tukey_trimean(x):
    q1 = np.percentile(x, 25)
    q2 = np.percentile(x, 50)
    q3 = np.percentile(x, 75)
    return (q1 + 2*q2 + q3) / 4