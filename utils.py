# General utility functions

import pandas as pd
import numpy as np

# %% Pandas data manipulation functions

#import pandas as pd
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

#import numpy as np
# More robust to outliers than mean
def tukey_trimean(x):
    q1 = np.percentile(x, 25)
    q2 = np.percentile(x, 50)
    q3 = np.percentile(x, 75)
    return (q1 + 2*q2 + q3) / 4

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

def categorise_items(assignment_df):
    """
    Helper function to categorise items based on assignment results.
    
    Parameters
    ----------
    assignment_df : pd.DataFrame
        Output from assign_labels function. Should contain only 0 and 1 values.
    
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
            labels_string[idx] = "_".join(label_list)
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

# %%
