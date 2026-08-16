# %% Functions to merge multiple dataframes in a list based on column name or index
# NOTE: This function has been migrated to utils.py but is kept here for backward compatibility

import pandas as pd
from functools import reduce

def merge_dfs(df_list, **kwargs):
    def pairwise_merge_dfs(left, right):
        return pd.merge(left, right, **kwargs)
    return reduce(pairwise_merge_dfs, df_list)
