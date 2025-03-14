# %% Functions to merge multiple dataframes in a list based on column name or index

import pandas as pd
from functools import reduce, partial

def merge_dfs(df_list, **kwargs):
    def pairwise_merge_dfs(left, right):
        return pd.merge(left, right, **kwargs)
    return reduce(pairwise_merge_dfs, df_list)
