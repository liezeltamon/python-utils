"""Aggregate a feature table according to aligned metadata groups."""

import pandas as pd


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
