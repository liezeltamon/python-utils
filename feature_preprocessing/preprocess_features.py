"""Feature-table filtering by missingness and observed variation."""

import numpy as np
import pandas as pd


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
