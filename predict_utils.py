# Adapted from https://github.com/evanpeikon/Build_A_Biomarker/tree/main

import pandas as pd
from sklearn.model_selection import train_test_split

def train_val_test_split(
    data,
    output_name,
    test_size_1=0.20,
    test_size_2=0.20,
    random_state=13,
    stratify=True,
    verbose=True,
):
    """
    Split a supervised prediction table into train/validation/test or train_val/test.

    If test_size_2 is None, skip the validation split and return:
        x_train_val, y_train_val, x_test, y_test

    Otherwise return:
        x_train, x_val, y_train, y_val, x_test, y_test
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if output_name not in data.columns:
        raise ValueError(f"output_name not found in data columns: {output_name}")
    if not 0 < test_size_1 < 1:
        raise ValueError("test_size_1 must be between 0 and 1")
    if test_size_2 is not None and not 0 < test_size_2 < 1:
        raise ValueError("test_size_2 must be None or between 0 and 1")

    x = data.drop(columns=[output_name])
    y = data[output_name]
    if y.isna().any():
        raise ValueError("target column contains missing labels")

    stratify_y = y if stratify else None
    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x,
        y,
        test_size=test_size_1,
        stratify=stratify_y,
        shuffle=True,
        random_state=random_state,
    )

    if test_size_2 is None:
        if verbose:
            _print_split_summary("Train/validation set", x_train_val, y_train_val, len(x))
            _print_split_summary("Test set", x_test, y_test, len(x))
        return x_train_val, y_train_val, x_test, y_test

    stratify_train_val = y_train_val if stratify else None
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=test_size_2,
        stratify=stratify_train_val,
        shuffle=True,
        random_state=random_state,
    )

    if verbose:
        _print_split_summary("Training set", x_train, y_train, len(x))
        _print_split_summary("Validation set", x_val, y_val, len(x))
        _print_split_summary("Test set", x_test, y_test, len(x))

    return x_train, x_val, y_train, y_val, x_test, y_test


def _print_split_summary(name, x_split, y_split, n_total):
    print(f"\n{name}:")
    print(f"  X shape: {x_split.shape}")
    print(f"  y shape: {y_split.shape}")
    print(f"  Proportion of total: {len(x_split) / n_total * 100:.1f}%")
    print(f"  Class distribution: {y_split.value_counts().to_dict()}")
