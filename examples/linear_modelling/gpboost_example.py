"""Demonstrate the GPBoost mixed-model utilities with the Grunfeld data."""

import gpboost as gpb
import pandas as pd
from statsmodels.datasets import grunfeld

from python_utils.linear_modelling.gpboost import fit_lmm


def main():
    """Prepare the example design matrices and fit the mixed model."""
    # Load the same demonstration dataset used by the original scratch script.
    data = grunfeld.load_pandas().data
    group_data = data[["year"]]
    X = data[["firm", "value", "capital"]]
    y = data["invest"]
    likelihood = "gaussian"

    # Demonstrate the original dummy-coding setup for selected firms.
    series = X["firm"]
    is_include = X["firm"].isin(["American Steel", "General Motors"])
    ordered = False
    category_order = sorted(series[is_include].unique().tolist())
    series = pd.Categorical(
        X.loc[is_include, "firm"],
        categories=category_order,
        ordered=ordered,
    )
    pd.get_dummies(series, drop_first=True).astype(int)

    # Retain the original direct GPBoost fit, using its declared design matrix.
    gp_model = gpb.GPModel(group_data=group_data, likelihood=likelihood)
    gp_model.fit(y=y, X=X, params={"std_dev": True})
    gp_model.summary()

    # Exercise the reusable wrapper extracted from the original script.
    fit_lmm(X, y, group_data, likelihood)


if __name__ == "__main__":
    main()
