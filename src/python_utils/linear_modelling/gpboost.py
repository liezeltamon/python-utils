"""Linear mixed-model utilities implemented with GPBoost."""

import gpboost as gpb
import numpy as np
import pandas as pd
import scipy.stats as stats


def fit_lmm(
    X: pd.DataFrame,
    y: pd.Series,
    group_data: pd.DataFrame,
    likelihood: str = "gaussian"
) -> pd.DataFrame:
    """
    Fit a linear mixed model (LMM) using GPBoost and return model coefficients,
    z-values, p-values, and covariance parameters.

    Parameters:
        x (pd.DataFrame): Design matrix of fixed effects (independent variables).
        y (pd.Series): Response variable (dependent variable).
        group_data (pd.DataFrame): Grouping data for random effects.
        likelihood (str): Likelihood function to use (default: "gaussian").
                          See GPBoost documentation for options.
                          Transform accordingly if needed.

    Returns:
        pd.DataFrame: A DataFrame containing model coefficients, z-values,
                      p-values, and covariance parameters.
    """

    x = X.copy()
    # Check if the intercept column exists, and add it if not
    if not x.columns.isin(["intercept"]).any():
        print("Adding intercept column to X.")
        x.loc[:, "intercept"] = 1

    # Initialise and fit the model
    gp_model = gpb.GPModel(group_data=group_data, likelihood=likelihood)
    gp_model.fit(y=y, X=x, params={"std_dev": True})
    gp_model.summary()

    # Collect and assemble outputs

    # Based on https://towardsdatascience.com/generalized-linear-mixed-effects-models-in-r-and-python-with-gpboost-89297622820c/?sk=2a4b12edb915d3ff8c86cc01175eea97
    coef_df = gp_model.get_coef()
    z_values = coef_df.loc["Param."] / coef_df.loc["Std. dev."]
    z_values.name = "z-value"
    p_values = 2 * stats.norm.cdf(-np.abs(z_values))
    p_values = pd.Series(p_values, index = z_values.index, name = "p-value")
    z_p_df = pd.concat([z_values, p_values], axis = 1).T
    # Of random effects
    covariance_params_df = gp_model.get_cov_pars()
    # Assemble
    output_df = pd.concat([coef_df, z_p_df], axis=0)
    output_df = output_df.join(covariance_params_df, how="outer")

    return output_df

# Functions for dealing with categorical variables depending whether levels are unordered or ordered


def encode_as_dummies(
        series: pd.Series,
        cat_order: list = None,
        is_ordered: bool = False
) -> pd.DataFrame:

    """
    Perform dummy coding on a categorical series depending on whether ordered or unordered.

    Parameters:
        series (pd.Series): Categorical series to be dummy coded.
        ordered (bool): If True, treat the categories in `cat_order` as ordered.

    Returns:
        pd.DataFrame: DataFrame with dummy coded variables.
    """

    if not pd.api.types.is_categorical_dtype(series):
        if cat_order is None:
            cat_order = sorted(series.unique().tolist())
    else:
        # Use existing categories if series is already categorical
        if cat_order is None:
            cat_order = series.cat.categories.tolist()

    series = series.astype(pd.api.types.CategoricalDtype(categories=cat_order, ordered=is_ordered))
    if is_ordered:
        dummies = series.cat.codes
    else:
        dummies = pd.get_dummies(series, drop_first=True).astype(int)

    return dummies

# %% For testing functions
