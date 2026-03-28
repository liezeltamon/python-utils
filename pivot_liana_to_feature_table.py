# %%

# Notes on liana scores:
# "Rank_Aggregate returns `magnitude_rank`, `specificity_rank`. magnitude_rank and specificity_rank respectively represent an aggregate of the `magnitude`- and `specificity`-related scoring functions from the different methods." - https://liana-py.readthedocs.io/en/latest/notebooks/basic_usage.html
# magnitude_rank - "Since the “magnitude_rank” from LIANA represents a score where the values closest to 0 represent the most probable communication events, we need to invert the communication scores to use it with Tensor-cell2cell. See the parameter “inverse_fun” below for further details for transforming this score." Developers use "inverse_fun=lambda x: 1 - x" - https://www.sciencedirect.com/science/article/pii/S2667237524000894?via%3Dihub
# Developers used magnitude_rank for MOFA (https://liana-py.readthedocs.io/en/latest/notebooks/mofatalk.html)

import numpy as np

def pivot_liana_to_feature_table(
        df, value_col, sample_key, fill_value=None, min_variance=0, filter_by_pval_threshold=0.05, transform=False
):

    """
    Transform a LIANA dataframe into a sample x feature table.
    
    Parameters:
        df: LIANA dataframe
        value_col: column to use as values (e.g. 'lr_means', 'scaled_weight')
        fill_value: value to fill missing sample/feature combinations (default: NaN)
    
    Returns:
        DataFrame with samples as rows and <ligand_receptor>.<source-target> as columns
    """
    df = df.copy()
    df["feature"] = (
        df["ligand_complex"] + "_" + df["receptor_complex"]
        + "." + df["source"] + "-" + df["target"]
    )

    duplicates = df.duplicated(subset=[sample_key, "feature"], keep=False)
    assert not duplicates.any(), f"Duplicate {sample_key}/feature combinations found"

    # Filter out if pvalue all not significant for cellphone_pvals and cellchat_pvals
    # Not circular as pvalue tests whether enriched in a sample (verify)
    if filter_by_pval_threshold is not None:
        pval_cols = [col for col in df.columns if col.endswith("pvals")]
        if len(pval_cols) == 0:
            print("Warning: no pvalue columns found for filtering")
        else:
            n_before = df.shape[0]
            #df["ref_pvalue"] = df[pval_cols].min(axis=1) # Consider if at least 1 significant
            df["ref_pvalue"] = df[pval_cols].max(axis=1) # Consider if all significant
            df = df[df["ref_pvalue"] < filter_by_pval_threshold]
            n_after = df.shape[0]
            print(f"Filtered by p-value threshold {filter_by_pval_threshold}: kept {n_after}/{n_before} interactions")
            df = df.drop(columns=["ref_pvalue"])
    
    # Pivot to sample x feature table

    result = df.pivot(
        index=sample_key,
        columns="feature",
        values=value_col
    ).rename_axis(None, axis=1).rename_axis(sample_key)

    if fill_value is not None:
        result = result.fillna(fill_value)

    if value_col == "magnitude_rank":
        # Invert the magnitude_rank score so that higher values represent stronger communication
        # Do later so fill_value logic applies to the original score (e.g. if fill_value=1, it means "no communication" for magnitude_rank)
        result = 1 - result
        print(f"Inverted {value_col} scores so that higher values represent stronger communication")

    if min_variance is not None:
        variance = result.var()
        n_before = result.shape[1]
        result = result.loc[:, variance > min_variance]
        n_after = result.shape[1]
        print(f"Variance filter: kept {n_after}/{n_before} features (>= {min_variance})")

    if transform:
        # Logit transform the scores to make them more suitable for downstream modeling
        epsilon = 1e-6
        result = result.clip(epsilon, 1 - epsilon) # Avoid inf values from logit transform
        result = np.log(result / (1 - result))
        print(f"Logit transformed {value_col} scores")

    return result

# Example usage:
# import os
# import pandas as pd
# #os.chdir("../..")

# liana_df = pd.read_csv("results/cell_comm/archive/liana_results_by_sample.csv")
# feature_table = pivot_liana_to_feature_table(liana_df, value_col="magnitude_rank", fill_value=1)
