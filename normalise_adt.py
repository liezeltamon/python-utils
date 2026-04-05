# %% Normalise ADT-seq data from CITE-seq

import warnings
import anndata as ad
import scanpy as sc
import numpy as np
from typing import Literal, List

# os.chdir("..")

# -----

from scipy.stats import median_abs_deviation

def is_outlier(values: List[float], nmads: int, side: str = "both"):
    median = np.median(values)
    mad = median_abs_deviation(values)
    
    if side == "both":
        outlier = (values < median - nmads * mad) | (values > median + nmads * mad)
    elif side == "low":
        outlier = values < median - nmads * mad
    elif side == "high":
        outlier = values > median + nmads * mad
    else:
        raise ValueError("is_outlier(): Invalid value for 'side'. Choose from 'both', 'low', or 'high'.")
    
    return outlier


import warnings
import muon as mu
import pandas as pd

def normalise_adt(adata: ad.AnnData,
                  sample_var: str,
                  filter_outliers: bool = False,
                  nmads: int = 5,
                  side: str = "both",
                  methods: List[Literal["none", "clr", "dsb", "adtnorm"]] | None = None,
                  clr_per_sample: bool = True,
                  adata_raw: ad.AnnData = None
                  ) -> ad.AnnData:
                        
    """
    (Optional) Remove low-quality cells based on ADT QC metrics.
    Normalise ADT-seq data from CITE-seq using different methods.

    adata (ad.AnnData): ADT data.
    # For removing low-quality cells
    sample_var (str): Variable containing sample information.
    nmads (int): Number of median absolute deviations to consider a cell as an outlier based on QC metrics.
    # For normalisation
    methods (List[Literal["clr", "dsb"]]): Normalisation methods to use.
    clr_per_sample (bool): If True, perform CLR normalization per sample (default). If False, perform global CLR.
    adata_raw (ad.AnnData): Raw ADT data for DSB normalisation.
    """

    if methods is None:
        methods = ["clr"]

    # Checks

    assert not adata.var_names.duplicated().any(), "Duplicated adt names."

    # Identify and mark low-quality cells

    sc.pp.calculate_qc_metrics(adata, inplace=True, percent_top=None)

    # Identify outliers
    outliers = []
    for run in np.unique(adata.obs[sample_var]):
        adata_temp = adata[adata.obs[sample_var] == run].copy()
        adata_temp.obs["outlier"] = (
            is_outlier(adata_temp.obs["log1p_total_counts"], nmads=nmads, side=side) | 
            is_outlier(adata_temp.obs["log1p_n_genes_by_counts"], nmads=nmads, side=side)
        )
        outliers.append(adata_temp.obs["outlier"])
        warnings.warn("Fix display of number of outliers per run")
        #print(f"{run}: outliers {adata_temp.obs.outlier.value_counts()[True]}")

    adata.obs["outliers"] = pd.concat(outliers)
    print(f"Total number of outliers: {adata.obs["outliers"].value_counts()}")

    if filter_outliers:
        # Remove low-quality cells
        adata = adata[adata.obs["outliers"] == False].copy()

    # %% Normalise 
    
    adata.layers["counts"] = adata.X.copy()
    if "none" in methods:
        print("No normalisation applied.")
    if "clr" in methods:
        if clr_per_sample:
            # Per-sample CLR normalization (default) - maintains cell order of input
            original_index = adata.obs.index.copy()
            clr_results = np.zeros_like(
                adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
            )
            for sample in np.unique(adata.obs[sample_var]):
                sample_mask = adata.obs[sample_var] == sample
                adata_sample = adata[sample_mask].copy()
                clr_sample = mu.prot.pp.clr(adata_sample, inplace=False).X
                if type(clr_sample) is not np.ndarray:
                    clr_sample = clr_sample.toarray()
                clr_results[sample_mask] = clr_sample
            adata.layers["clr"] = clr_results
            # Assert that cell order is maintained
            assert (adata.obs.index == original_index).all(), "normalise_adt(): Cell order was not maintained during per-sample CLR normalization"
            print("Normalised using CLR (per-sample)")
        else:
            # Global CLR normalization
            adata.layers["clr"] = mu.prot.pp.clr(adata, inplace=False).X
            if type(adata.layers["clr"]) is not np.ndarray:
                adata.layers["clr"] = adata.layers["clr"].toarray()
            print("Normalised using CLR (global)")
    if "dsb" in methods:
        # https://github.com/niaid/dsb/issues/35
        # https://github.com/scverse/muon/issues/131
        warnings.warn("This part of the code has to be revisited because there is a reproducibility issue with the python implementation")
        adata.X = adata.layers["counts"].copy()
        isotype_controls = [adt_name for adt_name in adata.var_names if "isotype" in adt_name.lower()]
        mu.prot.pp.dsb(adata, adata_raw, isotype_controls=isotype_controls, random_state=26)
        adata.layers["dsb"] = adata.X.copy()
        print("Normalised using DSB.")
    if "adtnorm" in methods:
        # Refer to https://github.com/donnafarberlab/ADTnormPy/blob/main/ADTnormPyExampleUsage.ipynb
        raise ValueError("Need to write code for ADTnorm.")

    return(adata)
