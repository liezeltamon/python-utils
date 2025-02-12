# %% Normalise ADT-seq data from CITE-seq

import anndata as ad
import scanpy as sc
import numpy as np
from typing import Literal

# os.chdir("..")

# -----

from scipy.stats import median_abs_deviation

def is_outlier(adata, metric: str, nmads: int):
    M = adata.obs[metric]
    outlier = (M < np.median(M) - nmads * median_abs_deviation(M)) | (
        np.median(M) + nmads * median_abs_deviation(M) < M
    )
    return outlier


import muon as mu
import pandas as pd

def normalise_adt(adata: ad.AnnData,
                  sample_var: str,
                  nmads: int = 5,
                  method: Literal["clr", "dsb"] = "clr",
                  adata_raw: ad.AnnData = None
                  ) -> ad.AnnData:
                        
    """
    Remove low-quality cells based on ADT QC metrics.
    Normalise ADT-seq data from CITE-seq using different methods.

    adata (ad.AnnData): ADT data.
    # For removing low-quality cells
    sample_var (str): Variable containing sample information.
    nmads (int): Number of median absolute deviations to consider a cell as an outlier based on QC metrics.
    # For normalisation
    method (str): Method to normalise ADT data. Options are "clr" and "dsb".
    adata_raw (ad.AnnData): Raw ADT data for DSB normalisation.
    """

    # Checks

    assert not adata.var_names.duplicated().any(), "Duplicated adt names."

    # Identify and remove low-quality cells

    sc.pp.calculate_qc_metrics(adata, inplace=True, percent_top=None)

    outliers = []
    for run in np.unique(adata.obs[sample_var]):
        adata_temp = adata[adata.obs[sample_var] == run].copy()
        adata_temp.obs["outlier"] = is_outlier(
            adata_temp, "log1p_total_counts", nmads
        ) | is_outlier(adata_temp, "log1p_n_genes_by_counts", nmads)
        outliers.append(adata_temp.obs["outlier"])
        print(f"{run}: outliers {adata_temp.obs.outlier.value_counts()[True]}")

    adata.obs["outliers"] = pd.concat(outliers)
    print(f"Total number of outliers: {adata.obs["outliers"].value_counts()}")

    # Remove low-quality cells
    adata = adata[adata.obs["outliers"] == False]

    # %% Normalise 
    
    adata.layers["counts"] = adata.X.copy()
    if method == "clr":
        adata.layers["clr"] = mu.prot.pp.clr(adata, inplace = False).X.toarray()
        print("Normalised using CLR.")
    elif method == "dsb":
        isotype_controls = [adt_name for adt_name in adata.var_names if "isotype" in adt_name.lower()]
        mu.prot.pp.dsb(adata, adata_raw, isotype_controls=isotype_controls, random_state=26)
        adata.layers["dsb"] = adata.X.copy()
        print("Normalised using DSB.")
    elif method == "adtnorm":
        # Refer to https://github.com/donnafarberlab/ADTnormPy/blob/main/ADTnormPyExampleUsage.ipynb
        raise ValueError("Need to write code for ADTnorm.")
    else:
        raise ValueError("Method not recognised.")

    return(adata)
