# %% Normalise ADT-seq data from CITE-seq

import anndata as ad
import scanpy as sc
import muon as mu

from typing import Literal

def normalise_adt(adata: ad.AnnData,
                  method: Literal["clr", "dsb"] = "clr",
                  # For dsb normalisation
                  adata_raw: ad.AnnData = None,
                  ) -> ad.AnnData:
                        
    """
    Normalise ADT-seq data from CITE-seq using different methods
    """

    # Checks

    assert not adata.var_names.duplicated().any(), "Duplicated adt names."

    # Identify and remove low-quality cells

    sc.pp.calculate_qc_metrics(adata, inplace=True, percent_top=None)

    outliers = []
    for run in np.unique(adata.obs[seq_run_var]):
        adata_temp = adata[adata.obs[seq_run_var] == run].copy()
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
    elif method == "dsb":
        isotype_controls = [adt_name for adt_name in adata.var_names if "isotype" in adt_name.lower()]
        mu.prot.pp.dsb(adata, adata_raw, isotype_controls=isotype_controls, random_state=26)
    elif method == "adtnorm":
        # Refer to https://github.com/donnafarberlab/ADTnormPy/blob/main/ADTnormPyExampleUsage.ipynb
        raise ValueError("Need to write code for ADTnorm.")
    else:
        raise ValueError("Method not recognised.")

    return(adata)
