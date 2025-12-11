# %% Normalise ADT-seq data from CITE-seq

import warnings
import anndata as ad
import scanpy as sc
import numpy as np
from typing import Literal, List
from scipy.stats import median_abs_deviation
from scipy.sparse import issparse, vstack as sparse_vstack
import muon as mu
import pandas as pd


def is_outlier(values: List[float], nmads: int, side: str = "both") -> np.ndarray:
    """Identify outliers based on median absolute deviation."""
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


def normalise_adt(
    adata: ad.AnnData,
    sample_var: str,
    filter: bool = True,
    nmads: int = 5,
    side: str = "both",
    methods: List[Literal["none", "clr", "dsb"]] = ["clr"],
    adata_raw: ad.AnnData = None,
    normalise_per_sample: bool = True
) -> ad.AnnData:
    """
    Remove low-quality cells (optional) and normalise ADT-seq data from CITE-seq.

    Parameters
    ----------
    adata : ad.AnnData
        ADT data.
    sample_var : str
        Variable containing sample information for QC filtering and normalisation.
    filter : bool, default=True
        Whether to filter low-quality cells.
    nmads : int, default=5
        Number of median absolute deviations to consider a cell as an outlier.
    side : str, default="both"
        Direction for outlier detection ('both', 'low', 'high').
    methods : List[Literal["none", "clr", "dsb"]], default=["clr"]
        Normalisation methods to use.
    adata_raw : ad.AnnData, optional
        Raw ADT data for DSB normalisation.
    normalise_per_sample : bool, default=True
        Whether to perform normalisation per sample.

    Returns
    -------
    ad.AnnData
        Normalised AnnData object with new layers.
    """
    # Validate inputs
    if not isinstance(adata, ad.AnnData):
        raise TypeError("adata must be an AnnData object")
    if adata.var_names.duplicated().any():
        raise ValueError("Duplicated ADT names found")
    if sample_var not in adata.obs.columns:
        raise ValueError(f"sample_var '{sample_var}' not found in adata.obs")
    if "dsb" in methods and adata_raw is None:
        raise ValueError("adata_raw required for DSB normalisation")
    
    # QC metrics and filtering
    sc.pp.calculate_qc_metrics(adata, inplace=True, percent_top=None)
    
    if filter:
        _filter_outliers(adata, sample_var, nmads, side)
    
    # Store raw counts
    adata.layers["counts"] = adata.X.copy()
    
    # Normalise
    if "none" in methods:
        print("No normalisation applied.")
        return adata
    
    if normalise_per_sample:
        print(f"Normalising per sample using '{sample_var}'")
        _normalise_per_sample(adata, adata_raw, methods, sample_var)
    else:
        print("Normalising all samples together")
        _normalise_all(adata, adata_raw, methods)
    
    return adata


def _filter_outliers(adata: ad.AnnData, sample_var: str, nmads: int, side: str) -> None:
    """Identify and mark outlier cells based on QC metrics."""
    outliers_list = []
    
    for run in np.unique(adata.obs[sample_var]):
        adata_temp = adata[adata.obs[sample_var] == run].copy()
        adata_temp.obs["outlier"] = (
            is_outlier(adata_temp.obs["log1p_total_counts"], nmads=nmads, side=side) | 
            is_outlier(adata_temp.obs["log1p_n_genes_by_counts"], nmads=nmads, side=side)
        )
        outliers_list.append(adata_temp.obs["outlier"])
        n_outliers = adata_temp.obs["outlier"].sum()
        n_total = len(adata_temp.obs)
        print(f"{run}: {n_outliers} outliers / {n_total} cells ({n_outliers/n_total*100:.1f}%)")
    
    adata.obs["outliers"] = pd.concat(outliers_list)
    total_outliers = adata.obs["outliers"].sum()
    total_cells = len(adata.obs)
    print(f"Total: {total_outliers} outliers / {total_cells} cells ({total_outliers/total_cells*100:.1f}%)")


def _normalise_all(adata: ad.AnnData, adata_raw: ad.AnnData, methods: List[str]) -> None:
    """Normalise all samples together."""
    if "clr" in methods:
        result = mu.prot.pp.clr(adata, inplace=False)
        adata.layers["clr"] = result.X.toarray() if issparse(result.X) else result.X
        print("Normalised using CLR.")
    
    if "dsb" in methods:
        warnings.warn("DSB implementation has reproducibility issues in Python", UserWarning)
        adata.X = adata.layers["counts"].copy()
        isotype_controls = [name for name in adata.var_names if "isotype" in name.lower()]
        mu.prot.pp.dsb(adata, adata_raw, isotype_controls=isotype_controls, random_state=26)
        adata.layers["dsb"] = adata.X.copy()
        print("Normalised using DSB.")


def _normalise_per_sample(
    adata: ad.AnnData, 
    adata_raw: ad.AnnData, 
    methods: List[str], 
    sample_var: str
) -> None:
    """Normalise each sample separately, preserving cell order."""
    # Validate sample alignment if raw data provided
    if adata_raw is not None and sample_var not in adata_raw.obs.columns:
        raise ValueError(f"sample_var '{sample_var}' not found in adata_raw.obs")
    
    samples = adata.obs[sample_var].unique()
    n_cells = len(adata)
    n_features = adata.n_vars
    is_sparse = issparse(adata.X)
    
    for method in methods:
        if method == "none":
            continue
        
        print(f"Normalising using {method.upper()}...")
        
        # Pre-allocate or collect results
        if is_sparse:
            normalised_parts = []
        else:
            normalised_data = np.zeros((n_cells, n_features))
        
        cell_idx = 0
        
        for sample in samples:
            print(f"  Processing sample: {sample}")
            
            # Get indices for this sample (preserves order)
            sample_mask = adata.obs[sample_var] == sample
            sample_indices = np.where(sample_mask)[0]
            adata_sample = adata[sample_mask].copy()
            n_sample_cells = len(adata_sample)
            
            # Normalise
            if method == "clr":
                result = mu.prot.pp.clr(adata_sample, inplace=False)
                norm_result = result.X
            
            elif method == "dsb":
                if adata_raw is None:
                    raise ValueError("adata_raw required for DSB normalisation")
                
                adata_raw_sample = adata_raw[adata_raw.obs[sample_var] == sample].copy()
                warnings.warn("DSB implementation has reproducibility issues in Python", UserWarning)
                
                adata_sample.X = adata_sample.layers["counts"].copy()
                isotype_controls = [name for name in adata_sample.var_names 
                                  if "isotype" in name.lower()]
                mu.prot.pp.dsb(
                    adata_sample, 
                    adata_raw_sample, 
                    isotype_controls=isotype_controls, 
                    random_state=26
                )
                norm_result = adata_sample.X
            
            else:
                raise ValueError(f"Unknown method: {method}")
            
            # Store results in correct order
            if is_sparse:
                normalised_parts.append((sample_indices, norm_result))
            else:
                norm_array = norm_result.toarray() if issparse(norm_result) else norm_result
                normalised_data[sample_indices] = norm_array
        
        # Assign to layer
        if is_sparse:
            # Reconstruct in original order
            sorted_parts = sorted(normalised_parts, key=lambda x: x[0][0])
            adata.layers[method] = sparse_vstack([part[1] for part in sorted_parts])
        else:
            adata.layers[method] = normalised_data
        
        print(f"Normalised using {method.upper()} per sample.")
