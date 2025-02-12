#%% Merge 10x CITE-seq data then optionally filter features and return as MuData object

import os
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import muon as mu
from typing import Literal, Union, Optional

# %%
#os.chdir("../")

# Temporary variables for writing code
# data_dir = os.path.join("data", "cellranger")
# whitelist_dir = os.path.join("results", "process_droplets", "filter", "conventional_default")
# whitelist_filename = "whitelist.txt"
# metadata_dir = "results/create_metadata/merge_metadata/process_droplets_batch"
# metadata_filename = "barcode_metadata.csv"
# %%

def read_merge_10x_data(data_dir: str,
                        whitelist_dir: Optional[str] = None,
                        whitelist_filename: Optional[str] = None,
                        metadata_dir: Optional[str] = None,
                        metadata_filename: Optional[str] = None,
                        filter_genes_min_cells: int = 1,
                        output_type: Literal["anndata", "mudata"] = "anndata",
                        n_runs: int = None,
                        ) -> Union[ad.AnnData, mu.MuData]:
    """
    Reads and merges multiple CITE-seq 10x from .h5 files and returns a MuData object. 
    GEX features can be optionally filtred. Currently expects CITE-seq data but can be made more generic. 
    Also, can be modified to sample cells and/or features for quick testing.
    Modify to integrate metadata information.

    Parameters:
    data_dir (str): Path to directory containing .h5 files.
    whitelist_dir (str): Path to directory containing whitelist files.
    whitelist_filename (str): Filename of whitelist files.
    filter_genes_min_cells (int): Minimum number of cells a gene must be detected in to be retained.

    Returns:
    muon.MuData: MuData object containing merged anndata objects.
    """

    run_ids = [id for id in os.listdir(data_dir)]
    if n_runs is not None:
         run_ids = run_ids[:n_runs]
    assert len(run_ids) == len(set(run_ids)), "Duplicate run ids or sample runs."
    
    rna_adata_dict = {}
    prot_adata_dict = {}

    for run_id in run_ids:

        data_path = os.path.join(data_dir, run_id, "raw_feature_bc_matrix.h5")
        whitelist_path = os.path.join(whitelist_dir, run_id, whitelist_filename)
        metadata_path = os.path.join(metadata_dir, run_id, metadata_filename)
        
        # Create MuData object

        # = sc.read_10x_h5(data_path, gex_only=False)
        mdata = mu.read_10x_h5(data_path)
        
        prot_adata = mdata["prot"]
        rna_adata = mdata["rna"]

        # Exclude HTO data from Antibody Capture AnnData
        
        # Because "'MuData' object does not support item assignment"
        is_not_hto = ~ prot_adata.var["gene_ids"].str.contains("hto", case=False)
        prot_adata = prot_adata[:,is_not_hto].copy()
        
        # Make sure that modalities have the same order and no duplicate indices i.e. barcodes as assumed by downstream code
         
        assert rna_adata.obs.index.equals(prot_adata.obs.index), f"{run_id}: Barcode order differs between modalities."
        assert not prot_adata.obs.index.duplicated().any(), f"{run_id}: Protein modality barcode duplicated."
        assert not rna_adata.obs.index.duplicated().any(), f"{run_id}: RNA modality barcode duplicated."
        
        # Filter cells based on whitelist

        if whitelist_dir is not None:
          with open(whitelist_path, 'r') as f:
             #barcode_whitelist = f.read().split("\n")
             # Also checks for empty strings unlike above
             barcode_whitelist = f.read().splitlines()

             barcode_whitelist = [barcode for barcode in barcode_whitelist if barcode != ""]
        
             is_in_whitelist = rna_adata.obs.index.isin(barcode_whitelist)
             rna_adata = rna_adata[is_in_whitelist,:].copy()
             prot_adata = prot_adata[is_in_whitelist,:].copy()

        # Add metadata to rna modality
        
        if metadata_dir is not None:
          meta_df = pd.read_csv(os.path.join(metadata_dir, run_id, metadata_filename), index_col=None)
          assert not meta_df["Barcode"].duplicated().any(), f"{run_id}: Metadata have duplicated barcodes."

          # Join current rna.adata.obs with metadata using barcode information
          obs_order_orig = rna_adata.obs.index
          rna_adata.obs = rna_adata.obs.reset_index().rename(columns={'index': 'Barcode'}).merge(meta_df, on="Barcode", how="left")
          assert np.array_equal(rna_adata.obs["Barcode"].values, obs_order_orig.values), f"{run_id}: Barcode order changed after joining metadata."

        else:
          rna_adata.obs = rna_adata.obs.reset_index().rename(columns={'index': 'Barcode'})
          rna_adata.obs["seq_run_id"] = run_id

        # Add metadata to protein modality

        prot_adata.obs = prot_adata.obs.reset_index().rename(columns={'index': 'Barcode'})
        prot_adata.obs["seq_run_id"] = run_id

        # Change index to seq_run_id-Barcode to make indexes unique still after concatenating from all seq. runs
        
        warnings.warn("Consider modifying the index_unique used as it is currently very long, making sure it is not confusing though.", UserWarning)
        rna_adata.obs["index_unique"] = rna_adata.obs["seq_run_id"].astype(str) + "-" + rna_adata.obs["Barcode"].astype(str)
        prot_adata.obs["index_unique"] = prot_adata.obs["seq_run_id"].astype(str) + "-" + prot_adata.obs["Barcode"].astype(str)
        rna_adata.obs.set_index("index_unique", inplace=True)
        prot_adata.obs.set_index("index_unique", inplace=True)

        # CHECK AGAIN - Make sure that modalities have the same order and no duplicate indices i.e. barcodes as assumed by downstream code
         
        assert rna_adata.obs.index.equals(prot_adata.obs.index), f"{run_id}: Barcode order differs between modalities."
        assert not prot_adata.obs.index.duplicated().any(), f"{run_id}: Protein modality barcode duplicated."
        assert not rna_adata.obs.index.duplicated().any(), f"{run_id}: RNA modality barcode duplicated."

        # Make features unique

        rna_adata.var_names_make_unique()
        prot_adata.var_names_make_unique()

        # Collect adata objects in lists
        
        rna_adata_dict[run_id] = rna_adata
        prot_adata_dict[run_id] = prot_adata
        
    # Concatenate anndata objects

    # Check if features identical across anndata objects
    
    rna_var_order_ref = next(iter(rna_adata_dict.values())).var_names
    prot_var_order_ref = next(iter(prot_adata_dict.values())).var_names

    # Check that all anndata objects have the same features in same order
    for rna_adata in rna_adata_dict.values():
        if not rna_var_order_ref.equals(rna_adata.var_names):
            raise ValueError("RNA features differ between anndata objects.")
    for prot_adata in prot_adata_dict.values():
        if not prot_var_order_ref.equals(prot_adata.var_names):
            raise ValueError("Protein features differ between anndata objects.")
    
    rna_adata_merged = ad.concat(rna_adata_dict, join="outer")
    prot_adata_merged = ad.concat(prot_adata_dict, join="outer")

    # Filter features after concatenating so features not to remove features not detected at all in one sample but is present in others
     
    sc.pp.filter_genes(rna_adata_merged, min_cells=filter_genes_min_cells)
    warnings.warn("Only filtering rna features not adt/protein ones.", UserWarning)

    # Create a new MuData object with final anndata objects

    if rna_adata_merged.obs.index.equals(prot_adata_merged.obs.index):
            
            if output_type == "anndata":
                 output = rna_adata_merged.copy()
                 output.obsm["adt"] = pd.DataFrame(prot_adata_merged.X.copy().toarray(),
                                                   index=prot_adata_merged.obs.index,
                                                   columns=prot_adata_merged.var.index)
            
            elif output_type == "mudata":
                 output = mu.MuData({
                      "rna": rna_adata_merged,
                      "prot": prot_adata_merged
                      })
            
    else:
         raise ValueError("Modality anndata objects have different barcodes.")
    
    return output
        