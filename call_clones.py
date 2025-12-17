# %%
import numpy as np
import pandas as pd
import scirpy as ir
from typing import List, Dict, Tuple, Union, Optional
from collections import Counter
from sklearn.cluster import DBSCAN
import time  

def _group_sequences_by_columns(data: pd.DataFrame, group_by: List[str]) -> Dict[str, pd.DataFrame]:
    """
    Groups a DataFrame by a combination of specified metadata columns.
    """
    groups = {}
    for group_values, group_df in data.groupby(group_by, dropna=False):
        # Ensure group_values is a tuple for consistent key generation
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
            
        group_key = "_".join(
            str(val) if pd.notna(val) else "NA" 
            for val in group_values
        )
        groups[group_key] = group_df
    return groups

def _calculate_distance_matrix(
    sequences: List[str], 
    method: str, 
    max_distance: Optional[float] = 0, 
    n_jobs: int = -1
) -> np.ndarray:
    """
    Calculates the pairwise distance matrix (Hamming or Levenshtein).
    """
    if method == "hamming":
        if not all(len(seq) == len(sequences[0]) for seq in sequences):
            raise ValueError("Hamming distance requires all sequences in a group to be of identical length.")
        
        n_sequences = len(sequences)
        sequence_array = np.array([list(seq) for seq in sequences])
        distance_matrix = np.zeros((n_sequences, n_sequences), dtype=np.float64)
        
        for i in range(n_sequences - 1):
            distances = (sequence_array[i] != sequence_array[i+1:]).sum(axis=1)
            distance_matrix[i, i+1:] = distances
            distance_matrix[i+1:, i] = distances
        return distance_matrix

    elif method == "levenshtein":
    #elif method in ["levenshtein", "identity"]:
        #if method == "identity":
        #    assert max_distance == 0, "_calculate_distance_matrix(): For identity metric, max_distance must be 0"

        distance_sparse_matrix = ir.ir_dist.sequence_dist(
            seqs=sequences, 
            metric=method,
            n_jobs=n_jobs, 
            cutoff=max_distance
        )
        # In scirpy, all distances > cutoff will be replaced by 0 and eliminated from the sparse matrix
        distance_matrix = distance_sparse_matrix.toarray().copy() - 1
        
        # In scirpy, all distances > cutoff will be replaced by 0 and eliminated from the sparse matrix
        # So replace -1 (originally > cutoff) with max_distance + 1
        distance_matrix[distance_matrix == -1] = max_distance + 1
                
        return distance_matrix
        
    else:
        raise ValueError(f"Unknown distance method: {method}.")

def _cluster_sequences_dbscan(distance_matrix: np.ndarray, max_distance: float) -> np.ndarray:
    """
    Performs DBSCAN clustering on a precomputed distance matrix.
    """
    if max_distance == 0:
        eps = 0.1  # Small value to ensure only identical sequences cluster together
    else:
        eps = max_distance
    clustering = DBSCAN(eps=eps, min_samples=1, metric="precomputed")
    return clustering.fit_predict(distance_matrix)

def cluster_sequences(
    sequences: List[str],
    max_distance: float = 1,
    min_length: int = 3,
    method: str = "hamming",
    metadata: Optional[pd.DataFrame] = None,
    group_by: Optional[List[str]] = None,
    n_jobs: int = -1
) -> pd.DataFrame:
    """
    The main engine for sequence clustering. Filters sequences, groups them, 
    calculates distances, and performs DBSCAN clustering.
    
    Returns:
        pd.DataFrame: A DataFrame of clustered sequences, indexed by their 
                      original position ("original_index"), containing "clone_id".
    """
    # 1. Prepare Working DataFrame and Filter
    data = pd.DataFrame({"original_sequence": sequences, "original_index": range(len(sequences))})
    data["sequence"] = data["original_sequence"].str.upper()
    data["sequence_length"] = data["sequence"].str.len()
    data_filtered = data[data["sequence_length"] > min_length].copy()
    
    if data_filtered.empty:
        return pd.DataFrame(columns=["sequence", "group_key", "clone_id", "original_index"])

    if metadata is not None:
        if len(metadata) != len(sequences):
             raise ValueError("Metadata length must match sequence length.")
        metadata_df = metadata.copy(); metadata_df["original_index"] = range(len(sequences))
        data_filtered = data_filtered.merge(metadata_df, on="original_index", how="left")

    # 2. Determine Grouping Strategy and Groups
    
    # Normalize group_by: Treat None and [] the same
    group_cols = group_by if group_by is not None else []
    
    if method in ["hamming", "identity"]:
        # Hamming and identity require length grouping. If other columns were provided, we append length.
        if "sequence_length" not in group_cols:
            group_cols = group_cols + ["sequence_length"]
            
    # Execute Grouping based on the final list of columns
    if len(group_cols) > 0:
        sequence_groups_dfs = _group_sequences_by_columns(data_filtered, group_cols)
    else:
        # This covers Levenshtein when group_by is None or []
        sequence_groups_dfs = {"ALL": data_filtered}
    
    # 3. Cluster and Assign IDs
    results_list = []
    for group_key, group_df in sequence_groups_dfs.items():
        sequences_in_group = group_df["sequence"].tolist()
        n_sequences = len(sequences_in_group)
        
        if method == "identity" and max_distance == 0:
            # pd.factorize assigns the same label to identical sequences
            labels, _ = pd.factorize(group_df["sequence"], sort=False)
        else:
            if n_sequences == 1:
                labels = np.array([0])
            else:
                distance_matrix = _calculate_distance_matrix(sequences_in_group, method, max_distance, n_jobs)
                labels = _cluster_sequences_dbscan(distance_matrix, max_distance)
            
        # Assign unique clone IDs
        label_counts = Counter(labels)
        clone_ids = [f"{group_key}_{label + 1}_{label_counts[label]}" for label in labels]
        
        group_df["group_key"] = group_key
        group_df["clone_id"] = clone_ids
        results_list.append(group_df[["sequence", "group_key", "clone_id", "original_index"]])
    
    return pd.concat(results_list).set_index("original_index")

def get_seq_to_clone_mapping(
    cluster_results: pd.DataFrame, 
    original_sequences: List[str], 
    min_length: int = 3, 
    return_all: bool = False
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Gets the sequence-to-clone ID mapping.
    """
    if not return_all:
        if cluster_results.empty: return np.array([]).reshape(0, 2)
        unique_mapping = cluster_results[["sequence", "clone_id"]].drop_duplicates()
        return unique_mapping.sort_values("sequence")[["sequence", "clone_id"]].values

    # Full Length Output (return_all=True)
    full_map = pd.DataFrame({"sequence": original_sequences, "original_index": range(len(original_sequences))}).set_index("original_index")
    mapping_df = full_map.merge(cluster_results[["clone_id"]], left_index=True, right_index=True, how="left").reset_index(drop=True)
    
    # Label filtered sequences
    filtered_mask = mapping_df["clone_id"].isna() & (mapping_df["sequence"].str.len() <= min_length)
    mapping_df.loc[filtered_mask, "clone_id"] = "FILTERED"
    mapping_df["clone_id"] = mapping_df["clone_id"].fillna("UNKNOWN")
    
    return mapping_df[["sequence", "clone_id"]]

# %% ----- Example usage -----

if __name__ == "__main__":
    
    import pandas as pd
    import numpy as np
    import time
    
    # --- SIMPLIFIED DATA SETUP ---
    # Sequences: 10 total
    # Group A (Chain 'A', Sample 'S1', Length 6): TGCAAG(2x), TGCGAG(1x), AT(1x-Filtered)
    # Group A (Chain 'A', Sample 'S2', Length 6): CATCAT(3x) (assuming one was moved)
    # Group B (Chain 'B', Sample 'S1', Length 4/5): CAGG(1x), CAXGG(1x)
    # Group B (Chain 'B', Sample 'S2', Length 4): CAGG(1x)

    original_sequences = [
        "TGCAAG", "TGCAAG", "TGCGAG", 
        "CAAG", "CAGG", "CAXGG", 
        "CATCAT", "AT", "CATCAT", "CAAG"
    ]
    
    # Metadata for custom grouping test
    samples = ["S1", "S1", "S1",  # 3x (Group A, B)
               "S1", "S2", "S1",  # 3x (Group B, B, B)
               "S2", "S1", "S2", "S2" # 4x (Group A, A, A, B)
               ]
    chains  = ["A", "A", "A",
               "B", "B", "B",
               "A", "A", "A", "B"
               ]
    metadata = pd.DataFrame({
        "sequences":original_sequences,
        "sample": samples,
        "chain": chains
    })
    
    max_distance = 1
    min_length = 3 

    print("=" * 60)
    print(f"DEMO START: Input Sequences = {len(original_sequences)}")
    print("=" * 60)
    
    # --- 1. TEST: HAMMING DISTANCE WITH METADATA GROUPING (chain & sample) ---
    
    print("\n## 1. HAMMING CLUSTERING (Grouped by ['sample', 'chain', length])")
    
    cluster_results_h = cluster_sequences(
        original_sequences,
        max_distance=max_distance,
        min_length=min_length,
        method="hamming",
        metadata=metadata,
        group_by=["sample", "chain"] 
    )
    
    print("\n1a. Clustered Subset:")
    print(cluster_results_h[["sequence", "group_key", "clone_id"]].sort_values("group_key").head(6))
    
    full_mapping_h = get_seq_to_clone_mapping(
        cluster_results_h,
        original_sequences,
        min_length=min_length,
        return_all=True
    )
    print("\n1b. Full Mapping Output:")
    print(full_mapping_h.head(6))
    
    # --- 2. TEST: LEVENSHTEIN DISTANCE (No Grouping, using group_by=None) ---
    
    print("\n\n## 2. LEVENSHTEIN CLUSTERING (No Grouping, D=1)")
    
    cluster_results_l_none = cluster_sequences(
        original_sequences,
        max_distance=max_distance,
        min_length=min_length,
        method="levenshtein",
        group_by=None 
    )

    print("\n2a. Clustered Subset (All valid sequences compared in one group):")
    print(cluster_results_l_none[["sequence", "group_key", "clone_id"]].head(6))

    # --- 3. NEW TEST: LEVENSHTEIN DISTANCE WITH METADATA GROUPING ---

    print("\n\n## 3. LEVENSHTEIN CLUSTERING (Grouped by ['chain'])")
    
    # Grouping by chain ensures that sequences in group 'A' (TCRa) are not 
    # clustered with sequences in group 'B' (TCRb), even if they meet the D=1 cutoff.
    cluster_results_l_group = cluster_sequences(
        original_sequences,
        max_distance=max_distance,
        min_length=min_length,
        method="levenshtein",
        metadata=metadata,
        group_by=None#["chain"] 
    )

    print("\n3a. Clustered Subset (Groups: A and B):")
    # Show the two distinct groups formed by the 'chain' metadata
    print(cluster_results_l_group[["sequence", "group_key", "clone_id"]].sort_values("group_key"))

    full_mapping_h = get_seq_to_clone_mapping(
        cluster_results_l_group,
        original_sequences,
        min_length=min_length,
        return_all=True
    )
