# %%

"""
CDR3 Clone Calling Module

Clusters CDR3 sequences into clones based on length and sequence similarity using Hamming distance.
Replicates R MRDARCY preprocessing with Python-optimised implementation.

Steps:
1. Preprocess CDR3s
   - Uppercase; drop sequences with length ≤ MIN_SEQUENCE_LENGTH (default = 3)

2. Group by exact length
   - Only sequences of the same length are compared/clustered

3. Compute Hamming distance matrices
   - Vectorised pairwise character comparisons within each length group

4. Cluster with DBSCAN (precomputed distances)
   - max_distance: Hamming distance cutoff for same clone
   - BCR: max_distance = 1 (eps = 1) → up to 1-nt mismatch
   - TCR: max_distance ≈ 0.5 (0 < max_distance < 1) → exact matches only
   - min_samples = 1 → no noise; singletons form valid clones

5. Assign clone IDs
   - "{length}_{cluster_number}" (cluster numbers are 1-based)

6. Build outputs
   - Clone × sample frequency table and optional CDR3→clone mapping

Filter CDR3s (uppercase, length > 3) and group sequences by exact length.

Within each length group, compute pairwise Hamming distances and cluster with DBSCAN on the distance matrix.

max_distance = 1 for BCR (allows 1-nt mismatch), max_distance = small positive value 0 < x < 1 for TCR (exact matches only), min_samples = 1 so singletons are valid clones.

Key principles:
- Identical results to R code (DBSCAN with eps=1, minPts=1)
- Optimised for Python: vectorised operations, efficient data structures
- Minimal dependencies: numpy, scikit-learn

Example usage:
    >>> sequences = ["TGTGCCAGC...", "TGTGCCAGC...", ...]
    >>> clone_map = call_clones_from_cdr3(sequences)
    >>> 
    >>> samples = ["Sample1", "Sample2", ...]
    >>> freq_matrix, clones, sample_names = get_clone_frequency_table(sequences, samples)
"""

import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict
from sklearn.cluster import DBSCAN

# Configuration constants
MIN_SEQUENCE_LENGTH = 3
DEFAULT_MAX_DISTANCE = 1

def _filter_and_normalise_sequences(sequences: List[str]) -> List[str]:
    """
    Filter sequences by length and normalise to uppercase.
    
    Parameters:
    -----------
    sequences : List[str]
        Raw CDR3 sequences
        
    Returns:
    --------
    List[str]
        Filtered and normalised sequences
    """
    return [seq.upper() for seq in sequences if len(seq) > MIN_SEQUENCE_LENGTH]


def _group_sequences_by_length(sequences: List[str]) -> Dict[int, List[str]]:
    """
    Group sequences by their length for separate clustering.
    
    Parameters:
    -----------
    sequences : List[str]
        Filtered CDR3 sequences
        
    Returns:
    --------
    Dict[int, List[str]]
        Dictionary mapping length → list of sequences
    """
    length_groups = defaultdict(list)
    for seq in sequences:
        length_groups[len(seq)].append(seq)
    return length_groups


def _calculate_hamming_distance_matrix(sequences: List[str]) -> np.ndarray:
    """
    Calculate pairwise Hamming distances efficiently using vectorisation.
    
    Parameters:
    -----------
    sequences : List[str]
        Sequences of identical length
        
    Returns:
    --------
    np.ndarray
        Symmetric distance matrix
    """
    n_sequences = len(sequences)
    
    # Convert sequences to numpy array for vectorised operations
    sequence_array = np.array([list(seq) for seq in sequences])
    
    # Initialise symmetric distance matrix
    distance_matrix = np.zeros((n_sequences, n_sequences), dtype=np.float64)
    
    # Calculate upper triangle only (matrix is symmetric)
    for i in range(n_sequences - 1):
        # Vectorised comparison: compare sequence i with all subsequent sequences
        distances = (sequence_array[i] != sequence_array[i+1:]).sum(axis=1)
        distance_matrix[i, i+1:] = distances
        distance_matrix[i+1:, i] = distances
    
    return distance_matrix


def _cluster_sequences_dbscan(distance_matrix: np.ndarray, max_distance: int) -> np.ndarray:
    """
    Cluster sequences using DBSCAN on precomputed distances.
    
    Parameters:
    -----------
    distance_matrix : np.ndarray
        Precomputed pairwise distances
    max_distance : int
        Maximum distance for clustering (eps parameter)
        
    Returns:
    --------
    np.ndarray
        Cluster labels for each sequence
    """
    clustering = DBSCAN(
        eps=max_distance,
        min_samples=1,  # Matches R code: minPts=1
        metric="precomputed"
    )
    labels = clustering.fit_predict(distance_matrix)
    return labels


def call_clones_from_cdr3(
    cdr3_sequences: List[str],
    max_distance: int = DEFAULT_MAX_DISTANCE
) -> Dict[str, str]:
    """
    Cluster CDR3 sequences into clones using Hamming distance and DBSCAN.
    
    This function replicates the R MRDARCY workflow:
    1. Filter sequences (length > 3 nucleotides)
    2. Group sequences by exact length
    3. Calculate Hamming distances within each group
    4. Cluster using DBSCAN (eps=1, minPts=1)
    5. Assign clone IDs as "{length}_{cluster_number}"
    
    Parameters:
    -----------
    cdr3_sequences : List[str]
        List of CDR3 nucleotide sequences
    max_distance : int
        Maximum Hamming distance for same clone (default=1)
        
    Returns:
    --------
    Dict[str, str]
        Mapping of CDR3 sequence → clone ID (format: "{length}_{cluster}")
        
    Example:
    --------
    >>> sequences = ["TGTGCCAGC...", "TGTGCCAGC...", "TGTGCCAGT..."]
    >>> clones = call_clones_from_cdr3(sequences)
    >>> clones["TGTGCCAGC..."]
    "78_1"
    """
    # Step 1: Filter and normalise
    filtered_sequences = _filter_and_normalise_sequences(cdr3_sequences)
    
    if not filtered_sequences:
        return {}
    
    # Step 2: Group by length
    length_groups = _group_sequences_by_length(filtered_sequences)
    
    # Step 3-5: Cluster each length group and assign IDs
    clone_assignments = {}
    
    for length in sorted(length_groups.keys()):
        sequences_in_group = length_groups[length]
        
        # Calculate pairwise distances
        distance_matrix = _calculate_hamming_distance_matrix(sequences_in_group)
        
        # Cluster sequences
        cluster_labels = _cluster_sequences_dbscan(distance_matrix, max_distance)
        
        # Assign clone IDs (add 1 to match R's 1-based indexing)
        for sequence, label in zip(sequences_in_group, cluster_labels):
            clone_id = f"{length}_{label + 1}"
            clone_assignments[sequence] = clone_id
    
    return clone_assignments


def get_clone_frequency_table(
    cdr3_sequences: List[str],
    sample_ids: List[str],
    max_distance: int = DEFAULT_MAX_DISTANCE
) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Create frequency table of clones across samples.
    
    This replicates the R code: mat_CDR3s = table(cluster[all_CDR3s], orig_sample)
    
    The returned matrix shows how many times each clone appears in each sample,
    which is essential for tracking clonal expansion across samples.
    
    Parameters:
    -----------
    cdr3_sequences : List[str]
        CDR3 nucleotide sequences
    sample_ids : List[str]
        Sample identifiers (must be same length as cdr3_sequences)
    max_distance : int
        Maximum Hamming distance for clustering (default=1)
        
    Returns:
    --------
    Tuple containing:
        - freq_matrix (np.ndarray): Frequency matrix (clones × samples)
        - clone_ids (List[str]): Clone IDs (row names)
        - sample_ids (List[str]): Sample IDs (column names)
        
    Example:
    --------
    >>> sequences = ["TGTGCCAGC...", "TGTGCCAGC...", "TGTGCCAGT..."]
    >>> samples = ["S1", "S1", "S2"]
    >>> matrix, clones, sample_names = get_clone_frequency_table(sequences, samples)
    >>> matrix
    array([[2, 0],
           [0, 1]])
    >>> clones
    ['78_1', '78_2']
    >>> sample_names
    ['S1', 'S2']
    """
    # Validate inputs
    if len(cdr3_sequences) != len(sample_ids):
        raise ValueError(
            f"Length mismatch: {len(cdr3_sequences)} sequences "
            f"but {len(sample_ids)} sample IDs"
        )
    
    # Get clone assignments for all sequences
    clone_assignments = call_clones_from_cdr3(cdr3_sequences, max_distance)
    
    # Build list of (clone, sample) pairs for valid sequences only
    clone_sample_pairs = [
        (clone_assignments[seq.upper()], sample)
        for seq, sample in zip(cdr3_sequences, sample_ids)
        if len(seq) > MIN_SEQUENCE_LENGTH
    ]
    
    # Handle empty results
    if not clone_sample_pairs:
        return np.array([]), [], []
    
    # Extract unique clones and samples (sorted for reproducibility)
    unique_clones = sorted(set(clone for clone, _ in clone_sample_pairs))
    unique_samples = sorted(set(sample for _, sample in clone_sample_pairs))
    
    # Build frequency matrix
    n_clones = len(unique_clones)
    n_samples = len(unique_samples)
    frequency_matrix = np.zeros((n_clones, n_samples), dtype=np.int32)
    
    # Create index mappings for O(1) lookup
    clone_to_index = {clone: i for i, clone in enumerate(unique_clones)}
    sample_to_index = {sample: i for i, sample in enumerate(unique_samples)}
    
    # Fill matrix by counting occurrences
    for clone, sample in clone_sample_pairs:
        row_idx = clone_to_index[clone]
        col_idx = sample_to_index[sample]
        frequency_matrix[row_idx, col_idx] += 1
    
    return frequency_matrix, unique_clones, unique_samples

def get_cdr3_to_clone_mapping(
    cdr3_sequences: List[str],
    max_distance: int = DEFAULT_MAX_DISTANCE,
    return_all: bool = False
) -> np.ndarray:
    """
    Get mapping of CDR3 sequences to clone IDs.
    
    Parameters:
    -----------
    cdr3_sequences : List[str]
        CDR3 nucleotide sequences
    max_distance : int
        Maximum Hamming distance for clustering (default=1)
    return_all : bool
        If True, return mapping for ALL input sequences in INPUT ORDER
        If False (default), return mapping for UNIQUE sequences only (sorted, matches R)
        
    Returns:
    --------
    np.ndarray
        2D array: [[cdr3_sequence, clone_id], ...]
        - If return_all=False: Shape (n_unique_sequences, 2)
        - If return_all=True: Shape (n_input_sequences, 2)
    """
    # Get clone assignments for all unique sequences
    clone_assignments = call_clones_from_cdr3(cdr3_sequences, max_distance)
    
    if not clone_assignments:
        return np.array([]).reshape(0, 2)
    
    if return_all:
        # Return ALL input sequences in INPUT ORDER
        mapping = []
        for seq in cdr3_sequences:
            seq_upper = seq.upper()
            if len(seq) <= MIN_SEQUENCE_LENGTH:
                clone_id = "FILTERED"
            else:
                clone_id = clone_assignments.get(seq_upper, "UNKNOWN")
            mapping.append([seq, clone_id])
        return np.array(mapping)
    
    else:
        # Return UNIQUE sequences only, SORTED (matches R code)
        unique_cdr3_sequences = sorted(clone_assignments.keys())
        mapping = np.array([
            [cdr3, clone_assignments[cdr3]]
            for cdr3 in unique_cdr3_sequences
        ])
        return mapping

def save_frequency_table(
    freq_matrix: np.ndarray,
    clone_ids: List[str],
    sample_ids: List[str],
    output_file: str
) -> None:
    """
    Save frequency table to file in tab-separated format.
    
    Replicates R's write.table() output format for compatibility with
    downstream MRDARCY analysis workflows.
    
    Parameters:
    -----------
    freq_matrix : np.ndarray
        Frequency matrix (clones × samples)
    clone_ids : List[str]
        Clone IDs (row names)
    sample_ids : List[str]
        Sample IDs (column names)
    output_file : str
        Output file path (e.g., "clone_frequencies.txt")
        
    Example:
    --------
    >>> matrix, clones, samples = get_clone_frequency_table(seqs, sample_ids)
    >>> save_frequency_table(matrix, clones, samples, "output.txt")
    Frequency table saved to: output.txt
    """
    import pandas as pd
    
    # Create DataFrame with proper row and column names
    dataframe = pd.DataFrame(
        freq_matrix,
        index=clone_ids,
        columns=sample_ids
    )
    
    # Save in tab-separated format
    dataframe.to_csv(output_file, sep="\t", index=True, header=True)
    
    print(f"Frequency table saved to: {output_file}")


def save_mapping(
    mapping: np.ndarray,
    output_file: str
) -> None:
    """
    Save CDR3 to clone mapping to file in tab-separated format.
    
    Replicates R's write.table() output format for the mapping file
    created in the original MRDARCY workflow.
    
    Parameters:
    -----------
    mapping : np.ndarray
        2D array: [[cdr3_sequence, clone_id], ...]
    output_file : str
        Output file path (e.g., "cdr3_clone_mapping.txt")
        
    Example:
    --------
    >>> mapping = get_cdr3_to_clone_mapping(sequences)
    >>> save_mapping(mapping, "mapping.txt")
    Mapping saved to: mapping.txt
    """
    import pandas as pd
    
    # Create DataFrame with descriptive column names
    dataframe = pd.DataFrame(mapping, columns=["CDR3_Sequence", "Clone_ID"])
    
    # Save in tab-separated format
    dataframe.to_csv(output_file, sep="\t", index=True, header=True)
    
    print(f"Mapping saved to: {output_file}")


if __name__ == "__main__":
    import time
    
    # Example sequences for demonstration
    example_sequences = [
        "TGTGCCAGCAGCTTGGACAGGGGTGATTCGACAGCACTGAAGCTTTCTTTGGACAAGGCACCAGACTCACAGTTGTAG",
        "TGTGCCAGCAGCTTGGACAGGGGTGATTCGACAGCACTGAAGCTTTCTTTGGACAAGGCACCAGACTCACAGTTGTAG",  # Duplicate
        "TGTGCCAGCAGCTTGGACAGGGGTGATTCGACAGCACTGAAGCTTTCCTTGGACAAGGCACCAGACTCACAGTTGTAG",  # 1 nt different
        "TGTGCCAGCAGTAACAACAGCCCCAACTATGCCCCCATCACCTTT",  # Different length
        "TGTGCCAGCAGTAACAACAGCCCCAACTATGCCCCCATCACCTTT",  # Duplicate
        "TGTGCCAGCAGTAACAACAGCCCCAACTATGCCCCCATCACCTTC",  # 1 nt different
    ]
    
    # Simulate larger dataset for benchmarking
    cdr3_seqs = example_sequences * 100
    samples = ["Sample1", "Sample1", "Sample2", "Sample3", "Sample3", "Sample3"] * 100
    
    print("=" * 70)
    print("CDR3 Clone Calling - Python Optimised Implementation")
    print("Replicates R MRDARCY preprocessing workflow")
    print("=" * 70)
    
    # Benchmark: Clone calling
    print(f"\n{'Step 1: Clone Calling':-<70}")
    start_time = time.time()
    clone_map = call_clones_from_cdr3(cdr3_seqs)
    elapsed_time = time.time() - start_time
    
    n_unique_clones = len(set(clone_map.values()))
    print(f"Processed {len(cdr3_seqs)} sequences in {elapsed_time:.3f}s")
    print(f"Identified {n_unique_clones} unique clones")
    
    print("\nExample clone assignments:")
    for i, (seq, clone) in enumerate(sorted(clone_map.items())):
        if i < 3:
            print(f"  {seq[:50]}... → Clone {clone}")
    
    # Benchmark: Frequency table
    print(f"\n{'Step 2: Frequency Table':-<70}")
    start_time = time.time()
    freq_matrix, clones, sample_names = get_clone_frequency_table(cdr3_seqs, samples)
    elapsed_time = time.time() - start_time
    
    print(f"Built frequency table in {elapsed_time:.3f}s")
    print(f"Matrix dimensions: {freq_matrix.shape[0]} clones × {freq_matrix.shape[1]} samples")
    print(f"Total sequence counts: {freq_matrix.sum()}")
    
    # Benchmark: Mapping
    print(f"\n{'Step 3: CDR3 → Clone Mapping':-<70}")
    start_time = time.time()
    mapping = get_cdr3_to_clone_mapping(cdr3_seqs)
    elapsed_time = time.time() - start_time
    
    print(f"Created mapping in {elapsed_time:.3f}s")
    print(f"Unique CDR3 sequences: {len(mapping)}")
    
    # Clone size statistics
    print(f"\n{'Clone Size Distribution':-<70}")
    clone_sizes = freq_matrix.sum(axis=1)
    unique_sizes, counts = np.unique(clone_sizes, return_counts=True)
    
    for size, count in zip(unique_sizes, counts):
        percentage = (count / len(unique_sizes)) * 100
        print(f"  {count:3d} clone(s) with {int(size):3d} sequence(s) ({percentage:5.1f}%)")
    