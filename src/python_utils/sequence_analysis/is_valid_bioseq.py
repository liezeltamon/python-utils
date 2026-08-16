"""Validation helpers for DNA and protein sequences."""

# The optional scikit-bio imports remain commented as in the source utility.
# from skbio import DNA, Protein


def is_valid_bioseq(seq, seq_type="auto", canonical_only=False):
    """
    Check if a sequence is valid DNA or Protein.

    Parameters
    ----------
    seq : str
        Sequence to validate
    seq_type : str, optional
        Type of sequence to check: 'dna', 'protein', or 'auto' (default)
        'auto' will try DNA first, then protein
    canonical_only : bool, optional
        If True, only allow canonical characters:
        - DNA: A, C, G, T (plus gaps -, .)
        - Protein: 20 standard amino acids (plus gaps -, . and stop *)
        Default is False.

    Returns
    -------
    tuple or bool
        If seq_type is 'auto': returns (is_valid, seq_type) where is_valid is bool
        and seq_type is 'dna', 'protein', or None
        If seq_type is 'dna' or 'protein': returns bool only
    """
    seq_str = str(seq).upper()

    # Define canonical character sets
    # Removed period to be strict, but can be present in alignment outputs e.g. from IMGT?
    canonical_dna = set("ACGT-")
    canonical_protein = set("ACDEFGHIKLMNPQRSTVWY*-")  # 20 standard AA + stop + gaps

    if seq_type == "auto":
        # Try DNA first
        try:
            DNA(seq_str)
            if canonical_only:
                if set(seq_str).issubset(canonical_dna):
                    return True, "dna"
                # If not canonical DNA, continue to try protein
            else:
                return True, "dna"
        except Exception:
            pass

        # Try Protein
        try:
            Protein(seq_str)
            if canonical_only:
                if set(seq_str).issubset(canonical_protein):
                    return True, "protein"
            else:
                return True, "protein"
        except Exception:
            pass

        return False, None

    elif seq_type == "dna":
        try:
            DNA(seq_str)
            if canonical_only:
                return set(seq_str).issubset(canonical_dna)
            return True
        except Exception:
            return False

    elif seq_type == "protein":
        try:
            Protein(seq_str)
            if canonical_only:
                return set(seq_str).issubset(canonical_protein)
            return True
        except Exception:
            return False

    else:
        raise ValueError("seq_type must be 'auto', 'dna', or 'protein'")

# # Usage examples:
# # Auto mode - returns tuple
# is_valid, seq_type = is_valid_bioseq("ATCG")
# print(f"Auto mode: Valid={is_valid}, Type={seq_type}")  # Valid=True, Type=dna

# # Specific type - returns bool only
# is_valid = is_valid_bioseq("ATCG", seq_type="dna")
# print(f"DNA mode: {is_valid}")  # True

# # Canonical only
# is_valid = is_valid_bioseq("ATCGN", seq_type="dna", canonical_only=True)
# print(f"DNA canonical: {is_valid}")  # False (N is not canonical)

# is_valid = is_valid_bioseq("ATCG", seq_type="dna", canonical_only=True)
# print(f"DNA canonical: {is_valid}")  # True

# %% Dealing with ambiguous/unknown labels
