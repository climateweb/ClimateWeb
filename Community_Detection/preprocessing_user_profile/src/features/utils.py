"""
Shared utility functions for feature aggregation

ENHANCED: Added robust handling for Neo4j data types, edge cases, and link_type filtering for distinguishing tweet contexts

"""

import numpy as np
from typing import List, Union


def calculate_entropy(probabilities: List[float], base: float = 2.0) -> float:
    """
    Calculate NORMALIZED Shannon entropy of a probability distribution.
    
    Entropy measures diversity/uncertainty in a distribution, normalized to [0,1]:
    - Low entropy (0.0): All probability mass on one category (specialist)
    - High entropy (1.0): Uniform distribution across all categories (generalist)
    
    Args:
        probabilities: List of probabilities (should sum to ~1.0)
        base: Logarithm base (2 for bits, e for nats)
    
    Returns:
        Normalized Shannon entropy value in [0, 1]
    
    Example:
        >>> calculate_entropy([1.0, 0.0, 0.0])  # All in one category
        0.0
        >>> calculate_entropy([0.33, 0.33, 0.34])  # Uniform across 3 categories
        1.0  # (normalized from log2(3) ≈ 1.58)

    Edge Cases:
        - If all probabilities are 0 → returns 0.0 (no information), but for our datasets this shouldn't happen
        - If only 1 non-zero probability → returns 0.0 (no uncertainty)
        - Uses abs() to avoid -0.0 floating point artifacts
    """
    # Filter out zero probabilities (log(0) is undefined)
    probs = np.array([p for p in probabilities if p > 0])
    
    # Edge case: No non-zero probabilities or only one category
    if len(probs) <= 1:
        return 0.0
    
    # Calculate raw Shannon entropy: H = -Σ p(i) * log(p(i))
    raw_entropy = -np.sum(probs * np.log(probs) / np.log(base))
    
    # Normalize by maximum possible entropy: H_max = log(n)
    # where n is the number of categories with non-zero probability
    max_entropy = np.log(len(probs)) / np.log(base)
    
    # Normalized entropy: H_norm = H / H_max ∈ [0, 1]
    normalized_entropy = raw_entropy / max_entropy
    
    # Use abs() to avoid -0.0 (though should not happen mathematically)
    return abs(float(normalized_entropy))


def safe_divide(numerator: Union[int, float], denominator: Union[int, float], 
                default: float = 0.0) -> float:
    """
    Safely divide two numbers, returning default if denominator is zero.
    
    Args:
        numerator: Value to divide
        denominator: Value to divide by
        default: Value to return if denominator is 0
    
    Returns:
        numerator / denominator, or default if denominator is 0
    
    Example:
        >>> safe_divide(10, 2)
        5.0
        >>> safe_divide(10, 0)
        0.0
        >>> safe_divide(10, 0, default=np.nan)
        nan
    """
    if denominator == 0 or np.isnan(denominator):
        return default
    
    return float(numerator / denominator)


def normalize_probabilities(counts: List[Union[int, float]]) -> List[float]:
    """
    Normalize counts to probabilities that sum to 1.0.
    
    Args:
        counts: List of counts or frequencies
    
    Returns:
        List of probabilities (same length as counts)
    
    Example:
        >>> normalize_probabilities([10, 20, 30])
        [0.167, 0.333, 0.500]
    """
    total = sum(counts)
    if total == 0:
        return [0.0] * len(counts)
    
    return [safe_divide(c, total) for c in counts]


def calculate_profile_completeness(profile: dict, required_fields: List[str]) -> float:
    """
    Calculate what percentage of required fields are non-null in a profile.
    
    Args:
        profile: Dictionary of profile features
        required_fields: List of field names that should be present
    
    Returns:
        Completeness ratio (0.0 to 1.0)
    
    Example:
        >>> profile = {'a': 1, 'b': None, 'c': 0, 'd': ''}
        >>> calculate_profile_completeness(profile, ['a', 'b', 'c', 'd'])
        0.5  # Only 'a' and 'c' are non-null/non-empty
    """
    if len(required_fields) == 0:
        return 1.0
    
    non_null_count = 0
    for field in required_fields:
        value = profile.get(field)
        # Consider non-null if:
        # - Not None
        # - Not NaN
        # - Not empty string
        if value is not None and value != '' and not (isinstance(value, float) and np.isnan(value)):
            non_null_count += 1
    
    return safe_divide(non_null_count, len(required_fields))