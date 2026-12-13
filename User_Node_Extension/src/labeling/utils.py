"""
LLM Labeling Utilities Module
==============================

Helper functions for data preparation and I/O operations.

Functions:
- extract_user_list: Extract usernames from labeled results
- merge_llm_chunks: Merge chunk CSV files into final dataset
- validate_merged_data: Validation checks

"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import pandas as pd

logger = logging.getLogger(__name__)


# ============================================================================
# User List Extraction
# ============================================================================

def extract_user_list(
    labeled_results_path: Path,
    output_path: Path
) -> int:
    """
    Extract usernames from labeled results for consistent sampling.
    
    This ensures all LLMs label the exact same set of users
    for apple-to-apple comparison.
    
    Args:
        labeled_results_path: Path to first LLM's results (e.g., Qwen)
        output_path: Path to save username list
        
    Returns:
        Number of usernames extracted
    """
    logger.info("="*60)
    logger.info("EXTRACTING USER LIST")
    logger.info("="*60)
    
    if not labeled_results_path.exists():
        raise FileNotFoundError(f"Labeled results not found: {labeled_results_path}")
    
    logger.info(f"Loading results from: {labeled_results_path}")
    df = pd.read_csv(labeled_results_path)
    logger.info(f"  Found {len(df)} users")
    
    # Extract usernames
    usernames = df['username'].tolist()
    
    # Save to text file (one username per line)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        for username in usernames:
            f.write(f"{username}\n")
    
    logger.info(f"✓ Saved {len(usernames)} usernames to: {output_path}")
    
    return len(usernames)


# ============================================================================
# Chunk Merging
# ============================================================================

def find_chunk_files(
    results_dir: Path, 
    model: str
) -> List[Path]:
    """
    Find all chunk files for a given model.
    
    Args:
        results_dir: Directory containing chunk files
        model: Model name (qwen, llama, mixtral)
        
    Returns:
        Sorted list of chunk file paths
    """
    pattern = f"labeled_users_{model}_chunk*.csv"
    files = sorted(results_dir.glob(pattern))
    return files


def merge_llm_chunks(
    model: str,
    results_dir: Path,
    output_path: Path
) -> pd.DataFrame:
    """
    Merge multiple chunk CSV files into a single final dataset.
    
    Args:
        model: Model name (qwen, llama, mixtral)
        results_dir: Directory containing chunk files
        output_path: Path to save merged file
        
    Returns:
        Merged DataFrame
    """
    logger.info("="*60)
    logger.info(f"MERGING {model.upper()} CHUNKS")
    logger.info("="*60)
    
    # Find chunk files
    chunk_files = find_chunk_files(results_dir, model)
    
    if len(chunk_files) == 0:
        raise FileNotFoundError(
            f"No chunk files found in {results_dir}\n"
            f"Expected pattern: labeled_users_{model}_chunk*.csv"
        )
    
    logger.info(f"\nFound {len(chunk_files)} chunk files:")
    for f in chunk_files:
        logger.info(f"  - {f.name}")
    
    # Load and concatenate chunks
    logger.info(f"\nMerging chunks...")
    dfs = []
    total_rows = 0
    
    for chunk_file in chunk_files:
        df = pd.read_csv(chunk_file)
        dfs.append(df)
        total_rows += len(df)
        logger.info(f"  {chunk_file.name}: {len(df)} users")
    
    merged_df = pd.concat(dfs, ignore_index=True)
    
    logger.info(f"\nTotal rows before deduplication: {len(merged_df)}")
    
    # Check for duplicates
    duplicates = merged_df.duplicated(subset=['username']).sum()
    if duplicates > 0:
        logger.warning(f"Found {duplicates} duplicate usernames! Removing...")
        merged_df = merged_df.drop_duplicates(subset=['username'], keep='first')
        logger.info(f"After deduplication: {len(merged_df)} users")
    else:
        logger.info("✓ No duplicates found")
    
    # Save merged file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(output_path, index=False)
    logger.info(f"\n✓ Merged file saved to: {output_path}")
    
    # Show label distribution
    logger.info(f"\n{'='*60}")
    logger.info("LABEL DISTRIBUTION")
    logger.info(f"{'='*60}")
    label_counts = merged_df['label'].value_counts()
    for label, count in label_counts.items():
        pct = count / len(merged_df) * 100
        logger.info(f"  {label:20s}: {count:6d} ({pct:5.1f}%)")
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Total users: {len(merged_df)}")
    logger.info(f"{'='*60}")
    
    return merged_df


# ============================================================================
# Validation
# ============================================================================

def validate_merged_data(df: pd.DataFrame, model: str) -> bool:
    """
    Validate merged dataset for completeness and correctness.
    
    Args:
        df: Merged DataFrame
        model: Model name for logging
        
    Returns:
        True if validation passes
    """
    logger.info(f"\nValidating {model} data...")
    
    # Check required columns
    required_cols = ['username', 'label']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        logger.error(f"Missing required columns: {missing_cols}")
        return False
    
    # Check for nulls
    null_usernames = df['username'].isna().sum()
    null_labels = df['label'].isna().sum()
    
    if null_usernames > 0:
        logger.error(f"Found {null_usernames} null usernames!")
        return False
    
    if null_labels > 0:
        logger.error(f"Found {null_labels} null labels!")
        return False
    
    # Check label validity
    valid_labels = [
        "journalist", "politician", "activist", "ngo",
        "scientist/academic", "citizen", "organization", "other"
    ]
    invalid_labels = df[~df['label'].isin(valid_labels)]
    if len(invalid_labels) > 0:
        logger.warning(f"Found {len(invalid_labels)} invalid labels:")
        logger.warning(invalid_labels['label'].value_counts())
    
    logger.info("✓ Validation passed!")
    return True


# ============================================================================
# Consistency Checking
# ============================================================================

def check_user_consistency(
    qwen_path: Path,
    llama_path: Path,
    mixtral_path: Path
) -> bool:
    """
    Verify that all three LLMs labeled the same set of users.
    
    Args:
        qwen_path: Path to Qwen results
        llama_path: Path to Llama results
        mixtral_path: Path to Mixtral results
        
    Returns:
        True if all three have the same usernames
    """
    logger.info("Checking user consistency across LLMs...")
    
    qwen_df = pd.read_csv(qwen_path)
    llama_df = pd.read_csv(llama_path)
    mixtral_df = pd.read_csv(mixtral_path)
    
    qwen_users = set(qwen_df['username'])
    llama_users = set(llama_df['username'])
    mixtral_users = set(mixtral_df['username'])
    
    logger.info(f"  Qwen: {len(qwen_users)} users")
    logger.info(f"  Llama: {len(llama_users)} users")
    logger.info(f"  Mixtral: {len(mixtral_users)} users")
    
    # Find discrepancies
    all_users = qwen_users | llama_users | mixtral_users
    intersection = qwen_users & llama_users & mixtral_users
    
    if len(intersection) == len(all_users):
        logger.info("✓ All three LLMs labeled the same users!")
        return True
    else:
        logger.warning(f"⚠ Discrepancy detected!")
        logger.warning(f"  Common users: {len(intersection)}")
        logger.warning(f"  Total unique users: {len(all_users)}")
        
        only_qwen = qwen_users - llama_users - mixtral_users
        only_llama = llama_users - qwen_users - mixtral_users
        only_mixtral = mixtral_users - qwen_users - llama_users
        
        if only_qwen:
            logger.warning(f"  Only in Qwen: {len(only_qwen)}")
        if only_llama:
            logger.warning(f"  Only in Llama: {len(only_llama)}")
        if only_mixtral:
            logger.warning(f"  Only in Mixtral: {len(only_mixtral)}")
        
        return False