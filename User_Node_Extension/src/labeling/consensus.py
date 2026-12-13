"""
LLM Consensus Labeling Module
==============================

This module implements majority voting across multiple LLMs and computes
inter-rater agreement metrics.

Core functions:
- majority_vote: 3-way voting logic
- compute_consensus: Full consensus pipeline
- compute_krippendorff_alpha: Multi-rater agreement
- compute_pairwise_agreement: Pairwise Cohen's Kappa

"""

from __future__ import annotations

import logging
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple, Optional

import pandas as pd
import numpy as np
import krippendorff
from sklearn.metrics import cohen_kappa_score

logger = logging.getLogger(__name__)


# ============================================================================
# Constants
# ============================================================================

VALID_LABELS = [
    "journalist",
    "politician",
    "activist",
    "ngo",
    "scientist/academic",
    "citizen",
    "organization",
    "other"
]


# ============================================================================
# Core Voting Functions
# ============================================================================

def majority_vote(
    qwen_label: str, 
    llama_label: str, 
    mixtral_label: str
) -> Tuple[str, int]:
    """
    Simple majority voting across 3 LLMs.
    
    Args:
        qwen_label: Label from Qwen
        llama_label: Label from Llama
        mixtral_label: Label from Mixtral
        
    Returns:
        Tuple of (consensus_label, agreement_count)
        - agreement_count: 3 (unanimous), 2 (majority), 0 (no consensus)
    """
    votes = [qwen_label, llama_label, mixtral_label]
    vote_counts = Counter(votes)
    
    most_common_label, count = vote_counts.most_common(1)[0]
    
    if count == 3:
        return most_common_label, 3  # Unanimous
    elif count == 2:
        return most_common_label, 2  # Majority
    else:
        return mixtral_label, 0  # All disagree, trust Mixtral


def compute_pairwise_agreement(
    labels1: pd.Series, 
    labels2: pd.Series, 
    name1: str, 
    name2: str
) -> Dict:
    """
    Compute agreement metrics between two LLMs.
    
    Args:
        labels1: First LLM's labels
        labels2: Second LLM's labels
        name1: First LLM name
        name2: Second LLM name
        
    Returns:
        Dict with accuracy and Cohen's Kappa
    """
    # Filter out no_consensus labels
    valid_mask = (labels1 != "no_consensus") & (labels2 != "no_consensus")
    labels1_clean = labels1[valid_mask]
    labels2_clean = labels2[valid_mask]
    
    if len(labels1_clean) == 0:
        return {
            "comparison": f"{name1}_vs_{name2}",
            "accuracy": 0.0,
            "kappa": 0.0,
            "n_samples": 0
        }
    
    accuracy = (labels1_clean == labels2_clean).mean()
    kappa = cohen_kappa_score(labels1_clean, labels2_clean)
    
    logger.info(f"{name1} vs {name2}: Accuracy = {accuracy:.3f}, Kappa = {kappa:.3f}")
    
    return {
        "comparison": f"{name1}_vs_{name2}",
        "accuracy": float(accuracy),
        "kappa": float(kappa),
        "n_samples": int(len(labels1_clean))
    }


def compute_krippendorff_alpha(df: pd.DataFrame) -> float:
    """
    Compute Krippendorff's Alpha for 3 raters.
    
    Args:
        df: DataFrame with qwen_label, llama_label, mixtral_label columns
        
    Returns:
        Krippendorff's Alpha value
    """
    # Create label to numeric mapping
    label_to_code = {label: i for i, label in enumerate(VALID_LABELS)}
    label_to_code['no_consensus'] = -1
    
    # Create reliability matrix (raters × subjects)
    reliability_matrix = []
    for llm_col in ['qwen_label', 'llama_label', 'mixtral_label']:
        reliability_matrix.append(
            df[llm_col].map(label_to_code).fillna(-1).values
        )
    
    reliability_matrix = np.array(reliability_matrix)
    
    # Compute Krippendorff's Alpha
    alpha = krippendorff.alpha(
        reliability_data=reliability_matrix, 
        level_of_measurement='nominal'
    )
    
    return float(alpha)


# ============================================================================
# Data Loading Functions
# ============================================================================

def load_llm_results(
    qwen_path: Path,
    llama_path: Path,
    mixtral_path: Path
) -> pd.DataFrame:
    """
    Load and merge LLM labeling results.
    
    Args:
        qwen_path: Path to Qwen results CSV
        llama_path: Path to Llama results CSV
        mixtral_path: Path to Mixtral results CSV
        
    Returns:
        Merged DataFrame with all three LLM labels
    """
    logger.info("Loading LLM labeling results...")
    
    # Load results
    qwen_df = pd.read_csv(qwen_path)
    llama_df = pd.read_csv(llama_path)
    mixtral_df = pd.read_csv(mixtral_path)
    
    logger.info(f"  Qwen: {len(qwen_df)} labels")
    logger.info(f"  Llama: {len(llama_df)} labels")
    logger.info(f"  Mixtral: {len(mixtral_df)} labels")
    
    # Standardize column names (handle both 'label' and 'label_*' formats)
    def standardize_columns(df, llm_name):
        if 'label' in df.columns:
            df = df.rename(columns={'label': f'{llm_name}_label'})
        elif f'label_{llm_name}' in df.columns:
            df = df.rename(columns={f'label_{llm_name}': f'{llm_name}_label'})
        return df
    
    qwen_df = standardize_columns(qwen_df, 'qwen')
    llama_df = standardize_columns(llama_df, 'llama')
    mixtral_df = standardize_columns(mixtral_df, 'mixtral')
    
    # Merge on username
    merged_df = qwen_df[['username', 'qwen_label']].merge(
        llama_df[['username', 'llama_label']], 
        on='username', 
        how='inner'
    ).merge(
        mixtral_df[['username', 'mixtral_label']], 
        on='username', 
        how='inner'
    )
    
    logger.info(f"✓ Merged dataset: {len(merged_df)} users")
    
    return merged_df


def load_and_merge_user_data(
    consensus_df: pd.DataFrame,
    user_data_path: Path
) -> pd.DataFrame:
    """
    Merge consensus labels with user profile data.
    
    CRITICAL: Uses the EXACT same grouping logic as llm_labeler.py to ensure
    column names match what analysis.py expects:
    - description (from description)
    - tweet_t_texts (from type='tweet')
    - reply_texts (from type='reply_mention')  
    - tweet_m_texts (from type='tweet_mention')
    
    Args:
        consensus_df: DataFrame with consensus labels
        user_data_path: Path to user documents parquet file
        
    Returns:
        DataFrame with consensus labels and user data (deduplicated)
    """
    import pandas as pd
    
    logger.info("Loading user profile data...")
    
    df = pd.read_parquet(user_data_path)
    logger.info(f"  Loaded {len(df)} rows from parquet")
    
    logger.info("  Grouping by username_lower and aggregating...")
    
    users = []
    for username_lower, group in df.groupby('username_lower'):
        # Get metadata (same for all rows)
        description = group['description'].iloc[0]
        verified = group.get('verified', pd.Series([False])).iloc[0]
        
        # Aggregate texts by type (top 5 by score for each type)
        tweet_texts = (
            group[group['type'] == 'tweet']
            .sort_values('score', ascending=False)['text']
            .head(5)
            .tolist()
        )
        
        tweet_mention_texts = (
            group[group['type'] == 'tweet_mention']
            .sort_values('score', ascending=False)['text']
            .head(5)
            .tolist()
        )
        
        reply_mention_texts = (
            group[group['type'] == 'reply_mention']
            .sort_values('score', ascending=False)['text']
            .head(5)
            .tolist()
        )
        
        interaction_count = len(group)
        
        user_data = {
            "username": username_lower,  # Store username_lower as username
            "description": description if pd.notna(description) else "",
            "verified": verified if pd.notna(verified) else False,
            "tweet_t_texts": tweet_texts,
            "reply_texts": reply_mention_texts,
            "tweet_m_texts": tweet_mention_texts,
            "interaction": interaction_count,
        }
        users.append(user_data)
    
    user_data_grouped = pd.DataFrame(users)
    logger.info(f"  ✓ Grouped to {len(user_data_grouped)} unique users")
    
    # ========================================================================
    # Convert list columns to strings (for CSV compatibility)
    # ========================================================================
    logger.info("  Converting text lists to strings...")
    for col in ['tweet_t_texts', 'reply_texts', 'tweet_m_texts']:
        user_data_grouped[col] = user_data_grouped[col].apply(
            lambda x: '\n'.join(x) if isinstance(x, list) else ''
        )
    
    # ========================================================================
    # Merge with consensus
    # ========================================================================
    logger.info("  Merging with consensus data...")
    merged_df = consensus_df.merge(
        user_data_grouped,
        on='username',
        how='left'
    )
    
    logger.info(f"✓ Merged with user data: {len(merged_df)} users")
    
    # Verify no duplicates in output
    if len(merged_df) != len(consensus_df):
        logger.warning(f"WARNING: Merge created duplicates! Expected {len(consensus_df)}, got {len(merged_df)}")
        logger.warning("  Deduplicating by username...")
        merged_df = merged_df.drop_duplicates(subset=['username'], keep='first')
        logger.info(f"  ✓ After dedup: {len(merged_df)} users")
    
    return merged_df


# ============================================================================
# Main Consensus Pipeline
# ============================================================================

def compute_consensus(
    qwen_path: Path,
    llama_path: Path,
    mixtral_path: Path,
    user_data_path: Optional[Path] = None
) -> Tuple[pd.DataFrame, Dict]:
    """
    Full consensus computation pipeline.
    
    Steps:
    1. Load LLM results
    2. Apply majority voting
    3. Compute agreement metrics
    4. Optionally merge with user data
    
    Args:
        qwen_path: Path to Qwen results
        llama_path: Path to Llama results
        mixtral_path: Path to Mixtral results
        user_data_path: Optional path to user documents
        
    Returns:
        Tuple of (consensus_df, statistics_dict)
    """
    logger.info("="*60)
    logger.info("CONSENSUS COMPUTATION PIPELINE")
    logger.info("="*60)
    
    # Step 1: Load LLM results
    merged_df = load_llm_results(qwen_path, llama_path, mixtral_path)
    
    # Step 2: Apply majority voting
    logger.info("\nApplying majority voting...")
    voting_results = merged_df.apply(
        lambda row: majority_vote(
            row['qwen_label'], 
            row['llama_label'], 
            row['mixtral_label']
        ),
        axis=1
    )
    
    merged_df['consensus_label'] = voting_results.apply(lambda x: x[0])
    merged_df['agreement_count'] = voting_results.apply(lambda x: x[1])
    
    # Voting statistics
    unanimous = (merged_df['agreement_count'] == 3).sum()
    majority = (merged_df['agreement_count'] == 2).sum()
    no_consensus = (merged_df['agreement_count'] == 0).sum()
    
    logger.info(f"  Unanimous (3/3): {unanimous} ({unanimous/len(merged_df)*100:.1f}%)")
    logger.info(f"  Majority (2/3): {majority} ({majority/len(merged_df)*100:.1f}%)")
    logger.info(f"  No consensus: {no_consensus} ({no_consensus/len(merged_df)*100:.1f}%)")
    
    # Step 3: Compute agreement metrics
    logger.info("\nComputing agreement metrics...")
    
    # Pairwise agreement
    pairwise_metrics = [
        compute_pairwise_agreement(
            merged_df['qwen_label'], merged_df['llama_label'], 
            "Qwen", "Llama"
        ),
        compute_pairwise_agreement(
            merged_df['qwen_label'], merged_df['mixtral_label'], 
            "Qwen", "Mixtral"
        ),
        compute_pairwise_agreement(
            merged_df['llama_label'], merged_df['mixtral_label'], 
            "Llama", "Mixtral"
        )
    ]
    
    # Krippendorff's Alpha
    krippendorff_alpha = compute_krippendorff_alpha(merged_df)
    logger.info(f"  Krippendorff's Alpha: {krippendorff_alpha:.3f}")
    
    # Interpretation
    if krippendorff_alpha >= 0.80:
        interpretation = "Excellent agreement"
    elif krippendorff_alpha >= 0.67:
        interpretation = "Good agreement"
    elif krippendorff_alpha >= 0.50:
        interpretation = "Moderate agreement"
    else:
        interpretation = "Poor agreement"
    logger.info(f"  Interpretation: {interpretation}")
    
    # Step 4: Class distributions
    logger.info("\nClass distributions:")
    for llm in ['qwen', 'llama', 'mixtral', 'consensus']:
        col = f'{llm}_label' if llm != 'consensus' else 'consensus_label'
        dist = merged_df[col].value_counts()
        logger.info(f"  {llm.capitalize()}:")
        for label, count in dist.items():
            logger.info(f"    {label}: {count}")
    
    # Step 5: Optionally merge with user data
    if user_data_path is not None:
        merged_df = load_and_merge_user_data(merged_df, user_data_path)
    
    # Compile statistics
    statistics = {
        'summary': {
            'total_users': int(len(merged_df)),
            'unanimous_agreement': int(unanimous),
            'majority_agreement': int(majority),
            'no_consensus': int(no_consensus),
            'unanimous_pct': float(unanimous / len(merged_df) * 100),
            'majority_pct': float(majority / len(merged_df) * 100),
            'no_consensus_pct': float(no_consensus / len(merged_df) * 100),
            'krippendorff_alpha': float(krippendorff_alpha),
            'interpretation': interpretation
        },
        'pairwise_agreement': pairwise_metrics,
        'class_distribution': {
            'qwen': merged_df['qwen_label'].value_counts().to_dict(),
            'llama': merged_df['llama_label'].value_counts().to_dict(),
            'mixtral': merged_df['mixtral_label'].value_counts().to_dict(),
            'consensus': merged_df['consensus_label'].value_counts().to_dict()
        }
    }
    
    logger.info("\n✓ Consensus computation complete!")
    
    return merged_df, statistics


# ============================================================================
# Save Functions
# ============================================================================

def save_consensus(
    consensus_df: pd.DataFrame,
    output_dir: Path,
    save_minimal: bool = True,
    save_full: bool = True
) -> None:
    """
    Save consensus results to CSV files.
    
    Args:
        consensus_df: DataFrame with consensus labels
        output_dir: Output directory
        save_minimal: Whether to save minimal consensus (for GNN)
        save_full: Whether to save full consensus with user data (for HITL)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("\nSaving consensus results...")
    
    # Minimal consensus (for GNN training)
    if save_minimal:
        minimal_cols = [
            'username', 'consensus_label', 'agreement_count',
            'qwen_label', 'llama_label', 'mixtral_label'
        ]
        minimal_df = consensus_df[minimal_cols]
        minimal_path = output_dir / 'labeled_users_consensus.csv'
        minimal_df.to_csv(minimal_path, index=False)
        logger.info(f"  ✓ Minimal: {minimal_path}")
    
    # Full consensus (for HITL and analysis)
    if save_full:
        full_path = output_dir / 'labeled_users_consensus_with_data.csv'
        consensus_df.to_csv(full_path, index=False)
        logger.info(f"  ✓ Full: {full_path}")


def save_statistics(
    statistics: Dict,
    output_path: Path
) -> None:
    """
    Save voting statistics to JSON file.
    
    Args:
        statistics: Statistics dictionary
        output_path: Output file path
    """
    import json
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(statistics, f, indent=2)
    
    logger.info(f"  ✓ Statistics: {output_path}")