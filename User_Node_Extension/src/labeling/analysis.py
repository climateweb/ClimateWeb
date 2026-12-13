"""
LLM Comparative Analysis Module
================================

Analyze differences in LLM labeling behavior across models with focus on:
1. Agreement metrics and data quality
2. Systematic bias detection  
3. Feature-based disagreement analysis

Functions:
- compute_agreement_metrics: Calculate inter-annotator agreement statistics
- plot_class_distributions: Compare label distributions across LLMs
- plot_confusion_matrices: Visualize LLM vs Consensus disagreements
- analyze_disagreement_features: Examine features causing disagreements
- generate_summary_report: Create markdown summary of findings
- run_full_analysis: Execute complete analysis pipeline

"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, cohen_kappa_score
from collections import Counter, defaultdict
import itertools


logger = logging.getLogger(__name__)


# ============================================================================
# Domain-Specific Keywords
# ============================================================================
# Predifined actor_type are
# normalized from:
# # label_mapping = {
#             "scientist": "scientist/academic",
#             "academic": "scientist/academic",
#             "researcher": "scientist/academic",
#             "ngo": "ngo",
#             "non-governmental organization": "ngo",
#             "nonprofit": "ngo",
#             "org": "organization",
#             "company": "organization",
#             "business": "organization",
#             "individual": "citizen",
#             "user": "citizen",
#             "general public": "citizen",
#         }
# Formal:
# predefined_labels = [
#         "journalist",
#         "politician",
#         "activist",
#         "ngo",
#         "scientist/academic",
#         "citizen",
#         "organization",
#         "other"
#     ]

DOMAIN_KEYWORDS = {
    'political': [
        'policy', 'government', 'election', 'vote', 'parliament', 'congress',
        'minister', 'senator', 'representative', 'legislation', 'bill', 'law'
    ],
    'scientific': [
        'research', 'study', 'data', 'science', 'analysis', 'evidence',
        'paper', 'journal', 'peer', 'review', 'findings', 'methodology'
    ],
    'activist': [
        'action', 'movement', 'protest', 'strike', 'rally', 'campaign',
        'petition', 'demand', 'justice', 'rights', 'fight', 'solidarity'
    ],
    'media': [
        'report', 'news', 'article', 'story', 'coverage', 'breaking',
        'exclusive', 'source', 'journalist', 'media', 'press', 'headline'
    ],
    'corporate': [
        'business', 'company', 'corporate', 'industry', 'market', 'profit',
        'investment', 'shareholder', 'CEO', 'executive', 'enterprise', 'firm'
    ]
}

ACTION_VERBS = {
    'advocacy': [
        'urge', 'demand', 'call', 'push', 'advocate', 'campaign',
        'pressure', 'mobilize', 'organize', 'rally', 'protest'
    ],
    'information': [
        'report', 'announce', 'reveal', 'disclose', 'show', 'demonstrate',
        'explain', 'clarify', 'present', 'publish', 'share'
    ],
    'analysis': [
        'analyze', 'examine', 'investigate', 'assess', 'evaluate', 'study',
        'review', 'explore', 'research', 'consider', 'compare'
    ]
}


# ============================================================================
# Feature Extraction Utilities
# ============================================================================

def compute_keyword_density(text: str, keywords: List[str]) -> float:
    """Compute keyword density (keywords per 100 words)."""
    if not text or not isinstance(text, str):
        return 0.0
    
    text_lower = text.lower()
    words = text_lower.split()
    if len(words) == 0:
        return 0.0
    
    keyword_count = sum(1 for word in words if any(kw in word for kw in keywords))
    return (keyword_count / len(words)) * 100


def count_keywords(text: str, keywords: List[str]) -> int:
    """Count occurrences of keywords in text."""
    if not text or not isinstance(text, str):
        return 0
    
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw in text_lower)


def count_questions(text: str) -> int:
    """Count question marks in text."""
    if not text or not isinstance(text, str):
        return 0
    return text.count('?')


def count_emoticons(text: str) -> int:
    """Count common emoticons in text."""
    if not text or not isinstance(text, str):
        return 0
    
    emoticons = [':)', ':(', ':D', ';)', ':P', ':/', ':|', '<3', '^^', '>_<']
    return sum(text.count(em) for em in emoticons)

def extract_rich_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract rich domain-specific features from user profiles.
    
    Features:
    - Domain keyword densities (5 types)
    - Action verb counts (3 types)
    - Question count
    - Tweet-to-reply ratio
    - Verified status
    - Average tweet length
    - Emoticon usage
    
    Args:
        df: DataFrame with user profile columns
        
    Returns:
        DataFrame with extracted features
    """
    logger.info("Extracting rich features...")
    
    # Validate required columns
    required_cols = ['description', 'tweet_t_texts', 'reply_texts', 'tweet_m_texts']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        logger.error(f"Missing columns: {missing_cols}")
        raise ValueError(f"Missing columns: {missing_cols}")
    
    # Combine all text
    df['all_text'] = (
        df['description'].fillna('') + ' ' +
        df['tweet_t_texts'].fillna('') + ' ' +
        df['reply_texts'].fillna('') + ' ' +
        df['tweet_m_texts'].fillna('')
    )
    
    # Domain keyword densities
    for domain, keywords in DOMAIN_KEYWORDS.items():
        df[f'{domain}_density'] = df['all_text'].apply(
            lambda x: compute_keyword_density(x, keywords)
        )
    
    # Action verb counts
    for verb_type, verbs in ACTION_VERBS.items():
        df[f'{verb_type}_count'] = df['all_text'].apply(
            lambda x: count_keywords(x, verbs)
        )
    
    # Behavioral features
    df['question_count'] = df['all_text'].apply(count_questions)
    df['emoticon_count'] = df['all_text'].apply(count_emoticons)
    
    # Tweet metrics
    df['tweet_count'] = df['tweet_t_texts'].apply(lambda x: len(str(x).split()) if pd.notna(x) else 0)
    df['reply_count'] = df['reply_texts'].apply(lambda x: len(str(x).split()) if pd.notna(x) else 0)
    df['tweet_to_reply_ratio'] = df.apply(
        lambda row: row['tweet_count'] / row['reply_count'] if row['reply_count'] > 0 else 0,
        axis=1
    )
    df['avg_tweet_length'] = df['tweet_t_texts'].apply(
        lambda x: len(str(x).split()) / max(1, str(x).count('.')) if pd.notna(x) else 0
    )
    
    # Verified status
    if 'verified' in df.columns:
        df['is_verified'] = df['verified'].fillna(False).astype(int)
    else:
        df['is_verified'] = 0
    
    logger.info("  ✓ Feature extraction complete")
    
    return df

# ============================================================================
# Agreement Metrics
# ============================================================================

def compute_agreement_metrics(df: pd.DataFrame) -> Dict:
    """
    Compute comprehensive agreement metrics.
    
    Returns:
        Dictionary with:
        - Pairwise Cohen's Kappa
        - Per-class agreement rates
        - Overall agreement statistics
    """
    logger.info("Computing agreement metrics...")
    
    # Filter out no_consensus samples for metrics
    df_with_consensus = df[df['consensus_label'] != 'no_consensus'].copy()
    
    # Pairwise Cohen's Kappa
    kappas = {}
    llm_pairs = [('qwen', 'llama'), ('qwen', 'mixtral'), ('llama', 'mixtral')]
    
    for llm1, llm2 in llm_pairs:
        kappa = cohen_kappa_score(
            df_with_consensus[f'{llm1}_label'],
            df_with_consensus[f'{llm2}_label']
        )
        kappas[f'{llm1}_vs_{llm2}'] = float(kappa)
        logger.info(f"  Cohen's Kappa ({llm1} vs {llm2}): {kappa:.3f}")
    
    # Per-class agreement rates (LLM vs Consensus)
    per_class_agreement = {}
    for label in df_with_consensus['consensus_label'].unique():
        label_subset = df_with_consensus[df_with_consensus['consensus_label'] == label]
        
        per_class_agreement[label] = {}
        for llm in ['qwen', 'llama', 'mixtral']:
            agreement = (label_subset[f'{llm}_label'] == label).sum() / len(label_subset)
            per_class_agreement[label][llm] = float(agreement)
    
    # Overall statistics
    total = len(df)
    full_consensus = len(df[df['agreement_count'] == 3])
    partial_consensus = len(df[df['agreement_count'] == 2])
    no_consensus = len(df[df['agreement_count'] == 0])
    
    overall_stats = {
        'total_samples': int(total),
        'full_consensus_count': int(full_consensus),
        'full_consensus_pct': float(full_consensus / total * 100),
        'partial_consensus_count': int(partial_consensus),
        'partial_consensus_pct': float(partial_consensus / total * 100),
        'no_consensus_count': int(no_consensus),
        'no_consensus_pct': float(no_consensus / total * 100)
    }
    
    metrics = {
        'pairwise_kappa': kappas,
        'per_class_agreement': per_class_agreement,
        'overall_statistics': overall_stats
    }
    
    logger.info("  ✓ Agreement metrics computed")
    
    return metrics


# ============================================================================
#  Class Distributions (3 separate charts)
# ============================================================================

def plot_class_distributions(df: pd.DataFrame, output_dir: Path) -> None:
    """
    Create combined class distribution chart with LLMs and Consensus together.
    """
    logger.info("Creating combined class distribution chart...")
    
    # Filter out no_consensus
    df_clean = df[df['consensus_label'] != 'no_consensus'].copy()
    labels = sorted(df_clean['consensus_label'].unique())
    
    # ========================================================================
    # Combined Chart: LLMs + Consensus
    # ========================================================================
    fig, ax = plt.subplots(figsize=(14, 7))
    
    x = np.arange(len(labels))
    width = 0.2  # 4 bars per group
    
    qwen_counts = [len(df_clean[df_clean['qwen_label'] == label]) for label in labels]
    llama_counts = [len(df_clean[df_clean['llama_label'] == label]) for label in labels]
    mixtral_counts = [len(df_clean[df_clean['mixtral_label'] == label]) for label in labels]
    consensus_counts = [len(df_clean[df_clean['consensus_label'] == label]) for label in labels]
    
    ax.bar(x - 1.5*width, qwen_counts, width, label='Qwen', color='steelblue', alpha=0.8)
    ax.bar(x - 0.5*width, llama_counts, width, label='Llama', color='darkorange', alpha=0.8)
    ax.bar(x + 0.5*width, mixtral_counts, width, label='Mixtral', color='forestgreen', alpha=0.8)
    ax.bar(x + 1.5*width, consensus_counts, width, label='Consensus', color='crimson', alpha=0.8)
    
    ax.set_xlabel('Actor Type', fontsize=13, fontweight='bold')
    ax.set_ylabel('Count', fontsize=13, fontweight='bold')
    ax.set_title('Class Distribution: LLMs vs Consensus', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=11)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'class_distribution_combined.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("  ✓ Saved: class_distribution_combined.png")
    
    # ========================================================================
    # Still keep agreement rate chart (separate)
    # ========================================================================
    fig, ax = plt.subplots(figsize=(12, 6))
    
    agreement_rates = {llm: [] for llm in ['qwen', 'llama', 'mixtral']}
    
    for label in labels:
        label_subset = df_clean[df_clean['consensus_label'] == label]
        for llm in ['qwen', 'llama', 'mixtral']:
            rate = (label_subset[f'{llm}_label'] == label).sum() / len(label_subset) * 100
            agreement_rates[llm].append(rate)
    
    x = np.arange(len(labels))
    width = 0.25
    
    ax.bar(x - width, agreement_rates['qwen'], width, label='Qwen', color='steelblue', alpha=0.8)
    ax.bar(x, agreement_rates['llama'], width, label='Llama', color='darkorange', alpha=0.8)
    ax.bar(x + width, agreement_rates['mixtral'], width, label='Mixtral', color='forestgreen', alpha=0.8)
    
    ax.set_xlabel('Actor Type', fontsize=12)
    ax.set_ylabel('Agreement Rate (%)', fontsize=12)
    ax.set_title('LLM vs Consensus Agreement Rate by Class', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 105])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'agreement_rate_by_class.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("  ✓ Saved: agreement_rate_by_class.png")


# ============================================================================
# Confusion Matrices
# ============================================================================

# def plot_confusion_matrices(df: pd.DataFrame, output_dir: Path) -> None:
#     """
#     Create confusion matrices: Each LLM vs Consensus (NOT pairwise LLM).
#     Filter out no_consensus samples.
    
#     Args:
#         df: Consensus DataFrame
#         output_dir: Output directory
#     """
#     logger.info("Creating confusion matrices (LLM vs Consensus)...")
    
#     # Filter out no_consensus
#     df_clean = df[df['consensus_label'] != 'no_consensus'].copy()
#     labels = sorted(df_clean['consensus_label'].unique())
    
#     for llm in ['qwen', 'llama', 'mixtral']:
#         logger.info(f"  Generating {llm.capitalize()} vs Consensus...")
        
#         # Create confusion matrix
#         cm = confusion_matrix(
#             df_clean['consensus_label'],  # True labels (y_true)
#             df_clean[f'{llm}_label'],     # Predicted labels (y_pred)
#             labels=labels
#         )
        
#         # Plot
#         fig, ax = plt.subplots(figsize=(10, 8))
#         sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
#                     xticklabels=labels, yticklabels=labels, ax=ax,
#                     cbar_kws={'label': 'Count'})
        
#         ax.set_xlabel(f'{llm.capitalize()} Labels', fontsize=12)
#         ax.set_ylabel('Consensus Labels', fontsize=12)
#         ax.set_title(f'Confusion Matrix: {llm.capitalize()} vs Consensus', 
#                      fontsize=14, fontweight='bold')
        
#         plt.tight_layout()
#         output_path = output_dir / f'confusion_{llm}_vs_consensus.png'
#         plt.savefig(output_path, dpi=300, bbox_inches='tight')
#         plt.close()
        
#         logger.info(f"    ✓ Saved: {output_path.name}")
def plot_confusion_matrices(df: pd.DataFrame, output_dir: Path) -> None:
    """
    Create confusion matrices for:
    1. Each LLM vs Consensus
    2. Pairwise LLM comparisons (e.g., Qwen vs Llama)
    """
    logger.info("Starting confusion matrix generation...")
    
    # 1. Setup and Cleaning
    # Filter out no_consensus for the "vs Consensus" plots
    df_clean = df[df['consensus_label'] != 'no_consensus'].copy()
    
    # Define models and columns
    llms = ['qwen', 'mixtral', 'llama']
    # Use all unique labels present in the dataset to keep axes consistent
    all_labels = sorted(df_clean['consensus_label'].unique())
    
    # 2. Define the comparisons to perform
    # Comparison format: (y_true_col, x_pred_col, title_suffix, filename_suffix)
    comparisons = []
    
    # Add LLM vs Consensus
    for llm in llms:
        comparisons.append((
            'consensus_label', 
            f'{llm}_label', 
            f'{llm.capitalize()} vs Consensus', 
            f'{llm}_vs_consensus'
        ))
    
    # Add Pairwise LLM vs LLM
    for model_a, model_b in itertools.combinations(llms, 2):
        comparisons.append((
            f'{model_a}_label', 
            f'{model_b}_label', 
            f'{model_b.capitalize()} vs {model_a.capitalize()}', 
            f'{model_b}_vs_{model_a}'
        ))

    # 3. Execution Loop
    for y_col, x_col, title, filename in comparisons:
        logger.info(f"  Generating: {title}...")
        
        # Calculate matrix
        cm = confusion_matrix(
            df_clean[y_col], 
            df_clean[x_col], 
            labels=all_labels
        )
        
        # Plotting
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=all_labels, yticklabels=all_labels, 
            ax=ax, cbar_kws={'label': 'Count'}
        )
        
        ax.set_ylabel(y_col.replace('_label', '').capitalize(), fontsize=12, fontweight='bold')
        ax.set_xlabel(x_col.replace('_label', '').capitalize(), fontsize=12, fontweight='bold')
        ax.set_title(f'Confusion Matrix: {title}', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        output_path = output_dir / f'confusion_{filename}.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"    ✓ Saved: {output_path.name}")

    logger.info("Successfully generated all confusion matrices.")

# ============================================================================
# Feature Analysis (Focus on Disagreement-Causing Features)
# ============================================================================

def analyze_disagreement_features(df: pd.DataFrame, output_dir: Path) -> None:
    """
    Analyze features that cause disagreements between LLMs.
    
    Focus:
    - Compare feature distributions for agreement vs disagreement cases
    - Identify features with highest variance across LLMs
    - Create interpretable summary
    
    Args:
        df: DataFrame with extracted features
        output_dir: Output directory
    """
    logger.info("Analyzing disagreement-causing features...")
    
    # Filter to samples with consensus (for fair comparison)
    df_consensus = df[df['consensus_label'] != 'no_consensus'].copy()
    
    # Define agreement status
    df_consensus['full_agreement'] = (df_consensus['agreement_count'] == 3)
    
    # Feature groups
    feature_groups = {
        'Action Verbs': ['advocacy_count', 'information_count', 'analysis_count'],
        'Behavioral': ['question_count', 'tweet_to_reply_ratio', 'is_verified', 'emoticon_count'],
        'Domain Keywords': ['political_density', 'scientific_density', 'activist_density', 
                           'media_density', 'corporate_density']
    }
    
    # ========================================================================
    # Analysis 1: Feature differences for agreement vs disagreement
    # ========================================================================
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    for idx, (group_name, features) in enumerate(feature_groups.items()):
        ax = axes[idx]
        
        # Compute means
        agree_means = df_consensus[df_consensus['full_agreement']][features].mean()
        disagree_means = df_consensus[~df_consensus['full_agreement']][features].mean()
        
        x = np.arange(len(features))
        width = 0.35
        
        ax.bar(x - width/2, agree_means, width, label='Full Agreement', color='lightgreen', alpha=0.8)
        ax.bar(x + width/2, disagree_means, width, label='Disagreement', color='salmon', alpha=0.8)
        
        ax.set_ylabel('Mean Value', fontsize=10)
        ax.set_title(f'{group_name} - Agreement vs Disagreement', fontsize=11, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(features, rotation=45, ha='right', fontsize=9)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'disagreement_feature_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("  ✓ Saved: disagreement_feature_comparison.png")
    
    # ========================================================================
    # Analysis 2: Top disagreement-causing features (summary)
    # ========================================================================
    disagreement_stats = []
    
    all_features = sum(feature_groups.values(), [])
    
    for feature in all_features:
        agree_mean = df_consensus[df_consensus['full_agreement']][feature].mean()
        disagree_mean = df_consensus[~df_consensus['full_agreement']][feature].mean()
        
        # Compute difference (absolute and relative)
        abs_diff = abs(agree_mean - disagree_mean)
        rel_diff = abs_diff / (agree_mean + 1e-6) * 100  # Avoid division by zero
        
        disagreement_stats.append({
            'feature': feature,
            'agreement_mean': float(agree_mean),
            'disagreement_mean': float(disagree_mean),
            'absolute_difference': float(abs_diff),
            'relative_difference_pct': float(rel_diff)
        })
    
    # Sort by relative difference
    disagreement_stats = sorted(disagreement_stats, key=lambda x: x['relative_difference_pct'], reverse=True)
    
    # Save to CSV
    stats_df = pd.DataFrame(disagreement_stats)
    stats_path = output_dir / 'disagreement_feature_importance.csv'
    stats_df.to_csv(stats_path, index=False)
    logger.info(f"  ✓ Saved: {stats_path.name}")
    
    # Print top 5
    logger.info("\n  Top 5 Disagreement-Causing Features:")
    for i, stat in enumerate(disagreement_stats[:5], 1):
        logger.info(f"    {i}. {stat['feature']}: {stat['relative_difference_pct']:.1f}% difference")


# ============================================================================
# Per-LLM Feature Analysis (3 comparative plots)
# ============================================================================

def analyze_llm_feature_patterns(df: pd.DataFrame, output_dir: Path) -> None:
    """
    Compare feature patterns across LLMs in 3 comparative plots.
    """
    logger.info("Analyzing per-LLM feature patterns...")
    
    df_clean = df[df['consensus_label'] != 'no_consensus'].copy()
    
    feature_groups = {
        'Action Verbs': ['advocacy_count', 'information_count', 'analysis_count'],
        'Behavioral': ['question_count', 'tweet_to_reply_ratio', 'is_verified', 'emoticon_count'],
        'Domain Keywords': ['political_density', 'scientific_density', 'activist_density', 
                           'media_density', 'corporate_density']
    }
    
    # ========================================================================
    # Create 3 comparative plots (IMPROVED LAYOUT)
    # ========================================================================
    for group_name, features in feature_groups.items():
        logger.info(f"  Creating {group_name} comparison...")
        
        # CHANGED: Make figure taller, adjust spacing
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        for idx, llm in enumerate(['qwen', 'llama', 'mixtral']):
            ax = axes[idx]
            
            # Group by LLM's label
            grouped = df_clean.groupby(f'{llm}_label')[features].mean()
            
            # CHANGED: Transpose for better readability (features on y-axis)
            grouped_T = grouped.T
            
            # Plot heatmap
            sns.heatmap(grouped_T, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax,
                       cbar_kws={'label': 'Mean Value'}, 
                       annot_kws={'fontsize': 9})  # CHANGED: Smaller font
            
            ax.set_title(f'{llm.capitalize()}', fontsize=13, fontweight='bold')
            ax.set_xlabel('Actor Type', fontsize=11)
            
            # CHANGED: Only show y-label on first subplot
            if idx == 0:
                ax.set_ylabel('Feature', fontsize=11)
            else:
                ax.set_ylabel('')
            
            # CHANGED: Rotate x-axis labels for readability
            ax.tick_params(axis='x', rotation=45, labelsize=9)
            ax.tick_params(axis='y', rotation=0, labelsize=9)
        
        plt.suptitle(f'{group_name} by Actor Type - LLM Comparison', 
                    fontsize=15, fontweight='bold', y=1.02)
        
        # CHANGED: Adjust spacing between subplots
        plt.tight_layout(rect=[0, 0, 1, 0.98])
        
        output_path = output_dir / f'llm_comparison_{group_name.lower().replace(" ", "_")}.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"    ✓ Saved: {output_path.name}")
    
    # ... rest of the function (CSV saving) remains the same


# ============================================================================
# Controversial Samples 
# ============================================================================

def identify_controversial_samples(df: pd.DataFrame, output_dir: Path, n_samples: int = 50) -> None:
    """
    Identify and save samples where all 3 LLMs disagree (no_consensus).
    
    Args:
        df: DataFrame with consensus data
        output_dir: Output directory
        n_samples: Number of samples to save for HITL
    """
    logger.info("Identifying controversial samples for HITL validation...")
    
    # Find samples with no consensus
    no_consensus = df[df['agreement_count'] == 0].copy()
    
    logger.info(f"  Found {len(no_consensus)} samples with no consensus")
    
    if len(no_consensus) == 0:
        logger.info("  No controversial samples found - all samples have at least 2 LLMs agreeing")
        return
    
    # Save subset for manual review
    cols_to_save = [
        'username', 'qwen_label', 'llama_label', 'mixtral_label',
        'description', 'tweet_t_texts', 'reply_texts',
        'political_density', 'scientific_density', 'activist_density',
        'advocacy_count', 'information_count', 'analysis_count'
    ]
    
    available_cols = [col for col in cols_to_save if col in no_consensus.columns]
    sample = no_consensus[available_cols].head(n_samples)
    
    output_path = output_dir / 'controversial_samples_for_hitl.csv'
    sample.to_csv(output_path, index=False)
    logger.info(f"  ✓ Saved {len(sample)} samples for HITL: {output_path.name}")
    
    # Save disagreement statistics
    label_combos = no_consensus[['qwen_label', 'llama_label', 'mixtral_label']].value_counts()
    
    disagreement_stats = {
        'total_samples': int(len(df)),
        'no_consensus_count': int(len(no_consensus)),
        'no_consensus_pct': float(len(no_consensus) / len(df) * 100),
        'most_common_disagreements': [
            {
                'qwen': combo[0],
                'llama': combo[1],
                'mixtral': combo[2],
                'count': int(count)
            }
            for combo, count in label_combos.head(10).items()
        ]
    }
    
    stats_path = output_dir / 'disagreement_statistics.json'
    with open(stats_path, 'w') as f:
        json.dump(disagreement_stats, f, indent=2)
    logger.info(f"  ✓ Saved: {stats_path.name}")


# ============================================================================
# Main Analysis Pipeline 
# ============================================================================

def run_full_analysis(
    consensus_df: pd.DataFrame,
    output_dir: Path
) -> None:
    """
    Run complete comparative analysis pipeline.
    
    Pipeline:
    1. Feature Extraction
    2. Agreement Metrics (Kappa, per-class)
    3. Class Distributions (3 separate charts)
    4. Confusion Matrices (LLM vs Consensus only)
    5. Disagreement Feature Analysis
    6. Per-LLM Feature Patterns
    7. Controversial Samples
    
    Args:
        consensus_df: DataFrame with consensus labels and user data
        output_dir: Output directory for results
    """
    logger.info("="*70)
    logger.info("COMPARATIVE ANALYSIS PIPELINE")
    logger.info("="*70)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ========================================================================
    # STEP 1: Feature Extraction
    # ========================================================================
    logger.info("\n" + "="*70)
    logger.info("STEP 1: FEATURE EXTRACTION")
    logger.info("="*70)
    consensus_df = extract_rich_features(consensus_df)
    
    # ========================================================================
    # STEP 2: Agreement Metrics
    # ========================================================================
    logger.info("\n" + "="*70)
    logger.info("STEP 2: AGREEMENT METRICS")
    logger.info("="*70)
    metrics = compute_agreement_metrics(consensus_df)
    
    # Save metrics
    metrics_path = output_dir / 'agreement_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"  ✓ Saved: {metrics_path.name}")
    
    # ========================================================================
    # STEP 3: Class Distributions (3 charts)
    # ========================================================================
    logger.info("\n" + "="*70)
    logger.info("STEP 3: CLASS DISTRIBUTIONS")
    logger.info("="*70)
    plot_class_distributions(consensus_df, output_dir)
    
    # ========================================================================
    # STEP 4: Confusion Matrices (LLM vs Consensus)
    # ========================================================================
    logger.info("\n" + "="*70)
    logger.info("STEP 4: CONFUSION MATRICES (LLM vs Consensus)")
    logger.info("="*70)
    plot_confusion_matrices(consensus_df, output_dir)
    
    # ========================================================================
    # STEP 5: Disagreement Feature Analysis
    # ========================================================================
    logger.info("\n" + "="*70)
    logger.info("STEP 5: DISAGREEMENT FEATURE ANALYSIS")
    logger.info("="*70)
    analyze_disagreement_features(consensus_df, output_dir)
    
    # ========================================================================
    # STEP 6: Per-LLM Feature Patterns
    # ========================================================================
    logger.info("\n" + "="*70)
    logger.info("STEP 6: PER-LLM FEATURE PATTERNS")
    logger.info("="*70)
    analyze_llm_feature_patterns(consensus_df, output_dir)
    
    # ========================================================================
    # STEP 7: Controversial Samples
    # ========================================================================
    logger.info("\n" + "="*70)
    logger.info("STEP 7: CONTROVERSIAL SAMPLES")
    logger.info("="*70)
    identify_controversial_samples(consensus_df, output_dir)
    
    # ========================================================================
    # Summary
    # ========================================================================
    logger.info("\n" + "="*70)
    logger.info("ANALYSIS COMPLETE!")
    logger.info("="*70)
    logger.info(f"\nResults saved to: {output_dir}")
    logger.info("\nGenerated files:")
    logger.info("  Metrics:")
    logger.info("    - agreement_metrics.json")
    logger.info("    - disagreement_statistics.json")
    logger.info("  Visualizations:")
    logger.info("    - class_distribution_llm_comparison.png")
    logger.info("    - consensus_distribution.png")
    logger.info("    - agreement_rate_by_class.png")
    logger.info("    - confusion_qwen_vs_consensus.png")
    logger.info("    - confusion_llama_vs_consensus.png")
    logger.info("    - confusion_mixtral_vs_consensus.png")
    logger.info("    - disagreement_feature_comparison.png")
    logger.info("    - llm_comparison_action_verbs.png")
    logger.info("    - llm_comparison_behavioral.png")
    logger.info("    - llm_comparison_domain_keywords.png")
    logger.info("  Data:")
    logger.info("    - disagreement_feature_importance.csv")
    logger.info("    - llm_feature_statistics.csv")
    logger.info("    - controversial_samples_for_hitl.csv")
    logger.info("="*70)