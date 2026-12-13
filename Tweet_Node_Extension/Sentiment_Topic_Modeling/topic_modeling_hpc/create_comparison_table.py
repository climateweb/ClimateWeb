#!/usr/bin/env python3
"""
Create Comparison Table for Outlier Reduction Experiments
Generates a comprehensive CSV table comparing all experiments
with their thresholds, metrics, and performance.
"""

import json
import pandas as pd
from pathlib import Path
import os


def load_experiment_results(base_dir):
    """Load results from all experiment metadata files"""
    
    results = []
    experiment_dirs = sorted([d for d in base_dir.iterdir() if d.is_dir()])
    
    for exp_dir in experiment_dirs:
        metadata_file = exp_dir / "metadata.json"
        
        if not metadata_file.exists():
            print(f"⚠️  Skipping {exp_dir.name} - no metadata.json")
            continue
        
        try:
            with open(metadata_file, 'r') as f:
                data = json.load(f)
            
            # Extract relevant information
            result = {
                'experiment': exp_dir.name,
                'strategy': ', '.join(data.get('strategies_used', ['unknown'])),
                'threshold_ctfidf': data.get('ctfidf_threshold'),
                'threshold_embeddings': data.get('embedding_threshold'),
                'outliers_before': data.get('outliers_before'),
                'outliers_after': data.get('outliers_after'),
                'outliers_reduced': data.get('outliers_reduced'),
                'reduction_percentage': data.get('reduction_percentage'),
                'num_topics': data.get('n_topics'),
                'coherence': data.get('cv_coherence'),
                'diversity': data.get('topic_diversity'),
                'pairwise_diversity': data.get('pairwise_diversity'),  # Added!
                'timestamp': data.get('timestamp'),
            }
            
            results.append(result)
            print(f"✓ Loaded {exp_dir.name}")
            
        except Exception as e:
            print(f"❌ Error loading {exp_dir.name}: {e}")
    
    return results


def create_comparison_table(results):
    """Create a pandas DataFrame with comparison data"""
    
    df = pd.DataFrame(results)
    
    # Sort by reduction percentage (descending)
    df = df.sort_values('reduction_percentage', ascending=False)
    
    return df


def add_summary_statistics(df):
    """Print summary statistics grouped by strategy"""
    
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    
    # Group by strategy
    strategies = df['strategy'].unique()
    
    for strategy in strategies:
        strategy_df = df[df['strategy'] == strategy]
        
        print(f"\n{strategy.upper()} Strategy:")
        print(f"  Experiments: {len(strategy_df)}")
        print(f"  Outlier Reduction:")
        print(f"    Average: {strategy_df['reduction_percentage'].mean():.2f}%")
        print(f"    Min: {strategy_df['reduction_percentage'].min():.2f}%")
        print(f"    Max: {strategy_df['reduction_percentage'].max():.2f}%")
        
        # Coherence stats (if available)
        coherence_available = strategy_df['coherence'].notna()
        if coherence_available.any():
            coherent = strategy_df[coherence_available]
            print(f"  Coherence (C_V):")
            print(f"    Average: {coherent['coherence'].mean():.4f}")
            print(f"    Min: {coherent['coherence'].min():.4f}")
            print(f"    Max: {coherent['coherence'].max():.4f}")
        
        # Diversity stats (if available)
        diversity_available = strategy_df['diversity'].notna()
        if diversity_available.any():
            diverse = strategy_df[diversity_available]
            print(f"  Topic Diversity:")
            print(f"    Average: {diverse['diversity'].mean():.4f}")
            print(f"    Min: {diverse['diversity'].min():.4f}")
            print(f"    Max: {diverse['diversity'].max():.4f}")
        
        # Pairwise Diversity stats (if available)
        pairwise_available = strategy_df['pairwise_diversity'].notna()
        if pairwise_available.any():
            pairwise = strategy_df[pairwise_available]
            print(f"  Pairwise Diversity:")
            print(f"    Average: {pairwise['pairwise_diversity'].mean():.4f}")
            print(f"    Min: {pairwise['pairwise_diversity'].min():.4f}")
            print(f"    Max: {pairwise['pairwise_diversity'].max():.4f}")


def print_top_performers(df):
    """Print top performing experiments"""
    
    print("\n" + "="*80)
    print("TOP PERFORMERS")
    print("="*80)
    
    # Best outlier reduction
    best_reduction = df.loc[df['reduction_percentage'].idxmax()]
    print(f"\nBest Outlier Reduction:")
    print(f"  Experiment: {best_reduction['experiment']}")
    print(f"  Reduction: {best_reduction['reduction_percentage']:.2f}%")
    print(f"  Strategy: {best_reduction['strategy']}")
    print(f"  Thresholds: c-TF-IDF={best_reduction['threshold_ctfidf']}, Embeddings={best_reduction['threshold_embeddings']}")
    
    # Best coherence (if available)
    coherence_available = df['coherence'].notna()
    if coherence_available.any():
        best_coherence = df[coherence_available].loc[df[coherence_available]['coherence'].idxmax()]
        print(f"\nBest Coherence (C_V):")
        print(f"  Experiment: {best_coherence['experiment']}")
        print(f"  Coherence: {best_coherence['coherence']:.4f}")
        print(f"  Strategy: {best_coherence['strategy']}")
        print(f"  Thresholds: c-TF-IDF={best_coherence['threshold_ctfidf']}, Embeddings={best_coherence['threshold_embeddings']}")
        print(f"  Outlier Reduction: {best_coherence['reduction_percentage']:.2f}%")
    
    # Best topic diversity (if available)
    diversity_available = df['diversity'].notna()
    if diversity_available.any():
        best_diversity = df[diversity_available].loc[df[diversity_available]['diversity'].idxmax()]
        print(f"\nBest Topic Diversity:")
        print(f"  Experiment: {best_diversity['experiment']}")
        print(f"  Diversity: {best_diversity['diversity']:.4f}")
        print(f"  Strategy: {best_diversity['strategy']}")
        print(f"  Thresholds: c-TF-IDF={best_diversity['threshold_ctfidf']}, Embeddings={best_diversity['threshold_embeddings']}")
        print(f"  Outlier Reduction: {best_diversity['reduction_percentage']:.2f}%")
    
    # Best pairwise diversity (if available)
    pairwise_available = df['pairwise_diversity'].notna()
    if pairwise_available.any():
        best_pairwise = df[pairwise_available].loc[df[pairwise_available]['pairwise_diversity'].idxmax()]
        print(f"\nBest Pairwise Diversity:")
        print(f"  Experiment: {best_pairwise['experiment']}")
        print(f"  Pairwise Diversity: {best_pairwise['pairwise_diversity']:.4f}")
        print(f"  Strategy: {best_pairwise['strategy']}")
        print(f"  Thresholds: c-TF-IDF={best_pairwise['threshold_ctfidf']}, Embeddings={best_pairwise['threshold_embeddings']}")
        print(f"  Outlier Reduction: {best_pairwise['reduction_percentage']:.2f}%")
    
    print("="*80)


def main():
    """Main function to create comparison tables"""
    
    workspace = Path(f"/pfs/work9/workspace/scratch/{os.environ.get('USER', '<your_username>')}-topic_modeling_data")
    base_dir = workspace / "topic_modeling_hpc" / "experiments"
    output_file = workspace / "topic_modeling_hpc" / "comparison_table.csv"
    summary_file = workspace / "topic_modeling_hpc" / "comparison_summary.csv"
    
    print("="*80)
    print("Outlier Reduction Experiments - Comparison Table")
    print("="*80)
    print(f"\nBase directory: {base_dir}")
    print(f"Output file: {output_file}")
    print()
    
    # Load results
    print("Loading experiment results...")
    results = load_experiment_results(base_dir)
    print(f"\nLoaded {len(results)} experiments\n")
    
    if len(results) == 0:
        print("❌ No experiments found!")
        return False
    
    # Create DataFrame
    print("Creating comparison table...")
    df = create_comparison_table(results)
    
    # Add statistics
    add_summary_statistics(df)
    
    # Print top performers
    print_top_performers(df)
    
    # Save full table
    print(f"\nSaving comparison table to {output_file}...")
    df.to_csv(output_file, index=False)
    print(f"✅ Comparison table saved to {output_file}")
    print(f"   Total experiments: {len(df)}")
    
    # Create summary table (key metrics only)
    summary_df = df[[
        'experiment', 'strategy', 
        'threshold_ctfidf', 'threshold_embeddings',
        'reduction_percentage', 
        'coherence', 'diversity', 'pairwise_diversity',  # Added pairwise_diversity!
        'num_topics'
    ]].copy()
    
    summary_df.to_csv(summary_file, index=False)
    print(f"✅ Summary table saved to {summary_file}")
    
    return True


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)