"""
Comprehensive Broker vs Non-Broker Analysis across all domains
Merged analysis (no authored/received split) for:
- Sentiment
- Emotion  
- Rhetorical Style
- Topic
- Visualization
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt
import os

from utils import load_user_community, merge_broker_types_from_neo4j
from constant import *


def prepare_broker_comparison_data(user_community):
    """Prepare data for broker vs non-broker comparison"""
    data = user_community.copy()
    
    # Convert to numeric
    numeric_cols = data.columns[data.dtypes == 'object'].tolist()
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    
    # Create activity log
    data["log_activity"] = np.log1p(data["n_authored_tweets"].fillna(0))
    
    return data


def merge_authored_received(data, outcome_prefix):
    """
    Merge authored and received values
    E.g. authored_sentiment_avg + received_sentiment_avg → sentiment_avg
    """
    authored_col = f"{outcome_prefix}_avg" if "sentiment" in outcome_prefix else f"authored_{outcome_prefix}"
    received_col = f"received_{outcome_prefix.replace('authored_', '')}" if "authored_" in outcome_prefix else f"received_{outcome_prefix}"
    
    # Handle different naming conventions
    if f"authored_{outcome_prefix}" in data.columns and f"received_{outcome_prefix}" in data.columns:
        authored_col = f"authored_{outcome_prefix}"
        received_col = f"received_{outcome_prefix}"
    
    if authored_col in data.columns and received_col in data.columns:
        merged = (data[authored_col] + data[received_col]) / 2
        return merged
    elif authored_col in data.columns:
        return data[authored_col]
    elif received_col in data.columns:
        return data[received_col]
    else:
        return None


def run_broker_comparison(data, outcome_var, outcome_name):
    """
    Run t-test and return results
    """
    clean = data.dropna(subset=[outcome_var, "is_broker"]).copy()
    clean["is_broker"] = clean["is_broker"].astype(bool)
    
    broker = clean[clean["is_broker"]][outcome_var]
    nonbroker = clean[~clean["is_broker"]][outcome_var]
    
    if len(broker) < 5 or len(nonbroker) < 5:
        return None
    
    broker_mean = broker.mean()
    nonbroker_mean = nonbroker.mean()
    difference = broker_mean - nonbroker_mean
    
    t_stat, p_val = stats.ttest_ind(broker, nonbroker)
    
    return {
        "outcome": outcome_name,
        "broker_mean": broker_mean,
        "nonbroker_mean": nonbroker_mean,
        "difference": difference,
        "p_value": p_val,
        "t_stat": t_stat,
        "n_broker": len(broker),
        "n_nonbroker": len(nonbroker)
    }


def analyze_sentiment(data):
    """Sentiment: merge authored and received"""
    print(f"\n{'='*80}")
    print("SENTIMENT: Broker vs Non-Broker (Merged)")
    print(f"{'='*80}\n")
    
    results = []
    
    # Merge authored and received sentiment
    data["sentiment_avg"] = (
        pd.to_numeric(data.get("authored_sentiment_avg"), errors='coerce') +
        pd.to_numeric(data.get("received_sentiment_avg"), errors='coerce')
    ) / 2
    
    result = run_broker_comparison(data, "sentiment_avg", "Sentiment")
    if result:
        results.append(result)
        print(f"Sentiment (Merged):")
        print(f"  Broker: {result['broker_mean']:.4f}")
        print(f"  Non-Broker: {result['nonbroker_mean']:.4f}")
        print(f"  Difference: {result['difference']:.4f}, p={result['p_value']:.4f} {'***' if result['p_value'] < 0.001 else '**' if result['p_value'] < 0.01 else '*' if result['p_value'] < 0.05 else 'ns'}\n")
    
    return results


def analyze_emotion(data):
    """Emotion: merge authored and received"""
    print(f"\n{'='*80}")
    print("EMOTION: Broker vs Non-Broker (Merged)")
    print(f"{'='*80}\n")
    
    results = []
    emotions = [
        "anger", "anticipation", "disgust", "fear", "joy", "love",
        "optimism", "pessimism", "sadness", "surprise", "trust"
    ]
    
    for emotion in emotions:
        authored_col = f"authored_emotion_{emotion}_prob"
        received_col = f"received_emotion_{emotion}_prob"
        merged_col = f"emotion_{emotion}_merged"
        
        if authored_col in data.columns and received_col in data.columns:
            data[merged_col] = (
                pd.to_numeric(data.get(authored_col), errors='coerce') +
                pd.to_numeric(data.get(received_col), errors='coerce')
            ) / 2
            
            result = run_broker_comparison(data, merged_col, emotion)
            if result:
                results.append(result)
                if result['p_value'] < 0.05:
                    print(f"{emotion}: {result['broker_mean']:.4f} vs {result['nonbroker_mean']:.4f}, p={result['p_value']:.4f} ***")
    
    return results


def analyze_rhetorical(data):
    """Rhetorical: merge authored and received"""
    print(f"\n{'='*80}")
    print("RHETORICAL: Broker vs Non-Broker (Merged)")
    print(f"{'='*80}\n")
    
    results = []
    strategies = [
        "logical_reasoning",
        "positive_self_construction",
        "emotive_appeals",
        "negative"
    ]
    
    for strategy in strategies:
        authored_col = f"authored_rs_{strategy}_prob"
        received_col = f"received_rs_{strategy}_prob"
        merged_col = f"rs_{strategy}_merged"
        
        if authored_col in data.columns and received_col in data.columns:
            data[merged_col] = (
                pd.to_numeric(data.get(authored_col), errors='coerce') +
                pd.to_numeric(data.get(received_col), errors='coerce')
            ) / 2
            
            result = run_broker_comparison(data, merged_col, strategy)
            if result:
                results.append(result)
                if result['p_value'] < 0.05:
                    print(f"{strategy}: {result['broker_mean']:.4f} vs {result['nonbroker_mean']:.4f}, p={result['p_value']:.4f} ***")
    
    return results


def analyze_topic(data):
    """Topic: merge authored and received (pull from constant)"""
    print(f"\n{'='*80}")
    print("TOPIC: Broker vs Non-Broker (Merged)")
    print(f"{'='*80}\n")
    
    results = []
    
    # Get topic columns from constant
    topic_cols = [col for col in data.columns if 'topic' in col.lower() and '_prob' in col.lower()]
    
    significant_topics = []
    
    for col in topic_cols:
        if not col.startswith('authored_topic_'):
            continue
        
        topic_name = col.replace('authored_topic_', '').replace('_prob', '')
        
        # Skip outliers/noise
        if 'outliers' in topic_name.lower() or 'noise' in topic_name.lower():
            continue
        
        received_col = f"received_topic_{topic_name}_prob"
        merged_col = f"topic_{topic_name}_merged"
        
        if received_col in data.columns:
            data[merged_col] = (
                pd.to_numeric(data.get(col), errors='coerce') +
                pd.to_numeric(data.get(received_col), errors='coerce')
            ) / 2
            
            result = run_broker_comparison(data, merged_col, topic_name)
            if result and result['p_value'] < 0.05:
                results.append(result)
                significant_topics.append(result)
    
    if significant_topics:
        print(f"Found {len(significant_topics)} significant topics:")
        for r in significant_topics[:10]:  # Show top 10
            print(f"  {r['outcome']}: {r['broker_mean']:.4f} vs {r['nonbroker_mean']:.4f}, p={r['p_value']:.4f} ***")
    else:
        print("No significant topic differences found")
    
    return results


def analyze_visualization(data):
    """Visualization: merge authored and received"""
    print(f"\n{'='*80}")
    print("VISUALIZATION: Broker vs Non-Broker (Merged)")
    print(f"{'='*80}\n")
    
    results = []
    
    # Get visualization columns
    vis_cols = [col for col in data.columns if ('visualization' in col.lower() or 'vis_' in col.lower()) and '_prob' in col.lower()]
    
    significant_vis = []
    
    for col in vis_cols:
        if not col.startswith('authored_vis'):
            continue
        
        vis_name = col.replace('authored_vis_', '').replace('_prob', '')
        received_col = col.replace('authored_', 'received_')
        merged_col = f"vis_{vis_name}_merged"
        
        if received_col in data.columns:
            data[merged_col] = (
                pd.to_numeric(data.get(col), errors='coerce') +
                pd.to_numeric(data.get(received_col), errors='coerce')
            ) / 2
            
            result = run_broker_comparison(data, merged_col, vis_name)
            if result and result['p_value'] < 0.05:
                results.append(result)
                significant_vis.append(result)
    
    if significant_vis:
        print(f"Found {len(significant_vis)} significant visualization differences:")
        for r in significant_vis[:10]:
            print(f"  {r['outcome']}: {r['broker_mean']:.4f} vs {r['nonbroker_mean']:.4f}, p={r['p_value']:.4f} ***")
    else:
        print("No significant visualization differences found")
    
    return results


def create_comprehensive_heatmap(all_results):
    """Create heatmap of all significant findings"""
    
    significant = [r for r in all_results if r['p_value'] < 0.05]
    
    if not significant:
        print("[Skipped] No significant results for heatmap")
        return
    
    sig_df = pd.DataFrame(significant)
    
    # Remove entropy rows and clean up names
    sig_df = sig_df[~sig_df['outcome'].str.contains('entropy', case=False, na=False)].copy()
    sig_df = sig_df[~sig_df['outcome'].str.contains('outliers', case=False, na=False)].copy()
    sig_df = sig_df[~sig_df['outcome'].str.contains('noise', case=False, na=False)].copy()
    sig_df['outcome'] = sig_df['outcome'].replace('Sentiment (Merged)', 'Sentiment')
    
    if sig_df.empty:
        print("[Skipped] No results after filtering")
        return
    
    # Create heatmap data
    heatmap_data = sig_df.set_index("outcome")[["broker_mean", "nonbroker_mean"]]
    
    fig, ax = plt.subplots(figsize=(12, max(8, len(heatmap_data) * 0.3)))
    
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt='.4f',
        cmap="RdYlGn",
        center=0.15,
        cbar_kws={'label': 'Mean Value'},
        linewidths=0.5,
        linecolor='gray',
        ax=ax
    )
    
    ax.set_title("Significant Differences: Broker vs Non-Broker (Emotion & Rhetorical)\np < 0.05",
                fontsize=13, fontweight='bold')
    ax.set_xlabel("User Type", fontsize=11, fontweight='bold')
    ax.set_ylabel("Outcome Variable", fontsize=11, fontweight='bold')
    
    plt.xticks(rotation=0)
    plt.yticks(rotation=0, fontsize=9)
    
    os.makedirs('output', exist_ok=True)
    plt.tight_layout()
    plt.savefig('output/figure_broker_vs_nonbroker_emotion_differences.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: output/figure_broker_vs_nonbroker_emotion_differences.png")


def create_summary_table(all_results):
    """Create comprehensive summary CSV"""
    
    summary_df = pd.DataFrame(all_results)
    summary_df = summary_df.sort_values('p_value')
    summary_df['significant'] = summary_df['p_value'].apply(
        lambda p: '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    )
    
    summary_df.to_csv('output/broker_vs_nonbroker_comprehensive_summary.csv', index=False)
    
    print("\n" + "="*100)
    print("COMPREHENSIVE BROKER vs NON-BROKER SUMMARY")
    print("="*100)
    print(summary_df[['outcome', 'broker_mean', 'nonbroker_mean', 'difference', 'p_value', 'significant']].head(30).to_string(index=False))
    print(f"\n... ({len(summary_df)} total outcomes analyzed)")
    print("\n✓ Saved: output/broker_vs_nonbroker_comprehensive_summary.csv")
    
    # Statistics
    sig_count = len(summary_df[summary_df['p_value'] < 0.05])
    print(f"\nTotal Significant Findings (p < 0.05): {sig_count}/{len(summary_df)} ({sig_count/len(summary_df)*100:.1f}%)")


def main():
    print("\n" + "="*80)
    print("COMPREHENSIVE BROKER vs NON-BROKER ANALYSIS")
    print("(All Domains, Merged Authored+Received)")
    print("="*80)
    
    print("\nLoading data...")
    user_community = load_user_community()
    
    print("Preparing data...")
    data = prepare_broker_comparison_data(user_community)
    
    # Sample info
    broker_count = data["is_broker"].sum()
    total_count = len(data)
    print(f"\nSample: {broker_count:,} brokers ({broker_count/total_count*100:.1f}%) vs {total_count-broker_count:,} non-brokers ({(total_count-broker_count)/total_count*100:.1f}%)")
    
    # Run all analyses
    all_results = []
    
    all_results.extend(analyze_sentiment(data))
    all_results.extend(analyze_emotion(data))
    all_results.extend(analyze_rhetorical(data))
    all_results.extend(analyze_topic(data))
    all_results.extend(analyze_visualization(data))
    
    # Create outputs
    create_comprehensive_heatmap(all_results)
    create_summary_table(all_results)
    
    print("\n" + "="*80)
    print("✓ Comprehensive Analysis Complete")
    print("="*80)


if __name__ == "__main__":
    main()
