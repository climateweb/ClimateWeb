"""
Compare Broker vs Non-Broker across all outcome domains
(Sentiment, Emotion, Rhetorical, Topic, Visualization)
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
    """
    Prepare data for broker vs non-broker comparison.
    Filter out NAs, create log_activity, etc.
    """
    data = user_community.copy()
    
    # Ensure numeric columns
    numeric_cols = [
        "n_authored_tweets", "betweenness_score", "cross_edges",
        "authored_sentiment_avg", "received_sentiment_avg",
        "authored_rs_entropy", "received_rs_entropy"
    ]
    
    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    
    # Create activity log
    data["log_activity"] = np.log1p(data["n_authored_tweets"].fillna(0))
    
    return data


def run_broker_vs_nonbroker_regression(data, outcome_var, control_vars=None):
    """
    Run OLS: outcome ~ is_broker + controls
    """
    if control_vars is None:
        control_vars = ["log_activity", "betweenness_score", "cross_edges"]
    
    # Drop missings
    required_cols = ["is_broker", outcome_var] + control_vars
    clean_data = data.dropna(subset=required_cols).copy()
    
    if clean_data.empty:
        return None
    
    # Convert to numeric
    clean_data["is_broker"] = clean_data["is_broker"].astype(int)
    for col in control_vars:
        clean_data[col] = pd.to_numeric(clean_data[col], errors="coerce")
    
    clean_data = clean_data.dropna()
    
    if len(clean_data) < 10:
        return None
    
    # Prepare X and y
    X = clean_data[["is_broker"] + control_vars].astype(float)
    X = sm.add_constant(X)
    y = clean_data[outcome_var].astype(float)
    
    # Fit model
    model = sm.OLS(y, X).fit(cov_type="HC3")
    
    return model, clean_data


def analyze_broker_vs_nonbroker_sentiment(data):
    """
    Compare sentiment between brokers and non-brokers
    """
    print(f"\n{'='*80}")
    print("SENTIMENT: Broker vs Non-Broker")
    print(f"{'='*80}\n")
    
    sentiment_vars = ["authored_sentiment_avg", "received_sentiment_avg"]
    
    for var in sentiment_vars:
        clean = data.dropna(subset=[var, "is_broker"]).copy()
        clean["is_broker"] = clean["is_broker"].astype(bool)
        
        print(f"\n{var}:")
        print(clean.groupby("is_broker")[var].agg(["count", "mean", "std"]))
        
        # T-test
        brokers = clean[clean["is_broker"]][var]
        non_brokers = clean[~clean["is_broker"]][var]
        
        if len(brokers) > 1 and len(non_brokers) > 1:
            t_stat, p_val = stats.ttest_ind(brokers, non_brokers)
            print(f"T-test: t={t_stat:.4f}, p={p_val:.4f} {'***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'}")
        
        # Regression
        result = run_broker_vs_nonbroker_regression(data, var)
        if result:
            model, _ = result
            print(f"\nRegression: {var}")
            print(f"Broker effect: {model.params['is_broker']:.4f}, p={model.pvalues['is_broker']:.4f}")


def analyze_broker_vs_nonbroker_emotion(data):
    """
    Compare emotions between brokers and non-brokers
    """
    print(f"\n{'='*80}")
    print("EMOTION: Broker vs Non-Broker")
    print(f"{'='*80}\n")
    
    emotion_vars = [
        "authored_emotion_anger_prob", "authored_emotion_anticipation_prob",
        "authored_emotion_disgust_prob", "authored_emotion_fear_prob",
        "authored_emotion_joy_prob", "authored_emotion_love_prob",
        "authored_emotion_optimism_prob", "authored_emotion_pessimism_prob",
        "authored_emotion_sadness_prob", "authored_emotion_surprise_prob",
        "authored_emotion_trust_prob"
    ]
    
    significant_emotions = []
    
    for var in emotion_vars:
        if var not in data.columns:
            continue
        
        clean = data.dropna(subset=[var, "is_broker"]).copy()
        clean["is_broker"] = clean["is_broker"].astype(bool)
        
        # T-test
        brokers = clean[clean["is_broker"]][var]
        non_brokers = clean[~clean["is_broker"]][var]
        
        if len(brokers) > 1 and len(non_brokers) > 1:
            t_stat, p_val = stats.ttest_ind(brokers, non_brokers)
            
            emotion_name = var.replace("authored_emotion_", "").replace("_prob", "")
            
            if p_val < 0.05:
                broker_mean = brokers.mean()
                nonbroker_mean = non_brokers.mean()
                significant_emotions.append({
                    "emotion": emotion_name,
                    "broker_mean": broker_mean,
                    "nonbroker_mean": nonbroker_mean,
                    "difference": broker_mean - nonbroker_mean,
                    "p_value": p_val,
                    "t_stat": t_stat
                })
                print(f"{emotion_name}: Broker={broker_mean:.4f}, Non-Broker={nonbroker_mean:.4f}, diff={broker_mean-nonbroker_mean:.4f}, p={p_val:.4f} ***")
    
    return significant_emotions


def analyze_broker_vs_nonbroker_rhetorical(data):
    """
    Compare rhetorical strategies between brokers and non-brokers
    """
    print(f"\n{'='*80}")
    print("RHETORICAL: Broker vs Non-Broker")
    print(f"{'='*80}\n")
    
    rhetorical_vars = [
        "authored_rs_logical_reasoning_prob",
        "authored_rs_positive_self_construction_prob",
        "authored_rs_emotive_appeals_prob",
        "authored_rs_negative_prob",
        "authored_rs_entropy"
    ]
    
    significant_rhetorical = []
    
    for var in rhetorical_vars:
        if var not in data.columns:
            continue
        
        clean = data.dropna(subset=[var, "is_broker"]).copy()
        clean["is_broker"] = clean["is_broker"].astype(bool)
        
        brokers = clean[clean["is_broker"]][var]
        non_brokers = clean[~clean["is_broker"]][var]
        
        if len(brokers) > 1 and len(non_brokers) > 1:
            t_stat, p_val = stats.ttest_ind(brokers, non_brokers)
            
            strategy_name = var.replace("authored_rs_", "").replace("_prob", "")
            
            if p_val < 0.05:
                broker_mean = brokers.mean()
                nonbroker_mean = non_brokers.mean()
                significant_rhetorical.append({
                    "strategy": strategy_name,
                    "broker_mean": broker_mean,
                    "nonbroker_mean": nonbroker_mean,
                    "difference": broker_mean - nonbroker_mean,
                    "p_value": p_val
                })
                print(f"{strategy_name}: Broker={broker_mean:.4f}, Non-Broker={nonbroker_mean:.4f}, p={p_val:.4f} ***")
    
    return significant_rhetorical


def create_broker_vs_nonbroker_summary_heatmap(significant_emotions):
    """
    Create heatmap: Broker vs Non-Broker emotional differences
    """
    if not significant_emotions:
        print("[Skipped] No significant emotion differences")
        return
    
    sig_df = pd.DataFrame(significant_emotions)
    
    fig, ax = plt.subplots(figsize=(10, len(significant_emotions) * 0.5 + 1))
    
    # Prepare data for heatmap
    heatmap_data = sig_df.set_index("emotion")[["broker_mean", "nonbroker_mean"]]
    
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt='.3f',
        cmap="RdYlGn",
        center=0.3,
        cbar_kws={'label': 'Mean Emotion Probability'},
        linewidths=1,
        linecolor='white',
        ax=ax
    )
    
    ax.set_title("Significant Emotion Differences: Broker vs Non-Broker\n(p < 0.05)", 
                fontsize=13, fontweight='bold')
    ax.set_xlabel("User Type", fontsize=11, fontweight='bold')
    ax.set_ylabel("Emotion", fontsize=11, fontweight='bold')
    
    os.makedirs('output', exist_ok=True)
    plt.tight_layout()
    plt.savefig('output/figure_broker_vs_nonbroker_emotion_differences.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: output/figure_broker_vs_nonbroker_emotion_differences.png")


def create_comprehensive_comparison_table(data):
    """
    Create comprehensive table: Domain × Broker Status
    """
    comparison_data = []
    
    # Sentiment
    for var in ["authored_sentiment_avg", "received_sentiment_avg"]:
        clean = data.dropna(subset=[var, "is_broker"]).copy()
        clean["is_broker"] = clean["is_broker"].astype(bool)
        
        broker_mean = clean[clean["is_broker"]][var].mean()
        nonbroker_mean = clean[~clean["is_broker"]][var].mean()
        
        t_stat, p_val = stats.ttest_ind(
            clean[clean["is_broker"]][var],
            clean[~clean["is_broker"]][var]
        )
        
        comparison_data.append({
            "Domain": "Sentiment",
            "Outcome": var.replace("authored_", "").replace("_avg", ""),
            "Broker_Mean": broker_mean,
            "NonBroker_Mean": nonbroker_mean,
            "Difference": broker_mean - nonbroker_mean,
            "P_Value": p_val,
            "Significant": "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        })
    
    # Rhetorical
    for var in ["authored_rs_entropy", "received_rs_entropy"]:
        if var not in data.columns:
            continue
        
        clean = data.dropna(subset=[var, "is_broker"]).copy()
        clean["is_broker"] = clean["is_broker"].astype(bool)
        
        broker_mean = clean[clean["is_broker"]][var].mean()
        nonbroker_mean = clean[~clean["is_broker"]][var].mean()
        
        t_stat, p_val = stats.ttest_ind(
            clean[clean["is_broker"]][var],
            clean[~clean["is_broker"]][var]
        )
        
        comparison_data.append({
            "Domain": "Rhetorical",
            "Outcome": var.replace("authored_rs_", "").replace("received_rs_", ""),
            "Broker_Mean": broker_mean,
            "NonBroker_Mean": nonbroker_mean,
            "Difference": broker_mean - nonbroker_mean,
            "P_Value": p_val,
            "Significant": "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        })
    
    comp_df = pd.DataFrame(comparison_data)
    comp_df.to_csv('output/broker_vs_nonbroker_comparison_summary.csv', index=False)
    
    print("\n" + "="*80)
    print("BROKER vs NON-BROKER COMPARISON SUMMARY")
    print("="*80)
    print(comp_df.to_string(index=False))
    print("\n✓ Saved: output/broker_vs_nonbroker_comparison_summary.csv")
    
    return comp_df


def main():
    print("\n" + "="*80)
    print("BROKER vs NON-BROKER ANALYSIS")
    print("="*80)
    
    print("\nLoading data...")
    user_community = load_user_community()
    
    print("Preparing comparison data...")
    data = prepare_broker_comparison_data(user_community)
    
    # Broker/Non-broker distribution
    broker_count = data["is_broker"].sum()
    total_count = len(data)
    print(f"\nSample composition:")
    print(f"  Brokers: {broker_count:,} ({broker_count/total_count*100:.1f}%)")
    print(f"  Non-Brokers: {total_count - broker_count:,} ({(total_count-broker_count)/total_count*100:.1f}%)")
    
    # Run analyses
    analyze_broker_vs_nonbroker_sentiment(data)
    sig_emotions = analyze_broker_vs_nonbroker_emotion(data)
    analyze_broker_vs_nonbroker_rhetorical(data)
    
    # Create visualizations
    create_broker_vs_nonbroker_summary_heatmap(sig_emotions)
    create_comprehensive_comparison_table(data)
    
    print("\n" + "="*80)
    print("✓ Broker vs Non-Broker Analysis Complete")
    print("="*80)


if __name__ == "__main__":
    main()
