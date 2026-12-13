"""
Model G: Actor Type → Broker Type Analysis
Structure → Network role composition by actor type

Research Question:
Which actor types are more likely to become different types of brokers?

What is the relationship between:
- Actor type (activist, citizen, journalist, ngo, organization, politician, scientist)
- Broker type (community, actor, liaison, representative, itinerant, none)

Analysis includes:
1. Contingency tables: actor_type × broker_type distribution
2. Chi-square tests for association
3. Conditional probabilities: P(broker_type | actor_type)
4. Logistic / Multinomial regression
5. Network role specialization by actor type
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import os
from statsmodels.formula.api import logit, mnlogit
from statsmodels.genmod.generalized_estimating_equations import GEE

from utils import load_user_community, merge_broker_types_from_neo4j
from constant import *


def prepare_actor_broker_data(user_community):
  """
  Prepare data for actor_type → broker_type analysis.
  """
  data = user_community.copy()
  
  # Convert numeric columns
  data["n_authored_tweets"] = pd.to_numeric(
    data["n_authored_tweets"], errors="coerce"
  ).fillna(0)
  data["betweenness_score"] = pd.to_numeric(
    data["betweenness_score"], errors="coerce"
  ).fillna(0)
  data["cross_edges"] = pd.to_numeric(
    data["cross_edges"], errors="coerce"
  ).fillna(0)
  
  # Log transform activity
  data["log_activity"] = np.log1p(data["n_authored_tweets"])
  
  return data


def run_broker_regression(data, actor_type_col, broker_type_col="dom_broker_comm", controls=None):
  """
  Run logistic regression: is_broker ~ actor_type + controls
  With handling for perfect separation cases.
  """
  if controls is None:
    controls = ["log_activity"]
  
  # Convert to numeric
  data[actor_type_col] = pd.to_numeric(data[actor_type_col], errors="coerce")
  data["log_activity"] = pd.to_numeric(data["log_activity"], errors="coerce")
  data["betweenness_score"] = pd.to_numeric(data["betweenness_score"], errors="coerce")
  data["cross_edges"] = pd.to_numeric(data["cross_edges"], errors="coerce")
  
  # Drop missing
  clean_data = data.dropna(subset=[actor_type_col, broker_type_col, "log_activity", "betweenness_score", "cross_edges"]).copy()
  
  # Create dummies for all controls
  control_features = clean_data[controls + ["betweenness_score", "cross_edges"]].astype(float)
  control_features = control_features.fillna(0)
  
  X = pd.concat([
    clean_data[[actor_type_col]].astype(float),
    control_features
  ], axis=1)
  
  X = sm.add_constant(X)
  
  # Target: is_broker
  y_is_broker = (clean_data[broker_type_col].notna() & (clean_data[broker_type_col] != "None")).astype(int)
  
  try:
    import warnings
    with warnings.catch_warnings():
      warnings.filterwarnings("ignore", category=UserWarning)
      model_logit = sm.Logit(y_is_broker, X).fit(disp=0, maxiter=1000)
    return model_logit
  except Exception as e:
    print(f"  [Warning] Logistic regression failed: {str(e)[:80]}")
    print(f"  Likely cause: Perfect separation (all one class)")
    return None


def plot_actor_type_broker_count(
  data,
  actor_types,
  output_path="output/figure_actor_type_x_is_broker_count.png"
):
  """
  Plot count bar chart for actor_type x is_broker.
  x-axis: actor_type
  hue: is_broker (Broker / Non-broker)
  y-axis: count
  """
  try:
    import seaborn as sns
    import matplotlib.pyplot as plt
  except Exception as exc:
    print(f"[Plot skipped] seaborn/matplotlib not available: {exc}")
    return

  rows = []
  for actor_type in actor_types:
    if actor_type in data.columns:
      subset = data[data[actor_type] == 1][["is_broker"]].copy()
      if subset.empty:
        continue
      subset["actor_type"] = actor_type.replace("actor_", "")
      subset["broker_flag"] = subset["is_broker"].map({True: "Broker", False: "Non-broker"}).fillna("Non-broker")
      rows.append(subset[["actor_type", "broker_flag"]])

  if not rows:
    print("[Plot skipped] no actor_type rows found")
    return

  long_df = pd.concat(rows, axis=0)
  count_df = (
    long_df.groupby(["actor_type", "broker_flag"]) 
    .size()
    .reset_index(name="count")
  )

  actor_order = (
    count_df.groupby("actor_type")["count"]
    .sum()
    .sort_values(ascending=False)
    .index
    .tolist()
  )

  os.makedirs(os.path.dirname(output_path), exist_ok=True)
  broker_counts = count_df[count_df["broker_flag"] == "Broker"]["count"]
  nonbroker_counts = count_df[count_df["broker_flag"] == "Non-broker"]["count"]

  use_broken_axis = (
    len(broker_counts) > 0 and
    len(nonbroker_counts) > 0 and
    nonbroker_counts.min() > broker_counts.max() * 2
  )

  if use_broken_axis:
    fig, (ax_top, ax_bottom) = plt.subplots(
      2, 1,
      sharex=True,
      figsize=(12, 6),
      gridspec_kw={"height_ratios": [2, 1], "hspace": 0.05}
    )

    sns.barplot(
      data=count_df,
      x="actor_type",
      y="count",
      hue="broker_flag",
      order=actor_order,
      ax=ax_top
    )
    sns.barplot(
      data=count_df,
      x="actor_type",
      y="count",
      hue="broker_flag",
      order=actor_order,
      ax=ax_bottom
    )

    lower_max = broker_counts.max() * 1.25
    upper_min = nonbroker_counts.min() * 0.9
    upper_max = count_df["count"].max() * 1.05

    ax_bottom.set_ylim(0, lower_max)
    ax_top.set_ylim(upper_min, upper_max)

    ax_top.spines["bottom"].set_visible(False)
    ax_bottom.spines["top"].set_visible(False)
    ax_top.tick_params(labeltop=False)

    d = 0.5
    kwargs = dict(marker=[(-1, -d), (1, d)], markersize=10, linestyle="none", color="k", mec="k", mew=1, clip_on=False)
    ax_top.plot([0, 1], [0, 0], transform=ax_top.transAxes, **kwargs)
    ax_bottom.plot([0, 1], [1, 1], transform=ax_bottom.transAxes, **kwargs)

    if ax_bottom.legend_ is not None:
      ax_bottom.legend_.remove()
    if ax_top.legend_ is not None:
      ax_top.legend_.set_title("")

    ax_top.set_title("Actor Type x Is Broker (Count, Broken Y-axis)")
    ax_top.set_ylabel("count")
    ax_bottom.set_xlabel("actor_type")
    ax_bottom.set_ylabel("count")
    ax_bottom.tick_params(axis="x", rotation=25)
    plt.tight_layout()
  else:
    plt.figure(figsize=(12, 5))
    sns.barplot(
      data=count_df,
      x="actor_type",
      y="count",
      hue="broker_flag",
      order=actor_order
    )
    plt.title("Actor Type x Is Broker (Count)")
    plt.xlabel("actor_type")
    plt.ylabel("count")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

  plt.savefig(output_path, dpi=200)
  plt.close()
  print(f"Figure saved: {output_path}")


def export_chisquare_summary(
  data,
  actor_types,
  output_dir="output"
):
  """
  Export chi-square test results for actor_type vs broker_type.
  Includes: chi2, p-value, DOF, Cramér's V (effect size).
  """
  os.makedirs(output_dir, exist_ok=True)
  
  rows = []
  for actor_type in actor_types:
    if actor_type not in data.columns:
      continue

    contingency = pd.crosstab(
      (data[actor_type] == 1),
      data["dom_broker_comm"],
      margins=False
    )

    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

    n = contingency.sum().sum()
    min_dim = min(contingency.shape[0] - 1, contingency.shape[1] - 1)
    cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0

    sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"

    rows.append({
      "actor_type": actor_type.replace("actor_", ""),
      "chi2": chi2,
      "dof": dof,
      "p_value": p_value,
      "significance": sig,
      "cramers_v": cramers_v,
      "n": n,
    })

  chisq_df = pd.DataFrame(rows).sort_values("chi2", ascending=False).reset_index(drop=True)
  csv_path = os.path.join(output_dir, "chisquare_actor_x_broker_summary.csv")
  chisq_df.to_csv(csv_path, index=False)
  print(f"\nChi-square summary table:")
  print(chisq_df.round(4).to_string(index=False))
  print(f"CSV saved: {csv_path}")

  return chisq_df


def plot_chisquare_heatmap(
  data,
  actor_types,
  output_path="output/figure_chisquare_standardized_residuals_heatmap.png"
):
  """
  Plot standardized residuals heatmap for contingency table.
  Shows which actor-broker combinations are over/under-represented.
  """
  try:
    import seaborn as sns
    import matplotlib.pyplot as plt
  except Exception as exc:
    print(f"[Plot skipped] seaborn/matplotlib not available: {exc}")
    return

  os.makedirs(os.path.dirname(output_path), exist_ok=True)

  rows = []
  for actor_type in actor_types:
    if actor_type not in data.columns:
      continue

    contingency = pd.crosstab(
      (data[actor_type] == 1),
      data["dom_broker_comm"],
      margins=False
    )

    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

    standardized_residuals = (contingency - expected) / np.sqrt(expected)
    standardized_residuals = standardized_residuals.iloc[1, :]
    standardized_residuals.name = actor_type.replace("actor_", "")
    rows.append(standardized_residuals)

  if not rows:
    print("[Plot skipped] no contingency data found")
    return

  residuals_df = pd.DataFrame(rows).fillna(0)

  plt.figure(figsize=(10, max(4, len(actor_types) * 0.5)))
  sns.heatmap(
    residuals_df,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    cbar_kws={"label": "Standardized Residuals"}
  )
  plt.title("Actor Type x Broker Type: Standardized Residuals Heatmap\n(Red=Over-represented, Blue=Under-represented)")
  plt.xlabel("broker_type")
  plt.ylabel("actor_type")
  plt.xticks(rotation=25, ha="right")
  plt.tight_layout()
  plt.savefig(output_path, dpi=200)
  plt.close()
  print(f"Chi-square heatmap saved: {output_path}")


def analyze_actor_type_outcome_associations(
  data,
  actor_types,
  output_dir="output"
):
  """
  Analyze associations between actor_types and 5 outcome categories:
  emotion, sentiment, rhetorical, topic, visual.
  
  For each outcome, performs regression with actor_type indicators +
  standard controls, then produces summary tables and visualizations.
  """
  try:
    import seaborn as sns
    import matplotlib.pyplot as plt
    from matplotlib import pyplot
  except Exception as exc:
    print(f"[Analysis skipped] matplotlib not available: {exc}")
    return
  
  os.makedirs(output_dir, exist_ok=True)
  
  # Define outcome groups
  outcome_groups = {
    "emotion": [col for col in data.columns if "emotion" in col.lower() and "prob" in col],
    "sentiment": [col for col in data.columns if "sentiment" in col.lower()],
    "rhetorical": [col for col in data.columns if "rhetorical" in col.lower()],
    "topic": [col for col in data.columns if "topic" in col.lower() and "prob" in col],
    "visual": [col for col in data.columns if col.startswith("authored_vt") or col.startswith("received_vt") or col.startswith("authored_vc") or col.startswith("received_vc")]
  }
  
  # Summary results
  summary_rows = []
  
  # For each analysis type...
  for analysis_type, outcome_list in outcome_groups.items():
    if not outcome_list:
      print(f"[{analysis_type}] No outcome columns found")
      continue
    
    print(f"\n{'='*80}")
    print(f"Analyzing {analysis_type.upper()}: {len(outcome_list)} outcomes")
    print(f"{'='*80}")
    
    analysis_results = []
    
    # For each outcome in this group...
    for outcome in outcome_list:
      if outcome not in data.columns:
        continue
      
      # Clean outcome variable
      clean_data = data[actor_types + [outcome, "log_activity", "betweenness_score", "cross_edges"]].dropna()
      
      if len(clean_data) < 100:
        continue
      
      # Prepare features: actor type indicators + controls
      X = clean_data[actor_types + ["log_activity", "betweenness_score", "cross_edges"]].copy()
      X = X.astype(float)
      X = sm.add_constant(X)
      
      y = clean_data[outcome].astype(float)
      
      # Run OLS regression
      try:
        model = sm.OLS(y, X).fit(cov_type="HC3")
        
        # Extract results for actor_type terms only
        for actor_type in actor_types:
          if actor_type in model.pvalues.index:
            p_val = model.pvalues[actor_type]
            coef = model.params[actor_type]
            is_sig = p_val < 0.05
            
            summary_rows.append({
              "analysis_type": analysis_type,
              "outcome": outcome,
              "actor_type": actor_type.replace("actor_", ""),
              "coefficient": coef,
              "p_value": p_val,
              "significant": 1 if is_sig else 0,
              "significance": "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
            })
            
            analysis_results.append({
              "outcome": outcome,
              "actor_type": actor_type.replace("actor_", ""),
              "p_value": p_val,
              "significant": is_sig
            })
      except Exception as e:
        pass
    
    if analysis_results:
      print(f"  ✓ Analyzed {len(set(o['outcome'] for o in analysis_results))} outcomes")
      n_sig = sum(1 for r in analysis_results if r["significant"])
      print(f"  ✓ Found {n_sig} significant actor_type effects (p<0.05)")
  
  # Save summary
  if summary_rows:
    summary_df = pd.DataFrame(summary_rows)
    
    # Create pivot tables for visualization
    for analysis_type in outcome_groups.keys():
      analysis_data = summary_df[summary_df["analysis_type"] == analysis_type]
      
      if analysis_data.empty:
        continue
      
      # Pivot: actor_type × outcome, values = significance (1/0)
      pivot_sig = analysis_data.pivot_table(
        index="actor_type",
        columns="outcome",
        values="significant",
        aggfunc="max"
      ).fillna(0).astype(int)
      
      if pivot_sig.empty or pivot_sig.shape[0] < 2:
        continue
      
      # Create heatmap
      fig, ax = plt.subplots(figsize=(14, 4))
      
      sns.heatmap(
        pivot_sig,
        annot=True,
        fmt="d",
        cmap="RdYlGn_r",
        cbar_kws={"label": "Significant (p<0.05)"},
        vmin=0,
        vmax=1,
        ax=ax,
        linewidths=0.5,
        linecolor="gray",
        cbar=True
      )
      
      ax.set_title(f"Actor Type × {analysis_type.upper()} Outcomes: Significance (p<0.05)")
      ax.set_xlabel("Outcome Variable")
      ax.set_ylabel("Actor Type")
      plt.xticks(rotation=45, ha="right", fontsize=8)
      plt.tight_layout()
      
      fig_path = os.path.join(output_dir, f"figure_actor_type_x_{analysis_type}_significance.png")
      plt.savefig(fig_path, dpi=200)
      plt.close()
      
      print(f"Saved: {fig_path}")
    
    # Overall summary heatmap: actor_type × analysis_type (% significant)
    overall_summary = summary_df.groupby(["actor_type", "analysis_type"])["significant"].apply(lambda x: 100 * x.mean()).reset_index()
    overall_pivot = overall_summary.pivot(index="actor_type", columns="analysis_type", values="significant").fillna(0)
    
    if not overall_pivot.empty:
      fig, ax = plt.subplots(figsize=(10, 6))
      
      sns.heatmap(
        overall_pivot,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        cbar_kws={"label": "% Significant Outcomes"},
        vmin=0,
        vmax=100,
        ax=ax,
        linewidths=1,
        linecolor="white"
      )
      
      ax.set_title("Actor Type Association with Analysis Outcomes\n(% of outcomes with p<0.05)")
      ax.set_xlabel("Analysis Type")
      ax.set_ylabel("Actor Type")
      plt.tight_layout()
      
      fig_path = os.path.join(output_dir, "figure_actor_type_analysis_overview.png")
      plt.savefig(fig_path, dpi=200)
      plt.close()
      
      print(f"Saved: {fig_path}")
    
    # Save full results CSV
    csv_path = os.path.join(output_dir, "actor_type_outcome_associations.csv")
    summary_df.to_csv(csv_path, index=False)
    
    print(f"\nSummary saved to: {csv_path}")
    
    # Print summary table
    print(f"\nActor Type × Outcome Associations Summary:")
    summary_pivot = summary_df.pivot_table(
      index="actor_type",
      columns="analysis_type",
      values="significant",
      aggfunc="sum"
    ).fillna(0).astype(int)
    print(summary_pivot)


def create_significance_comparison_visualizations(
  summary_csv_path="output/actor_type_outcome_associations.csv",
  output_dir="output"
):
  """
  Create comprehensive visualizations showing:
  1. Significant vs Non-significant outcomes by actor_type and analysis
  2. Effect size distribution across actor types
  3. Multi-level significance breakdown (*** vs ** vs *)
  """
  try:
    import seaborn as sns
    import matplotlib.pyplot as plt
  except Exception as exc:
    print(f"[Visualization skipped] matplotlib not available: {exc}")
    return

  if not os.path.exists(summary_csv_path):
    print(f"[Skip significance comparison] {summary_csv_path} not found")
    return

  # Load results
  results_df = pd.read_csv(summary_csv_path)
  
  os.makedirs(output_dir, exist_ok=True)
  
  # ========== FIG 1: STACKED BAR - SIGNIFICANCE LEVELS ==========
  print("\n[Visualization 1] Creating significance level breakdown by actor type...")
  
  # Create breakdown by significance level
  sig_breakdown = results_df.copy()
  sig_breakdown["sig_level"] = sig_breakdown["significance"].map({
    "***": "p<0.001",
    "**": "0.001≤p<0.01",
    "*": "0.01≤p<0.05",
    "ns": "p≥0.05"
  })
  
  sig_counts = sig_breakdown.groupby(["actor_type", "sig_level"]).size().unstack(fill_value=0)
  
  # Ensure all columns exist
  for col in ["p<0.001", "0.001≤p<0.01", "0.01≤p<0.05", "p≥0.05"]:
    if col not in sig_counts.columns:
      sig_counts[col] = 0
  
  fig, ax = plt.subplots(figsize=(12, 6))
  
  sig_counts[["p<0.001", "0.001≤p<0.01", "0.01≤p<0.05", "p≥0.05"]].plot(
    kind="bar",
    stacked=True,
    ax=ax,
    color=["#d62728", "#ff7f0e", "#2ca02c", "#7f7f7f"]
  )
  
  ax.set_title("Significance Level Distribution by Actor Type\n(Across All 5 Analyses)", fontsize=14, fontweight="bold")
  ax.set_xlabel("Actor Type", fontsize=12)
  ax.set_ylabel("Number of Outcomes", fontsize=12)
  ax.legend(title="P-value Range", bbox_to_anchor=(1.05, 1), loc="upper left")
  plt.xticks(rotation=45, ha="right")
  plt.tight_layout()
  
  fig_path = os.path.join(output_dir, "figure_significance_levels_breakdown.png")
  plt.savefig(fig_path, dpi=200)
  plt.close()
  print(f"Saved: {fig_path}")
  
  # ========== FIG 2: HEATMAP - SIGNIFICANCE % BY ANALYSIS TYPE ==========
  print("[Visualization 2] Creating significance percentage heatmap...")
  
  # Calculate % significant (p<0.05) by actor_type and analysis_type
  sig_by_analysis = results_df.groupby(["actor_type", "analysis_type"])["significant"].apply(
    lambda x: 100 * x.sum() / len(x) if len(x) > 0 else 0
  ).reset_index()
  
  pivot_analysis = sig_by_analysis.pivot(
    index="actor_type",
    columns="analysis_type",
    values="significant"
  ).fillna(0)
  
  fig, ax = plt.subplots(figsize=(10, 6))
  
  sns.heatmap(
    pivot_analysis,
    annot=True,
    fmt=".1f",
    cmap="RdYlGn",
    vmin=0,
    vmax=100,
    cbar_kws={"label": "% Significant (p<0.05)"},
    linewidths=1,
    linecolor="white",
    ax=ax
  )
  
  ax.set_title("Percentage of Significant Outcomes\nby Actor Type and Analysis Type", fontsize=14, fontweight="bold")
  ax.set_xlabel("Analysis Type", fontsize=12)
  ax.set_ylabel("Actor Type", fontsize=12)
  plt.tight_layout()
  
  fig_path = os.path.join(output_dir, "figure_significance_percentage_heatmap.png")
  plt.savefig(fig_path, dpi=200)
  plt.close()
  print(f"Saved: {fig_path}")
  
  # ========== FIG 3: BOX PLOT - COEFFICIENT DISTRIBUTION ==========
  print("[Visualization 3] Creating coefficient distribution boxplot...")
  
  # Only plot for significant results
  sig_results = results_df[results_df["significant"] == 1].copy()
  
  if not sig_results.empty:
    fig, ax = plt.subplots(figsize=(14, 6))
    
    sns.boxplot(
      data=sig_results,
      x="actor_type",
      y="coefficient",
      hue="analysis_type",
      ax=ax,
      palette="Set2"
    )
    
    ax.set_title("Distribution of Coefficients (Significant Results Only, p<0.05)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Actor Type", fontsize=12)
    ax.set_ylabel("Coefficient Value", fontsize=12)
    ax.axhline(y=0, color="red", linestyle="--", alpha=0.5, label="Zero")
    plt.xticks(rotation=45, ha="right")
    plt.legend(title="Analysis Type", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    
    fig_path = os.path.join(output_dir, "figure_coefficient_distribution.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"Saved: {fig_path}")
  
  # ========== FIG 4: FACETED GRID - BY ANALYSIS TYPE ==========
  print("[Visualization 4] Creating faceted significance grid...")
  
  analysis_types = results_df["analysis_type"].unique()
  n_analyses = len(analysis_types)
  
  fig, axes = plt.subplots(2, 3, figsize=(16, 10))
  axes = axes.flatten()
  
  for idx, analysis in enumerate(sorted(analysis_types)):
    ax = axes[idx]
    analysis_data = results_df[results_df["analysis_type"] == analysis]
    
    # Count sig vs non-sig by actor type
    counts = analysis_data.groupby(["actor_type", "significant"]).size().unstack(fill_value=0)
    
    if 0 not in counts.columns:
      counts[0] = 0
    if 1 not in counts.columns:
      counts[1] = 0
    
    counts_plot = counts[[1, 0]]  # Significant first, then not significant
    
    counts_plot.plot(
      kind="barh",
      stacked=True,
      ax=ax,
      color=["#2ca02c", "#d3d3d3"],
      legend=False
    )
    
    ax.set_title(f"{analysis.upper()}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Count", fontsize=10)
    ax.set_ylabel("")
  
  # Remove extra subplots
  for idx in range(n_analyses, len(axes)):
    fig.delaxes(axes[idx])
  
  # Add overall legend
  handles = [
    plt.Rectangle((0, 0), 1, 1, fc="#2ca02c", label="Significant (p<0.05)"),
    plt.Rectangle((0, 0), 1, 1, fc="#d3d3d3", label="Not Significant (p≥0.05)")
  ]
  fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=11, bbox_to_anchor=(0.5, -0.02))
  
  fig.suptitle("Significant vs Non-Significant Outcomes by Actor Type and Analysis Type", fontsize=14, fontweight="bold")
  plt.tight_layout(rect=[0, 0.03, 1, 0.96])
  
  fig_path = os.path.join(output_dir, "figure_significance_breakdown_faceted.png")
  plt.savefig(fig_path, dpi=200, bbox_inches="tight")
  plt.close()
  print(f"Saved: {fig_path}")
  
  # ========== FIG 5: ROW CHART - SUMMARY COUNTS ==========
  print("[Visualization 5] Creating summary count chart...")
  
  total_by_actor = results_df.groupby("actor_type").size().reset_index(name="total")
  sig_by_actor = results_df[results_df["significant"] == 1].groupby("actor_type").size().reset_index(name="significant_count")
  
  summary_counts = total_by_actor.merge(sig_by_actor, on="actor_type", how="left").fillna(0)
  summary_counts["non_significant_count"] = summary_counts["total"] - summary_counts["significant_count"]
  summary_counts["pct_significant"] = 100 * summary_counts["significant_count"] / summary_counts["total"]
  
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
  
  # Left: Stacked bar
  summary_counts[["significant_count", "non_significant_count"]].set_index(summary_counts["actor_type"]).plot(
    kind="barh",
    stacked=True,
    ax=ax1,
    color=["#2ca02c", "#d3d3d3"]
  )
  ax1.set_title("Total Outcomes: Significant vs Non-Significant", fontsize=12, fontweight="bold")
  ax1.set_xlabel("Count")
  ax1.set_ylabel("")
  ax1.legend(["Significant (p<0.05)", "Not Significant (p≥0.05)"], loc="lower right")
  
  # Right: Percentage
  summary_counts_sorted = summary_counts.sort_values("pct_significant", ascending=True)
  ax2.barh(summary_counts_sorted["actor_type"], summary_counts_sorted["pct_significant"], color="#ff7f0e")
  ax2.set_title("Percentage of Significant Outcomes", fontsize=12, fontweight="bold")
  ax2.set_xlabel("% Significant")
  ax2.set_xlim(0, 100)
  
  # Add percentage labels
  for idx, (actor, pct) in enumerate(zip(summary_counts_sorted["actor_type"], summary_counts_sorted["pct_significant"])):
    ax2.text(pct + 1, idx, f"{pct:.1f}%", va="center")
  
  plt.tight_layout()
  
  fig_path = os.path.join(output_dir, "figure_significance_summary_counts.png")
  plt.savefig(fig_path, dpi=200)
  plt.close()
  print(f"Saved: {fig_path}")
  
  # ========== PRINT SUMMARY TABLE ==========
  print("\n" + "="*80)
  print("SIGNIFICANCE SUMMARY TABLE")
  print("="*80)
  print(summary_counts[["actor_type", "total", "significant_count", "pct_significant"]].to_string(index=False))
  print("="*80)


def main():
  import warnings
  # Suppress PerfectSeparationWarning from statsmodels
  warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")
  
  print("Loading data...")
  user_community = load_user_community()
  
  print("Merging broker types from Neo4j...")
  user_community = merge_broker_types_from_neo4j(user_community)
  
  print("Preparing actor-broker data...")
  data = prepare_actor_broker_data(user_community)
  
  print(f"Total users: {len(data)}")
  print(f"Brokers: {(data['is_broker'] == True).sum()}")
  
  actor_types = ["actor_activist", "actor_citizen", "actor_journalist", "actor_ngo", 
                 "actor_organization", "actor_politician", "actor_scientist/academic"]
  
  broker_types = data["dom_broker_comm"].unique()
  broker_types = [bt for bt in broker_types if pd.notna(bt)]
  
  print(f"\nActor Types ({len(actor_types)}):")
  for actor_type in actor_types:
    if actor_type in data.columns:
      count = (data[actor_type] == 1).sum()
      pct = 100 * count / len(data)
      print(f"  {actor_type}: {count} ({pct:.1f}%)")
  
  print(f"\nBroker Types ({len(broker_types)}):")
  for broker_type in broker_types:
    count = (data["dom_broker_comm"] == broker_type).sum()
    pct = 100 * count / len(data)
    print(f"  {broker_type}: {count} ({pct:.1f}%)")
  
  
  # ========== PART 1: CONTINGENCY TABLE ==========
  print(f"\n\n{'#'*80}")
  print("# PART 1: CONTINGENCY TABLE - ACTOR TYPE × BROKER TYPE")
  print(f"{'#'*80}\n")
  
  # Create binary indicators for each actor type
  actor_binary = {}
  for actor_type in actor_types:
    if actor_type in data.columns:
      actor_binary[actor_type.replace("actor_", "")] = (data[actor_type] == 1).astype(int)
  
  actor_df = pd.DataFrame(actor_binary)
  
  # Create multiindex with broker_type
  contingency_data = pd.concat([actor_df, data["dom_broker_comm"]], axis=1)
  
  # Contingency table for each broker type
  for broker_type in broker_types:
    broker_subset = contingency_data[contingency_data["dom_broker_comm"] == broker_type]
    
    if len(broker_subset) > 0:
      print(f"\n{'='*80}")
      print(f"Broker Type: {broker_type}")
      print(f"Count: {len(broker_subset)}")
      print(f"{'='*80}\n")
      
      actor_counts = {}
      for col in actor_df.columns:
        count = broker_subset[col].sum()
        pct = 100 * count / len(broker_subset) if len(broker_subset) > 0 else 0
        actor_counts[col] = {"count": count, "percentage": pct}
      
      result_df = pd.DataFrame(actor_counts).T
      print(result_df.to_string())


  # ========== PART 1B: PIVOT TABLE ==========
  print(f"\n\n{'#'*80}")
  print("# PART 1B: PIVOT TABLE - ACTOR TYPE × BROKER TYPE")
  print(f"{'#'*80}\n")

  # Build a long-form table for pivot summary
  pivot_source = data[["dom_broker_comm"] + actor_types].copy()
  pivot_long = pivot_source.melt(
    id_vars=["dom_broker_comm"],
    value_vars=actor_types,
    var_name="actor_type",
    value_name="is_actor"
  )
  pivot_long = pivot_long[pivot_long["is_actor"] == 1]
  pivot_long["actor_type"] = pivot_long["actor_type"].str.replace("actor_", "", regex=False)

  pivot_counts = pd.pivot_table(
    pivot_long,
    index="actor_type",
    columns="dom_broker_comm",
    values="is_actor",
    aggfunc="count",
    fill_value=0
  )
  print("Counts (actor_type x broker_type):")
  print(pivot_counts.to_string())

  pivot_pct = pivot_counts.div(pivot_counts.sum(axis=1), axis=0) * 100
  print("\nRow % (distribution of broker types within each actor type):")
  print(pivot_pct.round(2).to_string())
  
  
  # ========== PART 2: CHI-SQUARE TESTS ==========
  print(f"\n\n{'#'*80}")
  print("# PART 2: CHI-SQUARE TESTS - ASSOCIATION BETWEEN ACTOR TYPE & BROKER TYPE")
  print(f"{'#'*80}\n")
  
  for actor_type in actor_types:
    if actor_type in data.columns:
      contingency = pd.crosstab(
        (data[actor_type] == 1),
        data["dom_broker_comm"],
        margins=False
      )
      
      chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
      
      actor_name = actor_type.replace("actor_", "")
      print(f"\n{actor_name.upper()}")
      print(f"{'='*80}")
      print(f"Chi-square: {chi2:.4f}")
      print(f"P-value: {p_value:.4f}")
      print(f"DOF: {dof}")
      print(f"Significant: {'Yes***' if p_value < 0.001 else 'Yes**' if p_value < 0.01 else 'Yes*' if p_value < 0.05 else 'No'}")
      
      print(f"\nContingency Table:")
      print(contingency)
  
  
  # ========== PART 3: CONDITIONAL PROBABILITIES ==========
  print(f"\n\n{'#'*80}")
  print("# PART 3: CONDITIONAL PROBABILITIES P(BROKER TYPE | ACTOR TYPE)")
  print(f"{'#'*80}\n")
  print("For each actor type, what % become each broker type?\n")
  
  for actor_type in actor_types:
    if actor_type in data.columns:
      actor_subset = data[data[actor_type] == 1]
      n_total = len(actor_subset)
      
      actor_name = actor_type.replace("actor_", "").upper()
      print(f"\n{actor_name} (N={n_total})")
      print(f"{'='*80}")
      
      broker_dist = actor_subset["dom_broker_comm"].value_counts()
      for broker_type, count in broker_dist.items():
        pct = 100 * count / n_total
        print(f"  {broker_type}: {count:4d} ({pct:6.2f}%)")
  
  
  # ========== PART 5: LOGISTIC REGRESSION ==========
  print(f"\n\n{'#'*80}")
  print("# PART 5: LOGISTIC REGRESSION - BROKER LIKELIHOOD BY ACTOR TYPE")
  print(f"{'#'*80}\n")
  print("Model: Is Broker ~ Actor Type + Log Activity + Network Position\n")
  
  for actor_type in actor_types:
    if actor_type in data.columns:
      actor_name = actor_type.replace("actor_", "").upper()
      print(f"\n{actor_name}")
      print(f"{'='*80}")
      
      # Show descriptive stats first
      actor_subset = data[data[actor_type] == 1]
      n_broker = (actor_subset["dom_broker_comm"].notna() & (actor_subset["dom_broker_comm"] != "None")).sum()
      n_total = len(actor_subset)
      
      print(f"Total people with this actor type: {n_total}")
      print(f"Brokers: {n_broker} ({100*n_broker/n_total:.1f}%)")
      print(f"Non-brokers: {n_total - n_broker} ({100*(n_total-n_broker)/n_total:.1f}%)")
      
      # Try logistic regression
      if n_broker > 0 and (n_total - n_broker) > 0:
        # Only try if there's variance in outcome
        model = run_broker_regression(data, actor_type, "dom_broker_comm")
        if model is not None:
          print(f"\nLogistic Regression Result:")
          print(model.summary())
        else:
          print(f"[Skipped logistic regression due to perfect separation or other issue]")
      else:
        reason = "all brokers" if n_broker == n_total else "no brokers"
        print(f"[Skipped logistic regression: {reason} - no variance in outcome]")

  # ========== FIGURE: ACTOR TYPE x IS_BROKER ==========
  plot_actor_type_broker_count(
    data,
    actor_types,
    output_path="output/figure_actor_type_x_is_broker_count.png"
  )

  # ========== CHI-SQUARE SUMMARY & HEATMAP ==========
  print(f"\n\n{'#'*80}")
  print("# CHI-SQUARE SUMMARY & VISUALIZATION")
  print(f"{'#'*80}")
  export_chisquare_summary(data, actor_types, output_dir="output")
  plot_chisquare_heatmap(data, actor_types, output_path="output/figure_chisquare_standardized_residuals_heatmap.png")

  # ========== ACTOR TYPE × OUTCOME ASSOCIATIONS ==========
  print(f"\n\n{'#'*80}")
  print("# ACTOR TYPE × OUTCOME ASSOCIATIONS (5 ANALYSES)")
  print(f"{'#'*80}")
  analyze_actor_type_outcome_associations(
    data,
    actor_types,
    output_dir="output"
  )

  # ========== SIGNIFICANCE COMPARISON VISUALIZATIONS ==========
  print(f"\n\n{'#'*80}")
  print("# SIGNIFICANCE COMPARISON VISUALIZATIONS")
  print(f"{'#'*80}")
  create_significance_comparison_visualizations(
    summary_csv_path="output/actor_type_outcome_associations.csv",
    output_dir="output"
  )


if __name__ == "__main__":
  main()
