import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from utils import load_user_community, merge_broker_types_from_neo4j

BROKER_COL = "dom_broker_comm"
CONTROL_COLS = ["log_activity", "betweenness_score", "cross_edges"]

AUTHORED_EMOTION_VARS = [
  "authored_emotion_anger_prob",
  "authored_emotion_anticipation_prob",
  "authored_emotion_disgust_prob",
  "authored_emotion_entropy",
  "authored_emotion_fear_prob",
  "authored_emotion_joy_prob",
  "authored_emotion_love_prob",
  "authored_emotion_optimism_prob",
  "authored_emotion_pessimism_prob",
  "authored_emotion_sadness_prob",
  "authored_emotion_surprise_prob",
  "authored_emotion_trust_prob",
]

RECEIVED_EMOTION_VARS = [
  "received_emotion_anger_prob",
  "received_emotion_anticipation_prob",
  "received_emotion_disgust_prob",
  "received_emotion_entropy",
  "received_emotion_fear_prob",
  "received_emotion_joy_prob",
  "received_emotion_love_prob",
  "received_emotion_optimism_prob",
  "received_emotion_pessimism_prob",
  "received_emotion_sadness_prob",
  "received_emotion_surprise_prob",
  "received_emotion_trust_prob",
]

AUTHORED_VT_VARS = [
  "authored_vt_poster_or_event_prob",
  "authored_vt_photo_prob",
  "authored_vt_text_prob",
  "authored_vt_illustration_prob",
  "authored_vt_data_visualization_prob",
  "authored_vt_meme_prob",
  "authored_vt_collage_prob",
  "authored_vt_other_prob",
]

RECEIVED_VT_VARS = [
  "received_vt_poster_or_event_prob",
  "received_vt_photo_prob",
  "received_vt_text_prob",
  "received_vt_illustration_prob",
  "received_vt_data_visualization_prob",
  "received_vt_meme_prob",
  "received_vt_collage_prob",
  "received_vt_other_prob",
]

AUTHORED_VC_VARS = [
  "authored_vc_covid_and_general_health_prob",
  "authored_vc_other_extreme_prob",
  "authored_vc_wildfires_prob",
  "authored_vc_melting_ice_prob",
  "authored_vc_econ_consq_prob",
  "authored_vc_biod_loss_prob",
  "authored_vc_rising_temp_prob",
  "authored_vc_drought_prob",
  "authored_vc_others_prob",
  "authored_vc_sea_level_rise_prob",
  "authored_vc_floods_prob",
  "authored_vc_human_rights_prob",
]

RECEIVED_VC_VARS = [
  "received_vc_covid_and_general_health_prob",
  "received_vc_other_extreme_prob",
  "received_vc_wildfires_prob",
  "received_vc_melting_ice_prob",
  "received_vc_econ_consq_prob",
  "received_vc_biod_loss_prob",
  "received_vc_rising_temp_prob",
  "received_vc_drought_prob",
  "received_vc_others_prob",
  "received_vc_sea_level_rise_prob",
  "received_vc_floods_prob",
  "received_vc_human_rights_prob",
]

AUTHORED_RHETORICAL_VARS = [
  "authored_rs_logical_reasoning_prob",
  "authored_rs_positive_self_construction_prob",
  "authored_rs_emotive_appeals_prob",
  "authored_rs_negative_prob",
]

RECEIVED_RHETORICAL_VARS = [
  "received_rs_logical_reasoning_prob",
  "received_rs_positive_self_construction_prob",
  "received_rs_emotive_appeals_prob",
  "received_rs_negative_prob",
]

AUTHORED_TOPIC_VARS = [
  "authored_topic_climate_policy_and_legislation_prob",
  "authored_topic_international_summits_and_agreements_prob",
  "authored_topic_military_implications_prob",
  "authored_topic_carbon_pricing_and_economics_prob",
  "authored_topic_corporate_sustainability_and_green_business_prob",
  "authored_topic_forestry_and_tree_planting_prob",
  "authored_topic_green_building_and_urban_planning_prob",
  "authored_topic_local_and_community_resilience_prob",
  "authored_topic_philanthropy_and_funding_prob",
  "authored_topic_renewable_energy_transition_prob",
  "authored_topic_risk_management_prob",
  "authored_topic_sustainable_agriculture_and_food_security_prob",
  "authored_topic_climate_activism_and_protests_prob",
  "authored_topic_climate_justice_and_human_rights_prob",
  "authored_topic_events_and_panels_prob",
  "authored_topic_individual_action_and_lifestyle_prob",
  "authored_topic_migration_and_displacement_prob",
  "authored_topic_public_discourse_and_media_coverage_prob",
  "authored_topic_womens_leadership_prob",
  "authored_topic_climate_denialism_and_misinformation_prob",
  "authored_topic_climate_education_and_literacy_prob",
  "authored_topic_historical_and_regional_records_prob",
  "authored_topic_science_and_research_data_prob",
  "authored_topic_space_and_planetary_analogies_prob",
  "authored_topic_arctic_and_polar_changes_prob",
  "authored_topic_biodiversity_and_ecosystem_loss_prob",
  "authored_topic_extreme_heat_and_temperature_trends_prob",
  "authored_topic_glaciers_and_sea_level_rise_prob",
  "authored_topic_human_health_impacts_prob",
  "authored_topic_mental_health_and_climate_anxiety_prob",
  "authored_topic_ocean_health_and_marine_life_prob",
  "authored_topic_pollution_prob",
  "authored_topic_storms_cyclones_and_hurricanes_prob",
  "authored_topic_water_scarcity_and_drought_prob",
  "authored_topic_outliers/noise_prob",
]

RECEIVED_TOPIC_VARS = [
  "received_topic_climate_policy_and_legislation_prob",
  "received_topic_international_summits_and_agreements_prob",
  "received_topic_military_implications_prob",
  "received_topic_carbon_pricing_and_economics_prob",
  "received_topic_corporate_sustainability_and_green_business_prob",
  "received_topic_forestry_and_tree_planting_prob",
  "received_topic_green_building_and_urban_planning_prob",
  "received_topic_local_and_community_resilience_prob",
  "received_topic_philanthropy_and_funding_prob",
  "received_topic_renewable_energy_transition_prob",
  "received_topic_risk_management_prob",
  "received_topic_sustainable_agriculture_and_food_security_prob",
  "received_topic_climate_activism_and_protests_prob",
  "received_topic_climate_justice_and_human_rights_prob",
  "received_topic_events_and_panels_prob",
  "received_topic_general_climate_action_advocacy_prob",
  "received_topic_individual_action_and_lifestyle_prob",
  "received_topic_migration_and_displacement_prob",
  "received_topic_public_discourse_and_media_coverage_prob",
  "received_topic_climate_denialism_and_misinformation_prob",
  "received_topic_climate_education_and_literacy_prob",
  "received_topic_historical_and_regional_records_prob",
  "received_topic_science_and_research_data_prob",
  "received_topic_space_and_planetary_analogies_prob",
  "received_topic_arctic_and_polar_changes_prob",
  "received_topic_biodiversity_and_ecosystem_loss_prob",
  "received_topic_extreme_heat_and_temperature_trends_prob",
  "received_topic_glaciers_and_sea_level_rise_prob",
  "received_topic_human_health_impacts_prob",
  "received_topic_mental_health_and_climate_anxiety_prob",
  "received_topic_ocean_health_and_marine_life_prob",
  "received_topic_pollution_prob",
  "received_topic_storms_cyclones_and_hurricanes_prob",
  "received_topic_water_scarcity_and_drought_prob",
  "received_topic_outliers/noise_prob",
]


def significance(p):
  if p < 0.001:
    return "***"
  if p < 0.01:
    return "**"
  if p < 0.05:
    return "*"
  return "ns"


def _get_plot_libs():
  try:
    import seaborn as sns
    import matplotlib.pyplot as plt
    return sns, plt
  except Exception as exc:
    print(f"[Plot skipped] seaborn/matplotlib not available: {exc}")
    return None, None


def _ensure_parent_dir(path):
  os.makedirs(os.path.dirname(path), exist_ok=True)


def plot_group_heatmap(data, group_col, feature_cols, title, output_path, cmap="YlGnBu"):
  sns, plt = _get_plot_libs()
  if sns is None:
    return

  feature_cols = [c for c in feature_cols if c in data.columns]
  if not feature_cols or group_col not in data.columns:
    print(f"[Plot skipped] missing columns for {title}")
    return

  subset = data[[group_col] + feature_cols].dropna().copy()
  if subset.empty:
    print(f"[Plot skipped] no valid rows for {title}")
    return

  for col in feature_cols:
    subset[col] = pd.to_numeric(subset[col], errors="coerce")

  group_order = subset[group_col].value_counts().index.tolist()
  heat = subset.groupby(group_col)[feature_cols].mean().reindex(group_order).T

  _ensure_parent_dir(output_path)
  plt.figure(figsize=(max(8, len(group_order) * 1.4), max(4, len(feature_cols) * 0.35)))
  sns.heatmap(heat, annot=False, cmap=cmap)
  plt.title(title)
  plt.xlabel(group_col)
  plt.ylabel("feature")
  plt.xticks(rotation=30, ha="right", fontsize=9)
  plt.yticks(fontsize=8)
  plt.tight_layout()
  plt.subplots_adjust(bottom=0.2)
  plt.savefig(output_path, dpi=200)
  plt.close()
  print(f"Figure saved: {output_path}")


def plot_binary_heatmap(data, feature_cols, binary_col="is_broker", title="Broker vs Non-broker Heatmap", output_path="output/figure_binary_heatmap.png"):
  sns, plt = _get_plot_libs()
  if sns is None:
    return

  feature_cols = [c for c in feature_cols if c in data.columns]
  if not feature_cols or binary_col not in data.columns:
    print(f"[Plot skipped] missing columns for {title}")
    return

  subset = data[[binary_col] + feature_cols].dropna().copy()
  if subset.empty:
    print(f"[Plot skipped] no valid rows for {title}")
    return

  for col in feature_cols:
    subset[col] = pd.to_numeric(subset[col], errors="coerce")

  mean_by_group = subset.groupby(binary_col)[feature_cols].mean()
  mean_by_group.index = mean_by_group.index.to_series().replace({False: "Non-broker", True: "Broker", 0: "Non-broker", 1: "Broker"}).values
  heat = mean_by_group.T

  _ensure_parent_dir(output_path)
  plt.figure(figsize=(8, max(4, len(feature_cols) * 0.35)))
  sns.heatmap(heat, annot=False, cmap="YlOrRd")
  plt.title(title)
  plt.xlabel("group")
  plt.ylabel("feature")
  plt.xticks(rotation=0)
  plt.yticks(fontsize=8)
  plt.tight_layout()
  plt.savefig(output_path, dpi=200)
  plt.close()
  print(f"Figure saved: {output_path}")


def plot_pair_comparison(
  data,
  broker_type_col,
  authored_col,
  received_col,
  title,
  output_path,
  kind="box",
):
  sns, plt = _get_plot_libs()
  if sns is None:
    return

  cols = [broker_type_col, authored_col, received_col]
  if any(c not in data.columns for c in cols):
    print(f"[Plot skipped] missing columns for {title}")
    return

  subset = data[cols].dropna().copy()
  if subset.empty:
    print(f"[Plot skipped] no valid rows for {title}")
    return

  long_df = pd.concat([
    subset[[broker_type_col, authored_col]].rename(columns={authored_col: "value"}).assign(source="Authored"),
    subset[[broker_type_col, received_col]].rename(columns={received_col: "value"}).assign(source="Received"),
  ], axis=0)

  broker_order = long_df[broker_type_col].value_counts().index.tolist()
  _ensure_parent_dir(output_path)
  plt.figure(figsize=(max(10, len(broker_order) * 1.4), 5))
  if kind == "violin":
    sns.violinplot(data=long_df, x=broker_type_col, y="value", hue="source", order=broker_order, split=True, inner="quart")
  else:
    sns.boxplot(data=long_df, x=broker_type_col, y="value", hue="source", order=broker_order)
  plt.title(title)
  plt.xlabel("broker_type")
  plt.ylabel("value")
  plt.xticks(rotation=30, ha="right")
  plt.tight_layout()
  plt.savefig(output_path, dpi=200)
  plt.close()
  print(f"Figure saved: {output_path}")


def export_report_figures(data, out_dir):
  fig_dir = os.path.join(out_dir, "figures")

  # Sentiment: boxplot and violin plot
  plot_pair_comparison(
    data,
    BROKER_COL,
    "authored_sentiment_avg",
    "received_sentiment_avg",
    "Authored vs Received Sentiment by Broker Type",
    os.path.join(fig_dir, "sentiment_boxplot.png"),
    kind="box",
  )
  plot_pair_comparison(
    data,
    BROKER_COL,
    "authored_sentiment_avg",
    "received_sentiment_avg",
    "Authored vs Received Sentiment by Broker Type",
    os.path.join(fig_dir, "sentiment_violin.png"),
    kind="violin",
  )

  # Engagement: boxplot and violin plot
  for metric in [("likes", "log_authored_avg_likes", "log_received_avg_likes"), ("retweets", "log_authored_avg_retweets", "log_received_avg_retweets"), ("replies", "log_authored_avg_replies", "log_received_avg_replies")]:
    label, authored_col, received_col = metric
    plot_pair_comparison(
      data,
      BROKER_COL,
      authored_col,
      received_col,
      f"Authored vs Received {label.title()} by Broker Type",
      os.path.join(fig_dir, f"engagement_{label}_boxplot.png"),
      kind="box",
    )
    plot_pair_comparison(
      data,
      BROKER_COL,
      authored_col,
      received_col,
      f"Authored vs Received {label.title()} by Broker Type",
      os.path.join(fig_dir, f"engagement_{label}_violin.png"),
      kind="violin",
    )

  # Family heatmaps: emotion, rhetorical, topic, VT, VC
  plot_group_heatmap(data, BROKER_COL, AUTHORED_EMOTION_VARS, "Authored Emotions by Broker Type", os.path.join(fig_dir, "emotion_authored_heatmap.png"))
  plot_group_heatmap(data, BROKER_COL, RECEIVED_EMOTION_VARS, "Received Emotions by Broker Type", os.path.join(fig_dir, "emotion_received_heatmap.png"))

  plot_group_heatmap(data, BROKER_COL, AUTHORED_RHETORICAL_VARS, "Authored Rhetorical Strategies by Broker Type", os.path.join(fig_dir, "rhetorical_authored_heatmap.png"))
  plot_group_heatmap(data, BROKER_COL, RECEIVED_RHETORICAL_VARS, "Received Rhetorical Strategies by Broker Type", os.path.join(fig_dir, "rhetorical_received_heatmap.png"))

  plot_group_heatmap(data, BROKER_COL, AUTHORED_TOPIC_VARS, "Authored Topics by Broker Type", os.path.join(fig_dir, "topic_authored_heatmap.png"))
  plot_group_heatmap(data, BROKER_COL, RECEIVED_TOPIC_VARS, "Received Topics by Broker Type", os.path.join(fig_dir, "topic_received_heatmap.png"))

  plot_group_heatmap(data, BROKER_COL, AUTHORED_VT_VARS, "Authored Visualization Types by Broker Type", os.path.join(fig_dir, "visual_vt_authored_heatmap.png"))
  plot_group_heatmap(data, BROKER_COL, RECEIVED_VT_VARS, "Received Visualization Types by Broker Type", os.path.join(fig_dir, "visual_vt_received_heatmap.png"))
  plot_group_heatmap(data, BROKER_COL, AUTHORED_VC_VARS, "Authored Visualization Content by Broker Type", os.path.join(fig_dir, "visual_vc_authored_heatmap.png"))
  plot_group_heatmap(data, BROKER_COL, RECEIVED_VC_VARS, "Received Visualization Content by Broker Type", os.path.join(fig_dir, "visual_vc_received_heatmap.png"))

  # Broker vs non-broker comparison heatmap for reporting slides
  plot_binary_heatmap(
    data,
    [
      "authored_sentiment_avg",
      "received_sentiment_avg",
      "authored_emotion_optimism_prob",
      "received_emotion_anticipation_prob",
      "authored_rs_logical_reasoning_prob",
      "authored_rs_positive_self_construction_prob",
      "authored_topic_climate_activism_and_protests_prob",
      "authored_topic_climate_policy_and_legislation_prob",
    ],
    binary_col="is_broker",
    title="Broker vs Non-broker Selected Feature Means",
    output_path=os.path.join(fig_dir, "broker_vs_nonbroker_selected_heatmap.png"),
  )


def prepare_data():
  user_community = load_user_community()
  user_community = merge_broker_types_from_neo4j(user_community)
  brokers = user_community[user_community["is_broker"] == True].copy()

  numeric_cols = [
    "n_authored_tweets", "betweenness_score", "cross_edges",
    "authored_sentiment_avg", "received_sentiment_avg",
    "authored_rs_entropy", "received_rs_entropy",
    "authored_rs_emotive_appeals_prob", "received_rs_emotive_appeals_prob",
    "authored_rs_logical_reasoning_prob", "received_rs_logical_reasoning_prob",
    "authored_topic_entropy", "received_topic_entropy",
    "authored_vt_entropy", "received_vt_entropy",
    "authored_vc_entropy", "received_vc_entropy",
    "authored_avg_likes", "authored_avg_retweets", "authored_avg_replies",
    "received_avg_likes", "received_avg_retweets", "received_avg_replies",
  ] + AUTHORED_EMOTION_VARS + RECEIVED_EMOTION_VARS + AUTHORED_RHETORICAL_VARS + RECEIVED_RHETORICAL_VARS + AUTHORED_TOPIC_VARS + RECEIVED_TOPIC_VARS + AUTHORED_VT_VARS + RECEIVED_VT_VARS + AUTHORED_VC_VARS + RECEIVED_VC_VARS

  for col in numeric_cols:
    if col in brokers.columns:
      brokers[col] = pd.to_numeric(brokers[col], errors="coerce")

  brokers["n_authored_tweets"] = brokers["n_authored_tweets"].fillna(0)
  brokers["betweenness_score"] = brokers["betweenness_score"].fillna(0)
  brokers["cross_edges"] = brokers["cross_edges"].fillna(0)
  brokers["log_activity"] = np.log1p(brokers["n_authored_tweets"])

  for col in [
    "authored_avg_likes", "authored_avg_retweets", "authored_avg_replies",
    "received_avg_likes", "received_avg_retweets", "received_avg_replies",
  ]:
    if col in brokers.columns:
      brokers[f"log_{col}"] = np.log1p(brokers[col].clip(lower=0))

  return brokers


def fit_main_model(data, outcome):
  required = [outcome, BROKER_COL] + CONTROL_COLS
  model_data = data.dropna(subset=required).copy()
  if model_data.empty:
    return None
  formula = f"{outcome} ~ C({BROKER_COL}) + {' + '.join(CONTROL_COLS)}"
  return smf.ols(formula=formula, data=model_data).fit(cov_type="HC3")


def fit_interaction_model(data, outcome, var1, var2):
  required = [outcome, var1, var2, BROKER_COL] + CONTROL_COLS
  model_data = data.dropna(subset=required).copy()
  if model_data.empty:
    return None, None

  formula = (
    f"{outcome} ~ C({BROKER_COL}) + {var1} * {var2} + "
    f"{' + '.join(CONTROL_COLS)}"
  )
  model = smf.ols(formula=formula, data=model_data).fit(cov_type="HC3")
  interaction_term = f"{var1}:{var2}"
  if interaction_term not in model.params.index:
    interaction_term = f"{var2}:{var1}"
  return model, interaction_term


def export_report_tables(data, out_dir):
  os.makedirs(out_dir, exist_ok=True)

  outcomes = [
    "authored_sentiment_avg", "received_sentiment_avg",
    "log_authored_avg_likes", "log_authored_avg_retweets", "log_authored_avg_replies",
    "log_received_avg_likes", "log_received_avg_retweets", "log_received_avg_replies",
    "authored_topic_entropy", "received_topic_entropy",
    "authored_rs_entropy", "received_rs_entropy",
    "authored_vt_entropy", "received_vt_entropy",
    "authored_vc_entropy", "received_vc_entropy",
  ] + AUTHORED_EMOTION_VARS + RECEIVED_EMOTION_VARS + AUTHORED_VT_VARS + RECEIVED_VT_VARS + AUTHORED_VC_VARS + RECEIVED_VC_VARS

  model_rows = []
  coef_rows = []

  for outcome in outcomes:
    if outcome not in data.columns:
      continue

    model = fit_main_model(data, outcome)
    if model is None:
      continue

    model_rows.append({
      "outcome": outcome,
      "n_obs": int(model.nobs),
      "r_squared": model.rsquared,
      "adj_r_squared": model.rsquared_adj,
      "f_pvalue": model.f_pvalue,
    })

    for term in model.params.index:
      if not term.startswith(f"C({BROKER_COL})") and term not in CONTROL_COLS and term != "Intercept":
        continue

      coef_rows.append({
        "outcome": outcome,
        "term": term,
        "coef": model.params[term],
        "std_err": model.bse[term],
        "t_value": model.tvalues[term],
        "p_value": model.pvalues[term],
        "significance": significance(model.pvalues[term]),
        "ci_low": model.conf_int().loc[term, 0],
        "ci_high": model.conf_int().loc[term, 1],
      })

  interaction_specs = [
    ("log_authored_avg_likes", "authored_sentiment_avg", "authored_rs_emotive_appeals_prob", "H1"),
    ("log_authored_avg_retweets", "authored_sentiment_avg", "authored_rs_logical_reasoning_prob", "H2"),
    ("authored_topic_entropy", "authored_sentiment_avg", "authored_rs_entropy", "H3"),
    ("log_received_avg_likes", "received_sentiment_avg", "received_rs_emotive_appeals_prob", "H4"),
    ("log_received_avg_retweets", "received_sentiment_avg", "received_rs_logical_reasoning_prob", "H5"),
    ("received_topic_entropy", "received_sentiment_avg", "received_rs_entropy", "H6"),
  ]

  interaction_rows = []
  for outcome, var1, var2, label in interaction_specs:
    if any(col not in data.columns for col in [outcome, var1, var2]):
      continue

    model, term = fit_interaction_model(data, outcome, var1, var2)
    if model is None or term not in model.params.index:
      continue

    interaction_rows.append({
      "model": label,
      "outcome": outcome,
      "var1": var1,
      "var2": var2,
      "interaction_term": term,
      "n_obs": int(model.nobs),
      "r_squared": model.rsquared,
      "coef": model.params[term],
      "std_err": model.bse[term],
      "t_value": model.tvalues[term],
      "p_value": model.pvalues[term],
      "significance": significance(model.pvalues[term]),
      "ci_low": model.conf_int().loc[term, 0],
      "ci_high": model.conf_int().loc[term, 1],
    })

  model_df = pd.DataFrame(model_rows)
  coef_df = pd.DataFrame(coef_rows)
  interaction_df = pd.DataFrame(interaction_rows)

  if not model_df.empty:
    model_df = model_df[model_df["f_pvalue"] < 0.05].copy()
    model_df = model_df.sort_values(["outcome"]).reset_index(drop=True)

  if not coef_df.empty:
    coef_df = coef_df[coef_df["p_value"] < 0.05].copy()
    coef_df = coef_df.sort_values(["outcome", "term"]).reset_index(drop=True)

  if not interaction_df.empty:
    interaction_df = interaction_df[interaction_df["p_value"] < 0.05].copy()
    interaction_df = interaction_df.sort_values(["model"]).reset_index(drop=True)

  model_path = os.path.join(out_dir, "model_fit_summary.csv")
  coef_path = os.path.join(out_dir, "model_coefficient_summary.csv")
  inter_path = os.path.join(out_dir, "interaction_summary.csv")

  model_df.to_csv(model_path, index=False)
  coef_df.to_csv(coef_path, index=False)
  interaction_df.to_csv(inter_path, index=False)

  print("Saved:")
  print(model_path)
  print(coef_path)
  print(inter_path)


def main():
  out_dir = os.path.join(os.path.dirname(__file__), "output")
  data = prepare_data()
  export_report_tables(data, out_dir)
  export_report_figures(data, out_dir)


if __name__ == "__main__":
  main()
