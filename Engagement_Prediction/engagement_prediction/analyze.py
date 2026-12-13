"""
analyze.py — Three-layer interpretability analysis.

Run after train.py.

┌─────────────────────────────────────────────────────────────────────────────┐
│  Layer 1 │ Feature Importance (permutation)                                 │
│          │ WHICH features drive the model's predictions                     │
│          │ Output: feature_importance.csv + feature_importance.png          │
├─────────────────────────────────────────────────────────────────────────────┤
│  Layer 2 │ SHAP Analysis                                                    │
│          │ HOW each feature affects engagement (direction + magnitude)      │
│          │ Output: shap_values.csv + shap_beeswarm.png + shap_bar.png      │
├─────────────────────────────────────────────────────────────────────────────┤
│  Layer 3 │ Group Statistics                                                 │
│          │ WHAT the actual average engagement is per category               │
│          │ Output: group_stats/<feature>.csv + group_stats_summary.png      │
└─────────────────────────────────────────────────────────────────────────────┘

Correct interpretation guide (printed at the end):
  - Layer 1  → "rhetorical_style is the strongest predictor of engagement"
  - Layer 2  → "'alarmist' style is associated with +X engagement on average"
  - Layer 3  → "anger tweets have 2.1× higher engagement than joy tweets"
"""

import logging
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")           # non-interactive backend (safe for HPC)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import shap

from autogluon.tabular import TabularPredictor

from config import (
    SPLITS_DIR, MODEL_DIR, RESULTS_DIR, SHAP_DIR, TARGET,
    CATEGORICAL_ANALYSIS_COLS, SHAP_SAMPLE_SIZE, SHAP_BACKGROUND, TOP_N_FEATURES,
)

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

LAYER3_DIR = RESULTS_DIR / "layer3_group_stats"


# ──────────────────────────────────────────────────────────────────────────────
# Layer 1 — Feature Importance
# ──────────────────────────────────────────────────────────────────────────────

def layer1_feature_importance(predictor: TabularPredictor, test: pd.DataFrame):
    """
    Permutation importance: shuffle each feature and measure error increase.
    Higher importance = model relies on that feature more for predictions.

    NOTE: This does NOT mean 'X% of engagement comes from this feature'.
    It means 'the model's error increases by X% when this feature is randomised'.
    """
    log.info("─── Layer 1: Feature Importance ─────────────────────────────────")

    fi = predictor.feature_importance(
        data=test,
        num_shuffle_sets=5,     # More shuffles = more stable estimate
        subsample_size=5000,    # Use subset for speed; increase for precision
    )

    # fi is a DataFrame with index=feature, column 'importance'
    fi = fi.sort_values("importance", ascending=False)

    # Save full table
    out_csv = RESULTS_DIR / "layer1_feature_importance.csv"
    fi.to_csv(out_csv)
    log.info(f"Feature importance saved → {out_csv}")

    # Print top N
    print(f"\nTop {TOP_N_FEATURES} most predictive features:")
    print(fi.head(TOP_N_FEATURES).to_string())

    # Plot
    top = fi.head(TOP_N_FEATURES).sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(top.index, top["importance"], color="#4C72B0", edgecolor="white")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xlabel("Permutation Importance (↑ = more predictive)", fontsize=10)
    ax.set_title(
        f"Layer 1 · Feature Importance for '{TARGET}'\n"
        "Interpretation: higher = model relies on this feature more for prediction",
        fontsize=10,
    )
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    plt.tight_layout()
    out_png = RESULTS_DIR / "layer1_feature_importance.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Feature importance plot saved → {out_png}")

    return fi


# ──────────────────────────────────────────────────────────────────────────────
# Layer 2 — SHAP Analysis
# ──────────────────────────────────────────────────────────────────────────────

def layer2_shap(predictor: TabularPredictor, test: pd.DataFrame, feature_cols: list):
    """
    SHAP (SHapley Additive exPlanations): for each tweet and each feature,
    SHAP shows the signed contribution to the prediction.

    Positive SHAP → this feature value pushed engagement_count HIGHER.
    Negative SHAP → this feature value pushed engagement_count LOWER.

    Uses PermutationExplainer (model-agnostic → works with AutoGluon ensembles).
    Subsample of test set used for speed.
    """
    log.info("─── Layer 2: SHAP Analysis ──────────────────────────────────────")
    SHAP_DIR.mkdir(parents=True, exist_ok=True)

    X_test = test[feature_cols].copy()

    # ── Encode categorical/object columns to integer codes ─────────────────
    # SHAP's masker internally calls np.isclose() which crashes on strings.
    # We convert categories to integer codes for SHAP, and decode them back
    # inside predict_fn so AutoGluon still receives the original strings.
    cat_cols = X_test.select_dtypes(include=["category", "object"]).columns.tolist()
    cat_mappings = {}  # col → {int_code: original_category_string}
    for col in cat_cols:
        cat_series = X_test[col].astype("category").cat
        cat_mappings[col] = dict(enumerate(cat_series.categories))
        X_test[col] = cat_series.codes  # -1 → NaN categories (rare)

    if cat_cols:
        log.info(f"SHAP: encoded {len(cat_cols)} categorical columns to integer codes")

    # Sample for SHAP computation
    n_sample = min(SHAP_SAMPLE_SIZE, len(X_test))
    X_sample = X_test.sample(n=n_sample, random_state=42).reset_index(drop=True)

    # Background dataset for the explainer (smaller → faster masking)
    n_bg = min(SHAP_BACKGROUND, len(X_sample))
    X_background = shap.sample(X_sample, n_bg)

    log.info(
        f"SHAP: {n_sample:,} samples, {n_bg} background points, "
        f"{len(feature_cols)} features — this may take a few minutes …"
    )

    # Prediction wrapper: decode integer codes → original categories, then predict
    def predict_fn(X: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(X, columns=feature_cols)
        for col in cat_cols:
            # SHAP may average codes during masking → round to nearest valid code
            valid_codes = sorted(cat_mappings[col].keys())
            df[col] = (
                df[col]
                .round()
                .clip(min(valid_codes), max(valid_codes))
                .astype(int)
                .map(cat_mappings[col])
            )
        return predictor.predict(df).values.astype(float)

    # PermutationExplainer is model-agnostic (no need to unwrap AutoGluon)
    masker = shap.maskers.Independent(X_background)
    explainer = shap.PermutationExplainer(predict_fn, masker)
    shap_values = explainer(X_sample)

    # ── SHAP values as DataFrame ───────────────────────────────────────────
    shap_df = pd.DataFrame(shap_values.values, columns=feature_cols)
    out_csv = SHAP_DIR / "layer2_shap_values.csv"
    shap_df.to_csv(out_csv, index=False)
    log.info(f"SHAP values saved → {out_csv}")

    # Mean absolute SHAP per feature (direction-agnostic ranking)
    mean_abs_shap = shap_df.abs().mean().sort_values(ascending=False)
    out_mean = SHAP_DIR / "layer2_shap_mean_abs.csv"
    mean_abs_shap.to_frame("mean_abs_shap").to_csv(out_mean)
    log.info(f"Mean |SHAP| saved → {out_mean}")

    # ── Plot 1: Beeswarm (direction + magnitude per sample) ───────────────
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.plots.beeswarm(shap_values, max_display=TOP_N_FEATURES, show=False)
    plt.title(
        f"Layer 2 · SHAP Beeswarm for '{TARGET}'\n"
        "Each dot = one tweet. Red = high feature value, Blue = low.\n"
        "Right of centre → pushed engagement UP; Left → pushed engagement DOWN",
        fontsize=9,
    )
    plt.tight_layout()
    out_bee = SHAP_DIR / "layer2_shap_beeswarm.png"
    fig.savefig(out_bee, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"SHAP beeswarm plot saved → {out_bee}")

    # ── Plot 2: Bar (mean |SHAP|, clean ranking) ──────────────────────────
    top_shap = mean_abs_shap.head(TOP_N_FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(top_shap.index, top_shap.values, color="#DD8452", edgecolor="white")
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set_xlabel("Mean |SHAP value| — average impact on engagement_count", fontsize=10)
    ax.set_title(
        f"Layer 2 · SHAP Feature Ranking for '{TARGET}'\n"
        "Interpretation: higher = stronger average effect on engagement (any direction)",
        fontsize=10,
    )
    plt.tight_layout()
    out_bar = SHAP_DIR / "layer2_shap_bar.png"
    fig.savefig(out_bar, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"SHAP bar plot saved → {out_bar}")

    return shap_df, mean_abs_shap


# ──────────────────────────────────────────────────────────────────────────────
# Layer 3 — Group Statistics
# ──────────────────────────────────────────────────────────────────────────────

def layer3_group_stats(test: pd.DataFrame):
    """
    For each categorical feature: compute mean, median, std, count of
    engagement_count per group. Sorted by mean engagement.

    This translates model findings into plain research statements:
      "Tweets with 'alarmist' rhetorical style have on average 2.1× higher
       engagement than tweets with 'informative' style."
    """
    log.info("─── Layer 3: Group Statistics ───────────────────────────────────")
    LAYER3_DIR.mkdir(parents=True, exist_ok=True)

    existing_cats = [c for c in CATEGORICAL_ANALYSIS_COLS if c in test.columns]
    summary_rows  = []

    for col in existing_cats:
        stats = (
            test.groupby(col)[TARGET]
            .agg(
                count="count",
                mean="mean",
                median="median",
                std="std",
                min="min",
                max="max",
            )
            .sort_values("mean", ascending=False)
            .reset_index()
        )
        stats["feature"] = col

        # Relative engagement vs. overall mean
        overall_mean = test[TARGET].mean()
        stats["relative_to_mean"] = (stats["mean"] / overall_mean).round(3)

        # Save per-feature CSV
        out_csv = LAYER3_DIR / f"{col}.csv"
        stats.to_csv(out_csv, index=False)

        # Collect top-2 and bottom-2 groups for the summary plot
        for _, row in stats.head(2).iterrows():
            summary_rows.append(
                {"feature": col, "group": str(row[col]),
                 "mean_engagement": row["mean"], "direction": "high"}
            )
        for _, row in stats.tail(2).iterrows():
            summary_rows.append(
                {"feature": col, "group": str(row[col]),
                 "mean_engagement": row["mean"], "direction": "low"}
            )

        log.info(f"  {col}: {len(stats)} groups → {out_csv.name}")

    # ── Summary plot: top & bottom groups per feature ─────────────────────
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        n_features  = len(existing_cats)
        fig, axes   = plt.subplots(
            n_features, 1,
            figsize=(10, max(4, 3 * n_features)),
            constrained_layout=True,
        )
        if n_features == 1:
            axes = [axes]

        for ax, col in zip(axes, existing_cats):
            stats = pd.read_csv(LAYER3_DIR / f"{col}.csv")
            top_n = min(8, len(stats))
            plot_data = stats.head(top_n).sort_values("mean")
            colors = ["#c0392b" if v > stats["mean"].mean() else "#2980b9"
                      for v in plot_data["mean"]]
            bars = ax.barh(
                plot_data[col].astype(str), plot_data["mean"],
                color=colors, edgecolor="white",
            )
            ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=7)
            overall = test[TARGET].mean()
            ax.axvline(overall, color="black", linestyle="--", linewidth=0.8,
                       label=f"Overall mean ({overall:.0f})")
            ax.set_title(f"{col} — mean {TARGET}", fontsize=9, fontweight="bold")
            ax.set_xlabel(f"Mean {TARGET}", fontsize=8)
            ax.legend(fontsize=7)

        fig.suptitle(
            f"Layer 3 · Group Statistics for '{TARGET}'\n"
            "Red = above average engagement | Blue = below average",
            fontsize=11, fontweight="bold",
        )
        out_png = RESULTS_DIR / "layer3_group_stats_summary.png"
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Group statistics summary plot saved → {out_png}")


# ──────────────────────────────────────────────────────────────────────────────
# Interpretation guide
# ──────────────────────────────────────────────────────────────────────────────

def print_interpretation_guide():
    guide = """
╔═════════════════════════════════════════════════════════════════════════════╗
║               HOW TO INTERPRET YOUR RESULTS                                ║
╠═════════════════════════════════════════════════════════════════════════════╣
║  Layer 1 — Feature Importance                                               ║
║  ✓  "rhetorical_style is the most predictive feature of engagement"         ║
║  ✗  "rhetorical_style causes 31% of engagement"  ← WRONG (no causation)    ║
║  ✗  "31% of engagement comes from rhetorical_style" ← WRONG (not additive) ║
╠═════════════════════════════════════════════════════════════════════════════╣
║  Layer 2 — SHAP                                                             ║
║  ✓  "'alarmist' style is associated with higher engagement                  ║
║      (positive SHAP value for tweets with that style)"                      ║
║  ✓  "emotion_anger pushes engagement predictions upward on average"         ║
║  ✗  "emotion_anger causes more engagement" ← Correlation, not causation     ║
╠═════════════════════════════════════════════════════════════════════════════╣
║  Layer 3 — Group Statistics                                                 ║
║  ✓  "Anger tweets show 2.1× higher mean engagement than joy tweets"         ║
║  ✓  "Actor_type 'media' accounts have significantly higher median           ║
║      engagement than 'individual' accounts"                                 ║
║  ✗  "Being angry causes more engagement" ← Still only correlation           ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
    print(guide)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def run():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load model and test set
    log.info(f"Loading model from: {MODEL_DIR}")
    predictor = TabularPredictor.load(str(MODEL_DIR))

    log.info("Loading test data …")
    test = pd.read_parquet(SPLITS_DIR / "test.parquet")
    log.info(f"Test set: {len(test):,} rows")

    feature_cols = [c for c in test.columns if c != TARGET]

    # ── Run all three layers ───────────────────────────────────────────────
    layer1_feature_importance(predictor, test)
    layer2_shap(predictor, test, feature_cols)
    layer3_group_stats(test)

    print_interpretation_guide()

    log.info("Analysis complete.")
    log.info(f"  Results : {RESULTS_DIR}/")
    log.info(f"  SHAP    : {SHAP_DIR}/")
    log.info(f"  Groups  : {LAYER3_DIR}/")
    log.info("Next step: python predict.py (for inference on new data)")


if __name__ == "__main__":
    run()
