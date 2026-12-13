"""
postprocess.py — Reload saved models and generate results + analysis.

Usage:
  AG_PHASE=5a python postprocess.py                    # Leaderboard + MAE (~1.5h)
  AG_PHASE=5a AG_FEAT_IMP=1 python postprocess.py      # + permutation importance (+2-4h)
  AG_PHASE=5a AG_SHAP=1 python postprocess.py           # + SHAP analysis (~1h on 10K sample)
  AG_PHASE=5a AG_FEAT_IMP=1 AG_SHAP=1 python postprocess.py  # all

Requires: saved model in outputs/improve_p{phase}/model/ and splits_v2/
"""

import logging
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from autogluon.tabular import TabularPredictor

from config import (
    SPLITS_V2_DIR, OUTPUT_DIR, TARGET, COMMUNITY_COLS, PASSTHROUGH_COLS,
    CATEGORICAL_ANALYSIS_COLS, TOP_N_FEATURES,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PHASE = os.environ.get("AG_PHASE", "5a").lower()
DO_FEAT_IMP = os.environ.get("AG_FEAT_IMP", "0") == "1"
DO_SHAP = os.environ.get("AG_SHAP", "0") == "1"
SHAP_SAMPLE = int(os.environ.get("AG_SHAP_SAMPLE", "10000"))

_PASSTHROUGH = list(PASSTHROUGH_COLS)


def load_splits():
    log.info(f"Loading splits from: {SPLITS_V2_DIR}")
    train = pd.read_parquet(SPLITS_V2_DIR / "train.parquet")
    val   = pd.read_parquet(SPLITS_V2_DIR / "val.parquet")
    test  = pd.read_parquet(SPLITS_V2_DIR / "test.parquet")
    log.info(f"  train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")
    return train, val, test


def drop_passthrough(df):
    return df.drop(columns=[c for c in _PASSTHROUGH if c in df.columns])


def drop_graph_cols(df):
    to_drop = [c for c in COMMUNITY_COLS if c in df.columns]
    return df.drop(columns=to_drop) if to_drop else df


def add_user_lag_features(train, val, test):
    fill_value = float(train[TARGET].median())
    log.info(f"Computing user lag features (NaN fill = train median: {fill_value:.1f})")
    n_train, n_val = len(train), len(val)
    full = pd.concat([train, val, test], ignore_index=True)
    grp = full.groupby("username")[TARGET]
    full["user_lag1"] = grp.shift(1).fillna(fill_value)
    full["user_rolling5_mean"] = grp.transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).mean()
    ).fillna(fill_value)
    return full.iloc[:n_train].copy(), full.iloc[n_train:n_train+n_val].copy(), full.iloc[n_train+n_val:].copy()


def run_shap(predictor, test_feat, results_dir):
    """SHAP analysis using PermutationExplainer on a subsample."""
    import shap

    shap_dir = results_dir.parent / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = [c for c in test_feat.columns if c != TARGET]
    X_test = test_feat[feature_cols].copy()

    # Encode categoricals to int codes (SHAP's masker can't handle strings)
    cat_cols = X_test.select_dtypes(include=["category", "object"]).columns.tolist()
    cat_mappings = {}
    for col in cat_cols:
        cat_series = X_test[col].astype("category").cat
        cat_mappings[col] = dict(enumerate(cat_series.categories))
        X_test[col] = cat_series.codes

    if cat_cols:
        log.info(f"  SHAP: encoded {len(cat_cols)} categorical columns to int codes")

    n_sample = min(SHAP_SAMPLE, len(X_test))
    X_sample = X_test.sample(n=n_sample, random_state=42).reset_index(drop=True)
    X_background = shap.sample(X_sample, min(200, n_sample))

    log.info(f"  SHAP: {n_sample:,} samples, {len(X_background)} background, {len(feature_cols)} features")

    def predict_fn(X):
        df = pd.DataFrame(X, columns=feature_cols)
        for col in cat_cols:
            valid_codes = sorted(cat_mappings[col].keys())
            df[col] = (
                df[col].round().clip(min(valid_codes), max(valid_codes))
                .astype(int).map(cat_mappings[col])
            )
        return predictor.predict(df).values.astype(float)

    masker = shap.maskers.Independent(X_background)
    explainer = shap.PermutationExplainer(predict_fn, masker)
    shap_values = explainer(X_sample)

    # Save SHAP values
    shap_df = pd.DataFrame(shap_values.values, columns=feature_cols)
    shap_df.to_csv(shap_dir / "shap_values.csv", index=False)

    mean_abs = shap_df.abs().mean().sort_values(ascending=False)
    mean_abs.to_frame("mean_abs_shap").to_csv(shap_dir / "shap_mean_abs.csv")

    log.info(f"  SHAP values saved -> {shap_dir}/")
    log.info(f"\nTop 20 SHAP features:\n{mean_abs.head(20).to_string()}")

    # Beeswarm plot
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.plots.beeswarm(shap_values, max_display=TOP_N_FEATURES, show=False)
    plt.title(f"SHAP Beeswarm — Phase {PHASE.upper()}", fontsize=10)
    plt.tight_layout()
    fig.savefig(shap_dir / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Bar plot
    top_shap = mean_abs.head(TOP_N_FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(top_shap.index, top_shap.values, color="#DD8452", edgecolor="white")
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set_xlabel("Mean |SHAP value|", fontsize=10)
    ax.set_title(f"SHAP Feature Ranking — Phase {PHASE.upper()}", fontsize=10)
    plt.tight_layout()
    fig.savefig(shap_dir / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    log.info(f"  SHAP plots saved -> {shap_dir}/")


def run_group_stats(test_feat, results_dir):
    """Layer 3: group statistics for categorical features."""
    layer3_dir = results_dir / "group_stats"
    layer3_dir.mkdir(parents=True, exist_ok=True)

    existing_cats = [c for c in CATEGORICAL_ANALYSIS_COLS if c in test_feat.columns]
    if not existing_cats:
        log.info("  No categorical columns found for group stats")
        return

    for col in existing_cats:
        stats = (
            test_feat.groupby(col)[TARGET]
            .agg(count="count", mean="mean", median="median", std="std")
            .sort_values("mean", ascending=False)
            .reset_index()
        )
        overall_mean = test_feat[TARGET].mean()
        stats["relative_to_mean"] = (stats["mean"] / overall_mean).round(3)
        stats.to_csv(layer3_dir / f"{col}.csv", index=False)
        log.info(f"  {col}: {len(stats)} groups")

    log.info(f"  Group stats saved -> {layer3_dir}/")


def main():
    phase_dir = OUTPUT_DIR / f"improve_p{PHASE}"
    model_dir = phase_dir / "model"
    results_dir = phase_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"Loading saved model from: {model_dir}")
    predictor = TabularPredictor.load(str(model_dir))

    # ── Step 1: Leaderboard ──────────────────────────────────────────────────
    lb_path = results_dir / "leaderboard.csv"
    if lb_path.exists():
        log.info(f"Step 1: Leaderboard already exists -> {lb_path} (skipping)")
    else:
        log.info("Step 1: Generating leaderboard from cached validation scores...")
        lb = predictor.leaderboard(silent=True)
        lb.to_csv(lb_path, index=False)
        log.info(f"  Leaderboard saved -> {lb_path}")
        log.info("\n" + lb[["model", "score_val"]].to_string(index=False))

    # ── Load splits (needed for Steps 2-5) ─────────────────────────────────
    train, val, test = load_splits()
    train, val, test = add_user_lag_features(train, val, test)

    val_feat  = drop_passthrough(val)
    test_feat = drop_passthrough(test)
    if PHASE == "5a":
        log.info(f"  Phase 5A: dropping graph cols {COMMUNITY_COLS}")
        val_feat  = drop_graph_cols(val_feat)
        test_feat = drop_graph_cols(test_feat)

    # ── Step 2: MAE on val/test ──────────────────────────────────────────────
    mae_path = results_dir / "mae_results.csv"
    if mae_path.exists():
        log.info(f"Step 2: MAE already exists -> {mae_path} (skipping)")
    else:
        log.info("Step 2: Computing MAE on val/test...")
        log.info("  Predicting val set...")
        val_preds  = np.expm1(predictor.predict(val_feat.drop(columns=[TARGET])))
        val_mae = float(np.mean(np.abs(val_preds.values - val[TARGET].values)))
        log.info(f"  Val MAE: {val_mae:.4f}")

        log.info("  Predicting test set...")
        test_preds = np.expm1(predictor.predict(test_feat.drop(columns=[TARGET])))
        test_mae = float(np.mean(np.abs(test_preds.values - test[TARGET].values)))
        log.info(f"  Test MAE: {test_mae:.4f}")

        mae_df = pd.DataFrame({
            "phase": [PHASE.upper()],
            "val_mae": [val_mae],
            "test_mae": [test_mae],
        })
        mae_df.to_csv(mae_path, index=False)
        log.info(f"  MAE saved -> {mae_path}")

    # ── Step 3: Group statistics ─────────────────────────────────────────────
    gs_dir = results_dir / "group_stats"
    if gs_dir.exists():
        log.info(f"Step 3: Group stats already exist -> {gs_dir} (skipping)")
    else:
        log.info("Step 3: Computing group statistics...")
        run_group_stats(test_feat, results_dir)

    # ── Step 4: Feature importance (optional — slow) ─────────────────────────
    fi_path = results_dir / "feature_importance.csv"
    if not DO_FEAT_IMP:
        log.info("Step 4: Skipping feature importance (set AG_FEAT_IMP=1)")
    elif fi_path.exists():
        log.info(f"Step 4: Feature importance already exists -> {fi_path} (skipping)")
    else:
        log.info("Step 4: Computing permutation feature importance (2-4 hours)...")
        test_log = test_feat.copy()
        test_log[TARGET] = np.log1p(test[TARGET].values)
        fi = predictor.feature_importance(test_log, silent=True)
        fi.to_csv(fi_path)
        log.info(f"  Feature importance saved -> {fi_path}")
        log.info(f"\nTop 20 features:\n{fi.head(20).to_string()}")

    # ── Step 5: SHAP (optional — moderate) ───────────────────────────────────
    shap_dir = results_dir.parent / "shap"
    shap_done = (shap_dir / "shap_values.csv").exists()
    if not DO_SHAP:
        log.info("Step 5: Skipping SHAP (set AG_SHAP=1)")
    elif shap_done:
        log.info(f"Step 5: SHAP already exists -> {shap_dir} (skipping)")
    else:
        log.info(f"Step 5: Running SHAP analysis ({SHAP_SAMPLE:,} samples)...")
        run_shap(predictor, test_feat, results_dir)

    log.info("All postprocessing complete.")


if __name__ == "__main__":
    main()
