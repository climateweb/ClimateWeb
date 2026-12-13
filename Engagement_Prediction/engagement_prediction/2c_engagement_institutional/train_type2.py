"""
train_type2.py — Train engagement prediction model on Type II (institutional) cluster only.

Single-phase training: log1p transform + user lag features + tweet_text + best_quality zoo.
No iterative phase exploration; uses the best configuration from 2a plus tweet_text
(which showed -0.35 MAE improvement in 2a Phase 4A but was dropped due to memory on
the full 1.47M dataset; with ~283K Type II rows, memory is not a concern).

Usage:
    python 2c_engagement_institutional/train_type2.py

Env vars:
    AG_TIME_LIMIT  — training budget in seconds (default: 39600 = 11h)
    AG_NUM_GPUS    — GPU count (default: 0, CPU-only)
"""

import logging
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from autogluon.tabular import TabularPredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Configuration ────────────────────────────────────────────────────────────

TARGET = "engagement_count"
EVAL_METRIC = "mean_absolute_error"
CLUSTER_VALUE = "2.0"  # Type II: institutional cluster (stored as "2.0" in splits_v2)

TIME_LIMIT = int(os.environ.get("AG_TIME_LIMIT", "39600"))  # 11h default
NUM_GPUS = int(os.environ.get("AG_NUM_GPUS", "0"))

# Paths
_HPC_ROOT = Path(f"/pfs/work9/workspace/scratch/{os.environ.get('USER', '<your_username>')}-topic_modeling_data/engagement_prediction")
if _HPC_ROOT.exists():
    SPLITS_DIR = _HPC_ROOT / "outputs" / "splits_v2"
    OUTPUT_DIR = _HPC_ROOT / "outputs" / "type2_institutional"
else:
    _PROJECT = Path(__file__).resolve().parent.parent
    SPLITS_DIR = _PROJECT / "outputs" / "splits_v2"
    OUTPUT_DIR = _PROJECT / "outputs" / "type2_institutional"

MODEL_DIR = OUTPUT_DIR / "model"
RESULTS_DIR = OUTPUT_DIR / "results"

# Passthrough cols — tweet_id and username are identifiers, not features.
# tweet_text IS kept as a model feature (AutoGluon auto-detects text columns
# and applies TF-IDF / n-gram extraction via its text feature generator).
ID_COLS = ["tweet_id", "username"]
# Graph cols — drop (cluster used only for filtering, community_id not needed)
GRAPH_COLS = ["community_id", "cluster"]


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_and_filter_splits():
    """Load splits_v2, filter each to cluster == CLUSTER_VALUE."""
    log.info(f"Loading splits from: {SPLITS_DIR}")
    train = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val = pd.read_parquet(SPLITS_DIR / "val.parquet")
    test = pd.read_parquet(SPLITS_DIR / "test.parquet")
    log.info(f"  Full: train {len(train):,} | val {len(val):,} | test {len(test):,}")

    train = train[train["cluster"] == CLUSTER_VALUE].copy()
    val = val[val["cluster"] == CLUSTER_VALUE].copy()
    test = test[test["cluster"] == CLUSTER_VALUE].copy()
    log.info(f"  Type II: train {len(train):,} | val {len(val):,} | test {len(test):,}")
    return train, val, test


def add_user_lag_features(train, val, test):
    """Compute per-user lag features in chronological order."""
    fill_value = float(train[TARGET].median())
    log.info(f"Computing user lag features (NaN fill = train median: {fill_value:.1f})")

    n_train, n_val = len(train), len(val)
    full = pd.concat([train, val, test], ignore_index=True)

    grp = full.groupby("username")[TARGET]
    full["user_lag1"] = grp.shift(1).fillna(fill_value)
    full["user_rolling5_mean"] = grp.transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).mean()
    ).fillna(fill_value)

    log.info(f"  user_lag1 coverage: {(full['user_lag1'] != fill_value).mean():.1%}")
    log.info(f"  user_rolling5_mean coverage: {(full['user_rolling5_mean'] != fill_value).mean():.1%}")

    return (
        full.iloc[:n_train].copy(),
        full.iloc[n_train:n_train + n_val].copy(),
        full.iloc[n_train + n_val:].copy(),
    )


def drop_non_features(df):
    """Remove ID and graph columns. Keep tweet_text as a model feature."""
    to_drop = [c for c in ID_COLS + GRAPH_COLS if c in df.columns]
    return df.drop(columns=to_drop)


def compute_metrics(preds, true_values):
    """Compute MAE and MSE on original scale."""
    errors = preds - true_values
    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))
    return {"mae": mae, "mse": mse, "rmse": rmse}


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info(f"  Type II Institutional — Engagement Prediction")
    log.info(f"  Cluster: {CLUSTER_VALUE}")
    log.info(f"  Time budget: {TIME_LIMIT}s")
    log.info("=" * 60)

    # Step 1: Load and filter
    train, val, test = load_and_filter_splits()

    # Step 2: Add lag features
    train, val, test = add_user_lag_features(train, val, test)

    # Step 3: Prepare training data (log1p transform)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_data = drop_non_features(train)
    train_data[TARGET] = np.log1p(train_data[TARGET])

    log.info(f"  Training features: {[c for c in train_data.columns if c != TARGET]}")
    log.info(f"  Training rows: {len(train_data):,}")

    # Step 4: Train
    predictor = TabularPredictor(
        label=TARGET,
        eval_metric=EVAL_METRIC,
        path=str(MODEL_DIR),
        problem_type="regression",
        verbosity=2,
    ).fit(
        train_data=train_data,
        presets="best_quality",
        time_limit=TIME_LIMIT,
        num_gpus=NUM_GPUS,
    )

    # Step 5: Evaluate on val and test (original scale)
    val_feat = drop_non_features(val).drop(columns=[TARGET])
    test_feat = drop_non_features(test).drop(columns=[TARGET])

    log.info("Predicting val set...")
    val_preds = np.expm1(predictor.predict(val_feat).values)
    val_metrics = compute_metrics(val_preds, val[TARGET].values)

    log.info("Predicting test set...")
    test_preds = np.expm1(predictor.predict(test_feat).values)
    test_metrics = compute_metrics(test_preds, test[TARGET].values)

    # Step 6: Report and save
    log.info("=" * 60)
    log.info(f"  Val  MAE: {val_metrics['mae']:.4f}  |  MSE: {val_metrics['mse']:.2f}  |  RMSE: {val_metrics['rmse']:.4f}")
    log.info(f"  Test MAE: {test_metrics['mae']:.4f}  |  MSE: {test_metrics['mse']:.2f}  |  RMSE: {test_metrics['rmse']:.4f}")
    log.info("=" * 60)

    metrics_df = pd.DataFrame([
        {"split": "val", **val_metrics, "n": len(val)},
        {"split": "test", **test_metrics, "n": len(test)},
    ])
    metrics_df.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    log.info(f"Metrics saved -> {RESULTS_DIR / 'metrics.csv'}")

    # Save predictions for downstream analysis
    pd.DataFrame({"true": test[TARGET].values, "pred": test_preds}).to_csv(
        RESULTS_DIR / "test_predictions.csv", index=False
    )

    # Leaderboard (cached validation scores, fast)
    lb = predictor.leaderboard(silent=True)
    lb.to_csv(RESULTS_DIR / "leaderboard.csv", index=False)
    log.info(f"Leaderboard saved -> {RESULTS_DIR / 'leaderboard.csv'}")
    log.info("\n" + lb[["model", "score_val"]].to_string(index=False))

    log.info("Training complete.")


if __name__ == "__main__":
    main()
