"""
train.py — AutoGluon training, optimised for NVIDIA H100.

Run after preprocess.py.

What it does:
  1. Load train/val/test splits; merge train+val for AutoGluon internal splitting
  2. Fit TabularPredictor (AutoGluon handles bagging/stacking internally)
  3. Save the full AutoGluon model directory
  4. Evaluate and save leaderboard on held-out test set
"""

import logging
import pandas as pd
from autogluon.tabular import TabularPredictor

from config import (
    SPLITS_DIR, MODEL_DIR, RESULTS_DIR, TARGET, EVAL_METRIC,
    PRESETS, TIME_LIMIT, NUM_GPUS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def run():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load splits ───────────────────────────────────────────────────────────
    log.info("Loading train / val / test data …")
    train = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val   = pd.read_parquet(SPLITS_DIR / "val.parquet")
    test  = pd.read_parquet(SPLITS_DIR / "test.parquet")
    # Merge train+val so AutoGluon handles internal splitting (recommended by docs)
    train_data = pd.concat([train, val], ignore_index=True)
    log.info(f"Train+Val: {len(train_data):,} rows | Test: {len(test):,} rows")
    log.info(f"Target: '{TARGET}' | Preset: {PRESETS} | Budget: {TIME_LIMIT}s")

    # ── Build predictor ───────────────────────────────────────────────────────
    predictor = TabularPredictor(
        label=TARGET,
        eval_metric=EVAL_METRIC,
        path=str(MODEL_DIR),
        problem_type="regression",
        verbosity=2,
    )

    # ── Fit ───────────────────────────────────────────────────────────────────
    # No hyperparameters= override: the 'extreme' preset owns the full model list
    # (foundation models + tree ensembles + neural nets) and its own bagging /
    # stacking configuration. Passing num_bag_folds / num_stack_levels manually
    # would shadow the preset's own settings and block foundation models.
    predictor.fit(
        train_data=train_data,
        presets=PRESETS,
        time_limit=TIME_LIMIT,
        num_gpus=NUM_GPUS,
    )

    # ── Leaderboard ───────────────────────────────────────────────────────────
    log.info("\n─── Model Leaderboard ───────────────────────────────────────────")
    leaderboard = predictor.leaderboard(test, silent=True)
    print(leaderboard.to_string(index=False))

    out_path = RESULTS_DIR / "leaderboard.csv"
    leaderboard.to_csv(out_path, index=False)
    log.info(f"Leaderboard saved → {out_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    best = leaderboard.iloc[0]["model"]
    log.info(f"\nBest model : {best}")
    log.info(f"Model dir  : {MODEL_DIR}")
    log.info("Next step  : python analyze.py")


if __name__ == "__main__":
    run()
