"""
aggregate_p6.py — Average Phase 6 chronological chunk predictions and compute ensemble MAE.

Usage:
  python aggregate_p6.py          # all 10 chunks
  N_CHUNKS=5 python aggregate_p6.py   # partial (first 5 chunks only)

Expects prediction CSVs at:
  outputs/improve_p6/preds/val_chunk_{0..9}.csv
  outputs/improve_p6/preds/test_chunk_{0..9}.csv

Saves ensemble MAE to:
  outputs/improve_p6/results/mae_results.csv
"""

import logging
import os
import numpy as np
import pandas as pd

from config import SPLITS_V2_DIR, OUTPUT_DIR, TARGET

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

N_CHUNKS       = int(os.environ.get("N_CHUNKS", "10"))
PREDS_DIR      = OUTPUT_DIR / "improve_p6" / "preds"
RESULTS_DIR    = OUTPUT_DIR / "improve_p6" / "results"
BASELINE_VAL   = 22.91
BASELINE_TEST  = 33.03


def main():
    log.info(f"Loading chunk predictions from: {PREDS_DIR}")
    log.info(f"Expecting {N_CHUNKS} chunks (chunks 0 to {N_CHUNKS - 1})")

    val  = pd.read_parquet(SPLITS_V2_DIR / "val.parquet")
    test = pd.read_parquet(SPLITS_V2_DIR / "test.parquet")

    val_preds_list  = []
    test_preds_list = []
    missing = []

    for i in range(N_CHUNKS):
        val_f  = PREDS_DIR / f"val_chunk_{i}.csv"
        test_f = PREDS_DIR / f"test_chunk_{i}.csv"
        if val_f.exists() and test_f.exists():
            val_preds_list.append(pd.read_csv(val_f)["pred"].values)
            test_preds_list.append(pd.read_csv(test_f)["pred"].values)
            log.info(f"  Chunk {i}: loaded")
        else:
            missing.append(i)
            log.warning(f"  Chunk {i}: MISSING (skipped)")

    if not test_preds_list:
        log.error("No chunk predictions found. Submit phase6 jobs first.")
        return

    n_loaded = len(test_preds_list)
    if missing:
        log.warning(f"Aggregating {n_loaded}/{N_CHUNKS} chunks (missing: {missing})")

    # Simple average ensemble across all available chunks
    val_ensemble  = np.mean(val_preds_list, axis=0)
    test_ensemble = np.mean(test_preds_list, axis=0)

    val_mae  = float(np.mean(np.abs(val_ensemble  - val[TARGET].values)))
    test_mae = float(np.mean(np.abs(test_ensemble - test[TARGET].values)))

    log.info("╔══════════════════════════════════════════════════════╗")
    log.info("║  Phase 6 Ensemble Results — Chronological Chunks")
    log.info(f"║  Chunks used : {n_loaded} / {N_CHUNKS}")
    log.info(f"║  Val  MAE    : {val_mae:.4f}  (baseline {BASELINE_VAL}  Δ {val_mae - BASELINE_VAL:+.4f})")
    log.info(f"║  Test MAE    : {test_mae:.4f}  (baseline {BASELINE_TEST} Δ {test_mae - BASELINE_TEST:+.4f})")
    log.info("╚══════════════════════════════════════════════════════╝")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "phase":    ["6_ensemble"],
        "n_chunks": [n_loaded],
        "val_mae":  [val_mae],
        "test_mae": [test_mae],
    }).to_csv(RESULTS_DIR / "mae_results.csv", index=False)
    log.info(f"Ensemble MAE saved -> {RESULTS_DIR}/mae_results.csv")


if __name__ == "__main__":
    main()
