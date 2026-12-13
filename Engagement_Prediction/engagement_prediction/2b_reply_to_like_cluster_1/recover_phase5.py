"""
recover_phase5.py — Recover Phase 5 evaluation/results from already-trained models.

Usage:
  python recover_phase5.py
  AG_RECOVER_SUBDIR=improve_p5 python recover_phase5.py

This script does NOT retrain anything. It:
  1) loads splits_v2
  2) recomputes Phase 5 user lag features
  3) loads saved classifier/regressor predictors
  4) computes hurdle MAE on val/test
  5) exports fresh leaderboard CSVs + metrics JSON
"""

import json
import logging
import os
import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

from config import SPLITS_V2_DIR, OUTPUT_DIR, TARGET, EVAL_METRIC, PASSTHROUGH_COLS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASELINE_VAL_MAE = 22.91
BASELINE_TEST_MAE = 33.03
OUTPUT_SUBDIR = os.environ.get("AG_RECOVER_SUBDIR", "improve_p5")
FI_SHUFFLES = int(os.environ.get("AG_FI_SHUFFLES", "5"))
FI_SUBSAMPLE = int(os.environ.get("AG_FI_SUBSAMPLE", "5000"))

_PASSTHROUGH = [c for c in PASSTHROUGH_COLS]


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not SPLITS_V2_DIR.exists():
        raise FileNotFoundError(
            f"splits_v2 not found at {SPLITS_V2_DIR}. "
            "Run: AG_SPLITS_V2=1 python preprocess.py"
        )
    log.info(f"Loading splits from: {SPLITS_V2_DIR}")
    train = pd.read_parquet(SPLITS_V2_DIR / "train.parquet")
    val = pd.read_parquet(SPLITS_V2_DIR / "val.parquet")
    test = pd.read_parquet(SPLITS_V2_DIR / "test.parquet")
    log.info(f"  train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")
    return train, val, test


def drop_passthrough(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in _PASSTHROUGH if c in df.columns])


def add_user_lag_features(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fill_value = float(train[TARGET].median())
    log.info(f"Computing user lag features  (NaN fill = train median: {fill_value:.1f})")

    n_train = len(train)
    n_val = len(val)
    full = pd.concat([train, val, test], ignore_index=True)

    grp = full.groupby("username")[TARGET]
    full["user_lag1"] = grp.shift(1)
    full["user_rolling5_mean"] = grp.transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).mean()
    )

    full["user_lag1"] = full["user_lag1"].fillna(fill_value)
    full["user_rolling5_mean"] = full["user_rolling5_mean"].fillna(fill_value)

    log.info(
        f"  user_lag1 coverage          : {(full['user_lag1'] != fill_value).mean():.1%} of rows"
    )
    log.info(
        f"  user_rolling5_mean coverage : {(full['user_rolling5_mean'] != fill_value).mean():.1%} of rows"
    )

    train_new = full.iloc[:n_train].copy()
    val_new = full.iloc[n_train : n_train + n_val].copy()
    test_new = full.iloc[n_train + n_val :].copy()

    return train_new, val_new, test_new


def print_results(val_mae: float, test_mae: float):
    def _delta(actual, baseline):
        d = actual - baseline
        return f"+{d:.4f}" if d > 0 else f"{d:.4f}"

    log.info("╔══════════════════════════════════════════════════════╗")
    log.info("║  Phase 5 (Recovery) Results — MAE on original scale")
    log.info("╠══════════════════════════════════════════════════════╣")
    log.info(f"║  Val  MAE : {val_mae:>10.4f}  (baseline {BASELINE_VAL_MAE}  Δ {_delta(val_mae, BASELINE_VAL_MAE)})")
    log.info(f"║  Test MAE : {test_mae:>10.4f}  (baseline {BASELINE_TEST_MAE} Δ {_delta(test_mae, BASELINE_TEST_MAE)})")
    log.info("╚══════════════════════════════════════════════════════╝")


def export_feature_importance(
    clf: TabularPredictor,
    reg: TabularPredictor,
    test: pd.DataFrame,
    results_dir,
):
    log.info("Exporting feature importance for Phase 5 hurdle models …")

    test_clf = drop_passthrough(test).copy()
    test_clf["label_is_positive"] = (test_clf[TARGET] > 0).astype(int)
    test_clf = test_clf.drop(columns=[TARGET])

    fi_clf = clf.feature_importance(
        data=test_clf,
        num_shuffle_sets=FI_SHUFFLES,
        subsample_size=min(FI_SUBSAMPLE, len(test_clf)),
    ).sort_values("importance", ascending=False)
    fi_clf_path = results_dir / "feature_importance_classifier.csv"
    fi_clf.to_csv(fi_clf_path)
    log.info(f"Classifier feature importance saved → {fi_clf_path}")

    test_pos = test[test[TARGET] > 0].copy()
    if test_pos.empty:
        log.warning("No positive rows in test split; skipped regressor feature importance")
        return str(fi_clf_path), None

    test_reg = drop_passthrough(test_pos).copy()
    test_reg[TARGET] = np.log1p(test_reg[TARGET])
    fi_reg = reg.feature_importance(
        data=test_reg,
        num_shuffle_sets=FI_SHUFFLES,
        subsample_size=min(FI_SUBSAMPLE, len(test_reg)),
    ).sort_values("importance", ascending=False)
    fi_reg_path = results_dir / "feature_importance_regressor.csv"
    fi_reg.to_csv(fi_reg_path)
    log.info(f"Regressor feature importance saved → {fi_reg_path}")

    return str(fi_clf_path), str(fi_reg_path)


def main():
    run_dir = OUTPUT_DIR / OUTPUT_SUBDIR
    model_cls_path = run_dir / "model_classifier"
    model_reg_path = run_dir / "model_regressor"
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if not model_cls_path.exists() or not model_reg_path.exists():
        raise FileNotFoundError(
            "Saved Phase 5 models not found. Expected:\n"
            f"  - {model_cls_path}\n"
            f"  - {model_reg_path}"
        )

    log.info("╔══════════════════════════════════════════════════════╗")
    log.info(f"║  recover_phase5.py  |  subdir={OUTPUT_SUBDIR}")
    log.info("╚══════════════════════════════════════════════════════╝")

    train, val, test = load_splits()
    train, val, test = add_user_lag_features(train, val, test)

    log.info(f"Loading classifier: {model_cls_path}")
    clf = TabularPredictor.load(str(model_cls_path))
    log.info(f"Loading regressor : {model_reg_path}")
    reg = TabularPredictor.load(str(model_reg_path))

    def positive_class_probs(predictor: TabularPredictor, features: pd.DataFrame) -> np.ndarray:
        proba = predictor.predict_proba(features)
        class_labels = list(getattr(predictor, "class_labels", []))
        pos_label = 1 if 1 in class_labels else (class_labels[-1] if class_labels else 1)

        if isinstance(proba, pd.DataFrame):
            label_col = pos_label if pos_label in proba.columns else proba.columns[-1]
            return proba[label_col].values.astype(float)

        proba_np = np.asarray(proba)
        if proba_np.ndim == 1:
            return proba_np.astype(float)

        pos_idx = class_labels.index(pos_label) if pos_label in class_labels else -1
        return proba_np[:, pos_idx].astype(float)

    def hurdle_from_threshold(cls_prob: np.ndarray, reg_pred: np.ndarray, threshold: float) -> np.ndarray:
        cls_pred = (cls_prob >= threshold).astype(int)
        return np.where(cls_pred == 1, reg_pred, 0.0)

    val_features = drop_passthrough(val).drop(columns=[TARGET])
    test_features = drop_passthrough(test).drop(columns=[TARGET])

    val_cls_prob = positive_class_probs(clf, val_features)
    test_cls_prob = positive_class_probs(clf, test_features)
    val_reg_pred = np.clip(np.expm1(reg.predict(val_features).values), 0.0, None)
    test_reg_pred = np.clip(np.expm1(reg.predict(test_features).values), 0.0, None)

    default_threshold = float(getattr(clf, "decision_threshold", 0.5))
    grid_fixed = np.linspace(0.05, 0.95, 37)
    grid_quant = np.quantile(val_cls_prob, np.linspace(0.02, 0.98, 25))
    threshold_grid = np.unique(np.clip(np.concatenate(([default_threshold, 0.5], grid_fixed, grid_quant)), 1e-6, 1 - 1e-6))

    best_threshold = default_threshold
    best_val_preds = hurdle_from_threshold(val_cls_prob, val_reg_pred, best_threshold)
    best_val_mae = float(np.mean(np.abs(best_val_preds - val[TARGET].values)))

    for threshold in threshold_grid:
        cur_val_preds = hurdle_from_threshold(val_cls_prob, val_reg_pred, float(threshold))
        cur_val_mae = float(np.mean(np.abs(cur_val_preds - val[TARGET].values)))
        if cur_val_mae < best_val_mae:
            best_val_mae = cur_val_mae
            best_threshold = float(threshold)
            best_val_preds = cur_val_preds

    log.info(
        f"Hurdle threshold tuned for MAE on val: {best_threshold:.4f} "
        f"(default={default_threshold:.4f})"
    )

    val_preds = best_val_preds
    test_preds = hurdle_from_threshold(test_cls_prob, test_reg_pred, best_threshold)

    val_mae = float(np.mean(np.abs(val_preds - val[TARGET].values)))
    test_mae = float(np.mean(np.abs(test_preds - test[TARGET].values)))
    print_results(val_mae, test_mae)

    lb_cls = clf.leaderboard(
        drop_passthrough(test).drop(columns=[TARGET]).assign(
            label_is_positive=(test[TARGET] > 0).astype(int)
        ),
        silent=True,
    )
    out_cls = results_dir / "leaderboard_classifier.csv"
    lb_cls.to_csv(out_cls, index=False)
    log.info(f"Classifier leaderboard saved → {out_cls}")

    test_pos = test[test[TARGET] > 0]
    if not test_pos.empty:
        test_log = drop_passthrough(test_pos).copy()
        test_log[TARGET] = np.log1p(test_log[TARGET])
        lb_reg = reg.leaderboard(test_log, silent=True)
        out_reg = results_dir / "leaderboard_regressor.csv"
        lb_reg.to_csv(out_reg, index=False)
        log.info(f"Regressor leaderboard saved → {out_reg}  (scores on log scale)")
    else:
        log.warning("No positive rows in test split; skipped regressor leaderboard export")

    fi_clf_path, fi_reg_path = export_feature_importance(clf, reg, test, results_dir)

    metrics = {
        "phase": 5,
        "mode": "recovery_only",
        "eval_metric": EVAL_METRIC,
        "hurdle_threshold": best_threshold,
        "classifier_default_threshold": default_threshold,
        "val_mae": val_mae,
        "test_mae": test_mae,
        "baseline_val_mae": BASELINE_VAL_MAE,
        "baseline_test_mae": BASELINE_TEST_MAE,
        "delta_val": val_mae - BASELINE_VAL_MAE,
        "delta_test": test_mae - BASELINE_TEST_MAE,
        "feature_importance_classifier": fi_clf_path,
        "feature_importance_regressor": fi_reg_path,
        "fi_num_shuffle_sets": FI_SHUFFLES,
        "fi_subsample_size": FI_SUBSAMPLE,
        "output_subdir": OUTPUT_SUBDIR,
    }
    metrics_path = results_dir / "metrics_recovered.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"Recovered metrics saved → {metrics_path}")


if __name__ == "__main__":
    main()
