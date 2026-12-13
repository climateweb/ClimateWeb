"""
improve.py — Iterative improvement experiments for engagement prediction.

Usage:
  AG_PHASE=1  python improve.py          # Fast Baseline (LightGBM + CatBoost)
  AG_PHASE=2  python improve.py          # + Log1p target transform
  AG_PHASE=5a python improve.py          # Full zoo, NO graph features
  AG_PHASE=5b python improve.py          # Full zoo, WITH graph features
  AG_PHASE=6  python improve.py          # TFM benchmark
  AG_PHASE=1  AG_TIME_LIMIT=1800 python improve.py   # override time budget

Each phase:
  - Loads splits_v2/ (run AG_SPLITS_V2=1 python preprocess.py first)
  - Fits on train split only (not train+val)
  - Evaluates on val AND test
  - Reports MAE on the original engagement scale
  - Baseline to beat: Val MAE 22.91 / Test MAE 33.03  (best_v150 CatBoost)
"""

import logging
import os
import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from autogluon.features.generators import AutoMLPipelineFeatureGenerator
from sklearn.feature_extraction.text import TfidfVectorizer

from config import SPLITS_V2_DIR, OUTPUT_DIR, TARGET, EVAL_METRIC, PASSTHROUGH_COLS, COMMUNITY_COLS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Run configuration ─────────────────────────────────────────────────────────

PHASE            = os.environ.get("AG_PHASE", "1").lower()
TIME_LIMIT       = int(os.environ.get("AG_TIME_LIMIT", "900"))    # 15 min default
CHUNK_IDX        = int(os.environ.get("AG_CHUNK_INDEX", "0"))     # Phase 6: chronological chunk index (0-9)
_CHUNK_SIZE      = 10_000                                          # rows per chunk (matches TabPFN V2 limit)
_N_CHUNKS        = 10                                              # total chunks across most recent 100K rows

# Baseline reference — best_v150 CatBoost on chronological split
BASELINE_VAL_MAE  = 6.8847
BASELINE_TEST_MAE = 8.3800

# Restrict model zoo to LightGBM + CatBoost for all phases (fast iteration)
FAST_HYPERPARAMS = {
    "GBM": {},   # LightGBM
    "CAT": {},   # CatBoost
}

# Passthrough cols in splits_v2 — kept for Phase 3/4 feature engineering,
# must not be passed to AutoGluon as model inputs in Phases 1/2
_PASSTHROUGH = [c for c in PASSTHROUGH_COLS]  # tweet_id, username, tweet_text


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load splits_v2 — requires AG_SPLITS_V2=1 python preprocess.py to have run."""
    if not SPLITS_V2_DIR.exists():
        raise FileNotFoundError(
            f"splits_v2 not found at {SPLITS_V2_DIR}. "
            "Run: AG_SPLITS_V2=1 python preprocess.py"
        )
    log.info(f"Loading splits from: {SPLITS_V2_DIR}")
    train = pd.read_parquet(SPLITS_V2_DIR / "train.parquet")
    val   = pd.read_parquet(SPLITS_V2_DIR / "val.parquet")
    test  = pd.read_parquet(SPLITS_V2_DIR / "test.parquet")
    log.info(f"  train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")
    return train, val, test


def drop_passthrough(df: pd.DataFrame, keep_text: bool = False) -> pd.DataFrame:
    """Remove passthrough cols — they must not be used as model inputs.

    keep_text=True: retain tweet_text for AutoGluon text feature extraction
    (Phase 4A+). tweet_id and username are always dropped.
    """
    drop = ["tweet_id", "username"] if keep_text else _PASSTHROUGH
    return df.drop(columns=[c for c in drop if c in df.columns])


def compute_mae(predictor: TabularPredictor,
                data: pd.DataFrame,
                true_target: pd.Series,
                log_transform: bool = False,
                keep_text: bool = False) -> float:
    """
    Compute MAE on the original engagement scale.

    log_transform=True: predictor was trained on log1p(target), so predictions
    are in log space — apply expm1 before computing MAE to get original scale.
    """
    features = drop_passthrough(data, keep_text=keep_text).drop(columns=[TARGET])
    preds = predictor.predict(features)
    if log_transform:
        preds = np.expm1(preds)
    return float(np.mean(np.abs(preds.values - true_target.values)))


def print_results(phase: str, val_mae: float, test_mae: float):
    def _delta(actual, baseline):
        d = actual - baseline
        return f"+{d:.4f}" if d > 0 else f"{d:.4f}"

    log.info("╔══════════════════════════════════════════════════════╗")
    log.info(f"║  Phase {phase} Results — MAE on original engagement scale")
    log.info("╠══════════════════════════════════════════════════════╣")
    log.info(f"║  Val  MAE : {val_mae:>10.4f}  (baseline {BASELINE_VAL_MAE}  Δ {_delta(val_mae, BASELINE_VAL_MAE)})")
    log.info(f"║  Test MAE : {test_mae:>10.4f}  (baseline {BASELINE_TEST_MAE} Δ {_delta(test_mae, BASELINE_TEST_MAE)})")
    log.info("╚══════════════════════════════════════════════════════╝")


def save_leaderboard(predictor: TabularPredictor,
                     test_data: pd.DataFrame,
                     results_dir,
                     keep_text: bool = False):
    results_dir.mkdir(parents=True, exist_ok=True)
    lb = predictor.leaderboard(drop_passthrough(test_data, keep_text=keep_text), silent=True)
    out = results_dir / "leaderboard.csv"
    lb.to_csv(out, index=False)
    log.info(f"Leaderboard saved → {out}")
    log.info("\n" + lb[["model", "score_test", "score_val"]].to_string(index=False))


# ── Phase 1: Fast Baseline ────────────────────────────────────────────────────

def phase1(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """
    Fast Baseline — LightGBM + CatBoost, no target transformation.

    Establishes the performance ceiling of the fast model zoo on the same
    chronological splits, for direct comparison in Phases 2–4.
    """
    log.info("══ Phase 1: Fast Baseline (LightGBM + CatBoost) ══")

    run_dir     = OUTPUT_DIR / "improve_p1" / "model"
    results_dir = OUTPUT_DIR / "improve_p1" / "results"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_data = drop_passthrough(train)

    predictor = TabularPredictor(
        label=TARGET,
        eval_metric=EVAL_METRIC,
        path=str(run_dir),
        problem_type="regression",
        verbosity=2,
    ).fit(
        train_data=train_data,
        hyperparameters=FAST_HYPERPARAMS,
        time_limit=TIME_LIMIT,
        num_bag_folds=0,
        num_stack_levels=0,
    )

    val_mae  = compute_mae(predictor, val,  val[TARGET])
    test_mae = compute_mae(predictor, test, test[TARGET])
    print_results("1", val_mae, test_mae)
    save_leaderboard(predictor, test, results_dir)


# ── Phase 2: Log1p Target Transform ──────────────────────────────────────────

def phase2(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """
    Log1p target transformation.

    Applies np.log1p() to engagement_count before training so the model
    learns on a more normally-distributed target. Predictions are inverted
    with np.expm1() before computing MAE so results are on the original scale
    and directly comparable to the baseline (22.91 / 33.03).

    AutoGluon's internal leaderboard scores will be in log space — ignore them.
    The original-scale MAE printed by print_results() is the ground truth.
    """
    log.info("══ Phase 2: Log1p Target Transform ══")

    run_dir     = OUTPUT_DIR / "improve_p2" / "model"
    results_dir = OUTPUT_DIR / "improve_p2" / "results"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Apply log1p to target — copy so original dataframes stay unmodified
    train_log = drop_passthrough(train).copy()
    train_log[TARGET] = np.log1p(train_log[TARGET])

    predictor = TabularPredictor(
        label=TARGET,
        eval_metric=EVAL_METRIC,   # MAE — but internally on log scale
        path=str(run_dir),
        problem_type="regression",
        verbosity=2,
    ).fit(
        train_data=train_log,
        hyperparameters=FAST_HYPERPARAMS,
        time_limit=TIME_LIMIT,
        num_bag_folds=0,
        num_stack_levels=0,
    )

    # Evaluate on original scale: predict → expm1 → compare to raw target
    val_mae  = compute_mae(predictor, val,  val[TARGET],  log_transform=True)
    test_mae = compute_mae(predictor, test, test[TARGET], log_transform=True)
    print_results("2", val_mae, test_mae)

    # Save leaderboard with log-scaled test scores (for reference only)
    test_log = drop_passthrough(test).copy()
    test_log[TARGET] = np.log1p(test_log[TARGET])
    results_dir.mkdir(parents=True, exist_ok=True)
    lb = predictor.leaderboard(test_log, silent=True)
    out = results_dir / "leaderboard.csv"
    lb.to_csv(out, index=False)
    log.info(f"Leaderboard saved → {out}  (scores are on log scale — see results above for original-scale MAE)")
    log.info("\n" + lb[["model", "score_test", "score_val"]].to_string(index=False))


# ── Phase 3: Historical User Features (Rolling / Lag) ────────────────────────

def add_user_lag_features(train: pd.DataFrame,
                          val:   pd.DataFrame,
                          test:  pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compute per-user rolling/lag features in strict chronological order.

    Strategy:
      - Concatenate train → val → test (already in time order from splits_v2)
      - Group by username and use shift(1) so each row only sees PAST engagements
      - Re-split back to original sizes after feature computation

    Features added:
      user_lag1          — user's immediately previous engagement (or train median)
      user_rolling5_mean — mean of user's last 5 engagements (or train median)

    NaN fill uses the TRAIN median only (no leakage from val/test into fill value).
    """
    fill_value = float(train[TARGET].median())
    log.info(f"Computing user lag features  (NaN fill = train median: {fill_value:.1f})")

    n_train = len(train)
    n_val   = len(val)

    # Concatenate in chronological order — do NOT shuffle
    full = pd.concat([train, val, test], ignore_index=True)

    grp = full.groupby("username")[TARGET]

    full["user_lag1"]          = grp.shift(1)
    full["user_rolling5_mean"] = grp.transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).mean()
    )

    full["user_lag1"]          = full["user_lag1"].fillna(fill_value)
    full["user_rolling5_mean"] = full["user_rolling5_mean"].fillna(fill_value)

    log.info(
        f"  user_lag1 coverage          : {(full['user_lag1'] != fill_value).mean():.1%} of rows"
    )
    log.info(
        f"  user_rolling5_mean coverage : {(full['user_rolling5_mean'] != fill_value).mean():.1%} of rows"
    )

    train_new = full.iloc[:n_train].copy()
    val_new   = full.iloc[n_train : n_train + n_val].copy()
    test_new  = full.iloc[n_train + n_val :].copy()

    return train_new, val_new, test_new


def phase3(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """
    Phase 3: Historical User Features + Log1p target transform.

    Adds two per-user rolling/lag features computed in strict chronological
    order (no leakage). Builds on Phase 2 (log1p target).
    """
    log.info("══ Phase 3: User Lag Features + Log1p ══")

    train, val, test = add_user_lag_features(train, val, test)

    run_dir     = OUTPUT_DIR / "improve_p3" / "model"
    results_dir = OUTPUT_DIR / "improve_p3" / "results"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_log = drop_passthrough(train).copy()
    train_log[TARGET] = np.log1p(train_log[TARGET])

    predictor = TabularPredictor(
        label=TARGET,
        eval_metric=EVAL_METRIC,
        path=str(run_dir),
        problem_type="regression",
        verbosity=2,
    ).fit(
        train_data=train_log,
        hyperparameters=FAST_HYPERPARAMS,
        time_limit=TIME_LIMIT,
        num_bag_folds=0,
        num_stack_levels=0,
    )

    val_mae  = compute_mae(predictor, val,  val[TARGET],  log_transform=True)
    test_mae = compute_mae(predictor, test, test[TARGET], log_transform=True)
    print_results("3", val_mae, test_mae)

    test_log = drop_passthrough(test).copy()
    test_log[TARGET] = np.log1p(test_log[TARGET])
    results_dir.mkdir(parents=True, exist_ok=True)
    lb = predictor.leaderboard(test_log, silent=True)
    out = results_dir / "leaderboard.csv"
    lb.to_csv(out, index=False)
    log.info(f"Leaderboard saved → {out}  (scores on log scale — see results above for original-scale MAE)")
    log.info("\n" + lb[["model", "score_test", "score_val"]].to_string(index=False))


# ── Phase 4A: TF-IDF / N-gram Text Features ──────────────────────────────────

def phase4(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """
    Phase 4A: Raw tweet_text added as an AutoGluon text feature.

    tweet_text is already present in splits_v2 — no extra join needed.
    tweet_id and username are still excluded; tweet_text is kept and passed
    to AutoGluon, which auto-detects it as a text column and applies n-gram /
    TF-IDF feature extraction (no transformers — those require neural net models
    which are excluded by FAST_HYPERPARAMS).

    Builds on Phase 3: log1p target + user lag features.
    """
    log.info("══ Phase 4A: TF-IDF Text Features + User Lag + Log1p ══")

    if "tweet_text" not in train.columns:
        raise RuntimeError(
            "tweet_text not found in splits_v2. "
            "Re-run: AG_SPLITS_V2=1 python preprocess.py"
        )
    log.info(f"  tweet_text coverage: {train['tweet_text'].notna().mean():.1%} of train rows")

    train, val, test = add_user_lag_features(train, val, test)

    run_dir     = OUTPUT_DIR / "improve_p4" / "model"
    results_dir = OUTPUT_DIR / "improve_p4" / "results"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Keep tweet_text — drop only tweet_id and username
    train_log = drop_passthrough(train, keep_text=True).copy()
    train_log[TARGET] = np.log1p(train_log[TARGET])

    # Cap TF-IDF vocabulary to prevent OOM on 1.4 M rows.
    # AutoGluon's default (10 000) triggers OOM; pass a custom vectorizer with
    # max_features=2000 via the `vectorizer` argument.
    text_fg = AutoMLPipelineFeatureGenerator(
        vectorizer=TfidfVectorizer(max_features=2000, sublinear_tf=True)
    )

    predictor = TabularPredictor(
        label=TARGET,
        eval_metric=EVAL_METRIC,
        path=str(run_dir),
        problem_type="regression",
        verbosity=2,
    ).fit(
        train_data=train_log,
        hyperparameters=FAST_HYPERPARAMS,
        feature_generator=text_fg,
        time_limit=TIME_LIMIT,
        num_bag_folds=0,
        num_stack_levels=0,
    )

    val_mae  = compute_mae(predictor, val,  val[TARGET],  log_transform=True, keep_text=True)
    test_mae = compute_mae(predictor, test, test[TARGET], log_transform=True, keep_text=True)
    print_results("4A", val_mae, test_mae)

    test_log = drop_passthrough(test, keep_text=True).copy()
    test_log[TARGET] = np.log1p(test_log[TARGET])
    results_dir.mkdir(parents=True, exist_ok=True)
    lb = predictor.leaderboard(test_log, silent=True)
    out = results_dir / "leaderboard.csv"
    lb.to_csv(out, index=False)
    log.info(f"Leaderboard saved → {out}  (scores on log scale)")
    log.info("\n" + lb[["model", "score_test", "score_val"]].to_string(index=False))


# ── Phase 5A: Final Run WITHOUT Graph Features ───────────────────────────────

def _drop_graph_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Drop community_id and cluster so Phase 5A trains without graph features."""
    to_drop = [c for c in COMMUNITY_COLS if c in df.columns]
    if to_drop:
        df = df.drop(columns=to_drop)
    return df


def run_hurdle_model(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    *,
    phase_id: int,
    output_subdir: str,
    classifier_fit_kwargs: dict,
    regressor_fit_kwargs: dict,
    classifier_time_limit: int,
    regressor_time_limit: int,
    clip_non_negative: bool,
    show_leaderboard_tables: bool,
    apply_user_lag: bool = True,
):
    """Shared two-stage hurdle pipeline used by Phase 5 and Phase 7."""
    if apply_user_lag:
        train, val, test = add_user_lag_features(train, val, test)

    run_dir_cls = OUTPUT_DIR / output_subdir / "model_classifier"
    run_dir_reg = OUTPUT_DIR / output_subdir / "model_regressor"
    results_dir = OUTPUT_DIR / output_subdir / "results"
    run_dir_cls.mkdir(parents=True, exist_ok=True)
    run_dir_reg.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # ---------- Stage 1: Binary classifier (TARGET > 0) ----------
    train_clf = drop_passthrough(train).copy()
    train_clf["label_is_positive"] = (train_clf[TARGET] > 0).astype(int)
    train_clf = train_clf.drop(columns=[TARGET])

    clf = TabularPredictor(
        label="label_is_positive",
        eval_metric="f1",
        path=str(run_dir_cls),
        problem_type="binary",
        verbosity=2,
    ).fit(
        train_data=train_clf,
        time_limit=classifier_time_limit,
        **classifier_fit_kwargs,
    )

    # ---------- Stage 2: Regressor on positive rows only ----------
    train_pos = train[train[TARGET] > 0]
    if train_pos.empty:
        raise RuntimeError(f"Phase {phase_id} cannot train regressor: no rows with {TARGET} > 0 in train split")

    train_reg = drop_passthrough(train_pos).copy()
    train_reg[TARGET] = np.log1p(train_reg[TARGET])

    reg = TabularPredictor(
        label=TARGET,
        eval_metric=EVAL_METRIC,
        path=str(run_dir_reg),
        problem_type="regression",
        verbosity=2,
    ).fit(
        train_data=train_reg,
        time_limit=regressor_time_limit,
        **regressor_fit_kwargs,
    )

    def _positive_class_probs(predictor: TabularPredictor, features: pd.DataFrame) -> np.ndarray:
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

    def _hurdle_from_threshold(cls_prob: np.ndarray, reg_pred: np.ndarray, threshold: float) -> np.ndarray:
        cls_pred = (cls_prob >= threshold).astype(int)
        return np.where(cls_pred == 1, reg_pred, 0.0)

    val_features = drop_passthrough(val).drop(columns=[TARGET])
    test_features = drop_passthrough(test).drop(columns=[TARGET])

    val_cls_prob = _positive_class_probs(clf, val_features)
    test_cls_prob = _positive_class_probs(clf, test_features)

    val_reg_pred = np.expm1(reg.predict(val_features).values)
    test_reg_pred = np.expm1(reg.predict(test_features).values)
    if clip_non_negative:
        val_reg_pred = np.clip(val_reg_pred, 0.0, None)
        test_reg_pred = np.clip(test_reg_pred, 0.0, None)

    default_threshold = float(getattr(clf, "decision_threshold", 0.5))
    grid_fixed = np.linspace(0.05, 0.95, 37)
    grid_quant = np.quantile(val_cls_prob, np.linspace(0.02, 0.98, 25))
    threshold_grid = np.unique(np.clip(np.concatenate(([default_threshold, 0.5], grid_fixed, grid_quant)), 1e-6, 1 - 1e-6))

    best_threshold = default_threshold
    best_val_preds = _hurdle_from_threshold(val_cls_prob, val_reg_pred, best_threshold)
    best_val_mae = float(np.mean(np.abs(best_val_preds - val[TARGET].values)))

    for threshold in threshold_grid:
        cur_val_preds = _hurdle_from_threshold(val_cls_prob, val_reg_pred, float(threshold))
        cur_val_mae = float(np.mean(np.abs(cur_val_preds - val[TARGET].values)))
        if cur_val_mae < best_val_mae:
            best_val_mae = cur_val_mae
            best_threshold = float(threshold)
            best_val_preds = cur_val_preds

    log.info(
        f"  Hurdle threshold tuned for MAE on val: {best_threshold:.4f} "
        f"(default={default_threshold:.4f})"
    )

    val_preds = best_val_preds
    test_preds = _hurdle_from_threshold(test_cls_prob, test_reg_pred, best_threshold)

    val_mae = float(np.mean(np.abs(val_preds - val[TARGET].values)))
    test_mae = float(np.mean(np.abs(test_preds - test[TARGET].values)))
    print_results(phase_id, val_mae, test_mae)

    lb_cls = clf.leaderboard(
        drop_passthrough(test).drop(columns=[TARGET]).assign(
            label_is_positive=(test[TARGET] > 0).astype(int)
        ),
        silent=True,
    )
    out_cls = results_dir / "leaderboard_classifier.csv"
    lb_cls.to_csv(out_cls, index=False)
    log.info(f"Classifier leaderboard saved → {out_cls}")
    if show_leaderboard_tables:
        log.info("\n" + lb_cls[["model", "score_test", "score_val"]].to_string(index=False))

    test_pos = test[test[TARGET] > 0]
    if not test_pos.empty:
        test_log = drop_passthrough(test_pos).copy()
        test_log[TARGET] = np.log1p(test_log[TARGET])
        lb_reg = reg.leaderboard(test_log, silent=True)
        out_reg = results_dir / "leaderboard_regressor.csv"
        lb_reg.to_csv(out_reg, index=False)
        log.info(f"Regressor leaderboard saved → {out_reg}  (scores on log scale)")
        if show_leaderboard_tables:
            log.info("\n" + lb_reg[["model", "score_test", "score_val"]].to_string(index=False))
    else:
        log.warning("No positive rows in test split; skipped regressor leaderboard export")


def phase5(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """
    Phase 5A: Final Run WITHOUT graph features — ablation baseline.

    Feature set: log1p target + user lag features. community_id and cluster
    are explicitly dropped so this run measures the best possible MAE without
    any graph/community structure. Phase 5B adds them back for comparison.

    tweet_text is NOT used — Phase 4A showed val/test divergence.

    CRITICAL — no train+val merge:
    AutoGluon's best_quality uses random k-fold bagging internally. Merging
    train and val would randomly scatter future rows into past training folds,
    destroying the chronological integrity of the split.
    """
    log.info("══ Phase 5A: Final Run — NO Graph Features (best_quality_v150) ══")
    log.info(f"  Time budget : {TIME_LIMIT}s")
    log.info(f"  Features    : log1p target + user lag (no tweet_text, NO graph)")
    log.info(f"  Dropped     : {COMMUNITY_COLS}")
    log.info(f"  Models      : full AutoGluon zoo, bagging + stacking enabled")

    cls_time_limit = max(60, TIME_LIMIT // 2)
    reg_time_limit = max(60, TIME_LIMIT - cls_time_limit)

    run_dir     = OUTPUT_DIR / "improve_p5a" / "model"
    results_dir = OUTPUT_DIR / "improve_p5a" / "results"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_log = _drop_graph_cols(drop_passthrough(train)).copy()
    train_log[TARGET] = np.log1p(train_log[TARGET])

    predictor = TabularPredictor(
        label=TARGET,
        eval_metric=EVAL_METRIC,
        path=str(run_dir),
        problem_type="regression",
        verbosity=2,
    ).fit(
        train_data=train_log,
        presets="best_quality_v150",
        time_limit=TIME_LIMIT,
    )

    val_clean  = _drop_graph_cols(drop_passthrough(val))
    test_clean = _drop_graph_cols(drop_passthrough(test))
    val_mae  = compute_mae(predictor, val_clean,  val[TARGET],  log_transform=True)
    test_mae = compute_mae(predictor, test_clean, test[TARGET], log_transform=True)
    print_results("5A", val_mae, test_mae)

    test_log = test_clean.copy()
    test_log[TARGET] = np.log1p(test[TARGET].values)
    results_dir.mkdir(parents=True, exist_ok=True)
    lb = predictor.leaderboard(test_log, silent=True)
    out = results_dir / "leaderboard.csv"
    lb.to_csv(out, index=False)
    log.info(f"Leaderboard saved → {out}  (scores on log scale — see results above for original-scale MAE)")
    log.info("\n" + lb[["model", "score_test", "score_val"]].to_string(index=False))


# ── Phase 5B: Final Run WITH Graph Features ──────────────────────────────────

def phase5b(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """
    Phase 5B: Final Run WITH graph features — measures graph contribution.

    Identical to Phase 5A except community_id and cluster are KEPT as
    categorical features. Comparing 5A vs 5B MAE gives a clean ablation
    of the graph feature contribution.
    """
    log.info("══ Phase 5B: Final Run — WITH Graph Features (best_quality_v150) ══")
    log.info(f"  Time budget : {TIME_LIMIT}s")
    log.info(f"  Features    : log1p target + user lag + community_id + cluster")
    log.info(f"  Models      : full AutoGluon zoo, bagging + stacking enabled")

    # Verify graph features are present
    for col in COMMUNITY_COLS:
        if col not in train.columns:
            raise RuntimeError(
                f"Graph feature '{col}' not found in splits. "
                "Re-run: AG_SPLITS_V2=1 python preprocess.py with the v2 dataset."
            )
        log.info(f"  {col}: dtype={train[col].dtype}, unique={train[col].nunique()}")

    train, val, test = add_user_lag_features(train, val, test)

    run_dir     = OUTPUT_DIR / "improve_p5b" / "model"
    results_dir = OUTPUT_DIR / "improve_p5b" / "results"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_log = drop_passthrough(train).copy()
    train_log[TARGET] = np.log1p(train_log[TARGET])

    predictor = TabularPredictor(
        label=TARGET,
        eval_metric=EVAL_METRIC,
        path=str(run_dir),
        problem_type="regression",
        verbosity=2,
    ).fit(
        train_data=train_log,
        presets="best_quality_v150",
        time_limit=TIME_LIMIT,
    )

    val_mae  = compute_mae(predictor, val,  val[TARGET],  log_transform=True)
    test_mae = compute_mae(predictor, test, test[TARGET], log_transform=True)
    print_results("5B", val_mae, test_mae)

    test_log = drop_passthrough(test).copy()
    test_log[TARGET] = np.log1p(test_log[TARGET])
    results_dir.mkdir(parents=True, exist_ok=True)
    lb = predictor.leaderboard(test_log, silent=True)
    out = results_dir / "leaderboard.csv"
    lb.to_csv(out, index=False)
    log.info(f"Leaderboard saved → {out}  (scores on log scale — see results above for original-scale MAE)")
    log.info("\n" + lb[["model", "score_test", "score_val"]].to_string(index=False))

# ── Phase 6: Tabular Foundation Model Benchmark ──────────────────────────────

# Non-TFM model types to exclude so only foundation models run under extreme preset.
# GBM_PREP is LightGBM with feature preprocessing — must be listed separately from GBM.
_NON_TFM = ["GBM", "GBM_PREP", "CAT", "XGB", "RF", "XT", "NN_TORCH", "FASTAI", "LR", "KNN"]


def phase6(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """
    Phase 6: Tabular Foundation Model (TFM) Benchmark — Chronological Ensemble.

    Architecture: 10 parallel jobs, each training on a different 10K-row
    chronological chunk from the most recent 100K rows of train. Predictions
    are averaged by aggregate_p6.py to form the ensemble.

    Why chronological chunks (not random seeds):
    - Lag features (user_lag1, user_rolling5_mean) are computed from the full
      train+val+test sequence. Random sampling would mix old and new rows,
      making the lag values meaningless for rows pulled out of order.
    - Chronological slicing preserves temporal continuity: each chunk is a
      contiguous block of the most recent tweets, so lag features are valid.

    Why 10K rows per chunk:
    - TabPFN V2 has ag.max_rows=10000 hard limit (checked on training rows
      AFTER AutoGluon's internal 5% holdout split, i.e. 9,500 < 10,000).
    - TabM trains in ~3 min on 10K rows — fits easily in 30 min wall time.

    Chunk indexing (AG_CHUNK_INDEX=0..9):
    - chunk 0: train.iloc[-10000:]           (most recent 10K)
    - chunk 1: train.iloc[-20000:-10000]
    - ...
    - chunk 9: train.iloc[-100000:-90000]    (oldest of the 10 chunks)

    Lag features are computed on the FULL train+val+test BEFORE slicing,
    so each chunk correctly inherits the user history from all prior tweets.

    Output per chunk:
    - Model: outputs/improve_p6/chunk_{idx}/model/
    - Predictions: outputs/improve_p6/preds/val_chunk_{idx}.csv
                   outputs/improve_p6/preds/test_chunk_{idx}.csv
    Run aggregate_p6.py after all 10 chunks complete to get ensemble MAE.
    """
    log.info("══ Phase 6: TFM Benchmark — Chronological Chunk ══")
    log.info(f"  Chunk index : {CHUNK_IDX} / {_N_CHUNKS - 1}  (size {_CHUNK_SIZE:,} rows each)")
    log.info(f"  Models      : extreme preset, non-TFM types excluded")
    log.info(f"  Time budget : {TIME_LIMIT}s")

    # Compute lag features on full sequence FIRST to preserve chronological integrity
    train, val, test = add_user_lag_features(train, val, test)

    # Slice chronological chunk: chunk 0 = most recent 10K, chunk 9 = oldest of 100K window
    start = -(CHUNK_IDX + 1) * _CHUNK_SIZE
    end   = -CHUNK_IDX * _CHUNK_SIZE if CHUNK_IDX > 0 else None
    train_chunk = train.iloc[start:end].copy()
    log.info(f"  Train rows  : {len(train_chunk):,} | val: {len(val):,} | test: {len(test):,}")

    run_dir   = OUTPUT_DIR / "improve_p6" / f"chunk_{CHUNK_IDX}" / "model"
    preds_dir = OUTPUT_DIR / "improve_p6" / "preds"
    run_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    train_log = drop_passthrough(train_chunk).copy()
    train_log[TARGET] = np.log1p(train_log[TARGET])

    predictor = TabularPredictor(
        label=TARGET,
        eval_metric=EVAL_METRIC,
        path=str(run_dir),
        problem_type="regression",
        verbosity=2,
    ).fit(
        train_data=train_log,
        presets="extreme",
        excluded_model_types=_NON_TFM,
        num_bag_folds=0,
        num_stack_levels=0,
        time_limit=TIME_LIMIT,
    )

    # Predict and evaluate on original scale
    val_feat  = drop_passthrough(val).drop(columns=[TARGET])
    test_feat = drop_passthrough(test).drop(columns=[TARGET])
    val_preds  = np.expm1(predictor.predict(val_feat).values)
    test_preds = np.expm1(predictor.predict(test_feat).values)

    val_mae  = float(np.mean(np.abs(val_preds  - val[TARGET].values)))
    test_mae = float(np.mean(np.abs(test_preds - test[TARGET].values)))
    print_results(f"6 chunk {CHUNK_IDX}", val_mae, test_mae)

    # Save predictions for aggregation by aggregate_p6.py
    pd.DataFrame({"pred": val_preds}).to_csv(
        preds_dir / f"val_chunk_{CHUNK_IDX}.csv", index=False)
    pd.DataFrame({"pred": test_preds}).to_csv(
        preds_dir / f"test_chunk_{CHUNK_IDX}.csv", index=False)
    log.info(f"  Predictions saved -> {preds_dir}/")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info(f"╔══════════════════════════════════════════════════════╗")
    log.info(f"║  improve.py  |  Phase {PHASE}  |  Budget {TIME_LIMIT}s")
    log.info(f"╚══════════════════════════════════════════════════════╝")

    train, val, test = load_splits()

    if PHASE == "1":
        phase1(train, val, test)
    elif PHASE == "2":
        phase2(train, val, test)
    elif PHASE == "3":
        phase3(train, val, test)
    elif PHASE == "4":
        phase4(train, val, test)
    elif PHASE in ("5", "5a"):
        phase5(train, val, test)
    elif PHASE == "5b":
        phase5b(train, val, test)
    elif PHASE == "6":
        phase6(train, val, test)
    else:
        raise ValueError(f"AG_PHASE={PHASE} is not implemented (valid: 1, 2, 3, 4, 5a, 5b, 6)")


if __name__ == "__main__":
    main()
