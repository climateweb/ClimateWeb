"""
improve.py — Iterative improvement experiments for engagement prediction.

Usage:
  AG_PHASE=1 python improve.py          # Fast Baseline (LightGBM + CatBoost)
  AG_PHASE=2 python improve.py          # + Log1p target transform
  AG_PHASE=4 python improve.py          # Phase 4A: TF-IDF text features
  AG_PHASE=4b python improve.py         # Phase 4B: Pre-computed embeddings (BERTopic)
  AG_PHASE=1 AG_TIME_LIMIT=1800 python improve.py   # override time budget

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
from pathlib import Path
from autogluon.tabular import TabularPredictor
from autogluon.features.generators import AutoMLPipelineFeatureGenerator
from sklearn.feature_extraction.text import TfidfVectorizer

from config import SPLITS_V2_DIR, OUTPUT_DIR, TARGET, EVAL_METRIC, PASSTHROUGH_COLS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Run configuration ─────────────────────────────────────────────────────────

PHASE            = os.environ.get("AG_PHASE", "1")  # Support "1", "2", "4", "4b", etc.
TIME_LIMIT       = int(os.environ.get("AG_TIME_LIMIT", "900"))    # 15 min default
TRAIN_SUBSAMPLE  = float(os.environ.get("AG_SUBSAMPLE", "0.20"))  # Phase 6: 20% of train for TFM benchmark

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


def print_results(phase: int, val_mae: float, test_mae: float):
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
    print_results(1, val_mae, test_mae)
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
    print_results(2, val_mae, test_mae)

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


def add_precomputed_embeddings(train: pd.DataFrame,
                               val: pd.DataFrame,
                               test: pd.DataFrame,
                               mode: str = "full") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Attach pre-computed embeddings to train/val/test by row order.

    mode="full": keep all embedding dimensions as emb_0..emb_{d-1}
    mode="single": compress each embedding vector into one scalar feature `emb_score`
    """
    embedding_path = Path(os.environ.get("AG_EMBEDDINGS_PATH", "../../bertopic_run/embeddings.npy"))
    if not embedding_path.exists():
        raise FileNotFoundError(
            f"Pre-computed embeddings not found at {embedding_path}. "
            "Set AG_EMBEDDINGS_PATH or generate embeddings first."
        )

    embeddings = np.load(embedding_path)
    log.info(f"  Embeddings loaded: shape {embeddings.shape}  (path: {embedding_path})")

    n_train = len(train)
    n_val = len(val)
    n_test = len(test)
    n_total = n_train + n_val + n_test
    n_emb = len(embeddings)

    if n_emb != n_total:
        log.warning(
            f"  Embedding count mismatch: {n_emb:,} embeddings vs {n_total:,} total rows. "
            f"Truncating/padding as needed."
        )
        if n_emb < n_total:
            pad = np.zeros((n_total - n_emb, embeddings.shape[1]), dtype=embeddings.dtype)
            embeddings = np.vstack([embeddings, pad])
        else:
            embeddings = embeddings[:n_total]

    emb_train = embeddings[:n_train]
    emb_val = embeddings[n_train: n_train + n_val]
    emb_test = embeddings[n_train + n_val:]

    if mode == "single":
        # One-feature representation: L2 norm per row
        train_feat = np.linalg.norm(emb_train, axis=1)
        val_feat = np.linalg.norm(emb_val, axis=1)
        test_feat = np.linalg.norm(emb_test, axis=1)

        train_new = train.reset_index(drop=True).copy()
        val_new = val.reset_index(drop=True).copy()
        test_new = test.reset_index(drop=True).copy()
        train_new["emb_score"] = train_feat
        val_new["emb_score"] = val_feat
        test_new["emb_score"] = test_feat
        log.info("  Compressed embeddings to 1 feature: emb_score (L2 norm)")
        return train_new, val_new, test_new

    if mode != "full":
        raise ValueError(f"Unsupported embedding mode: {mode} (expected 'full' or 'single')")

    emb_dim = embeddings.shape[1]
    emb_cols = [f"emb_{i}" for i in range(emb_dim)]

    train_new = pd.concat([train.reset_index(drop=True), pd.DataFrame(emb_train, columns=emb_cols)], axis=1)
    val_new = pd.concat([val.reset_index(drop=True), pd.DataFrame(emb_val, columns=emb_cols)], axis=1)
    test_new = pd.concat([test.reset_index(drop=True), pd.DataFrame(emb_test, columns=emb_cols)], axis=1)

    log.info(f"  Added {emb_dim} embedding dimensions as features")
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
    print_results(3, val_mae, test_mae)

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
    print_results(4, val_mae, test_mae)

    test_log = drop_passthrough(test, keep_text=True).copy()
    test_log[TARGET] = np.log1p(test_log[TARGET])
    results_dir.mkdir(parents=True, exist_ok=True)
    lb = predictor.leaderboard(test_log, silent=True)
    out = results_dir / "leaderboard.csv"
    lb.to_csv(out, index=False)
    log.info(f"Leaderboard saved → {out}  (scores on log scale)")
    log.info("\n" + lb[["model", "score_test", "score_val"]].to_string(index=False))


# ── Phase 4B: Pre-computed Embeddings ────────────────────────────────────────

def phase4_embeddings(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """
    Phase 4B: Use pre-computed embeddings (e.g., from BERTopic or other model).

    Loads embeddings.npy and aligns them with the train/val/test splits
    based on row order. The embedding vector becomes new numeric features
    (typically 768 dimensions for BERT-based models).

    This provides an alternative to TF-IDF text features (Phase 4A) by using
    semantic embeddings directly, potentially capturing deeper text semantics.

    Builds on Phase 3: log1p target + user lag features.
    """
    log.info("══ Phase 4B: Pre-computed Embeddings + User Lag + Log1p ══")

    train, val, test = add_precomputed_embeddings(train, val, test, mode="single")

    # Compute user lag features
    train, val, test = add_user_lag_features(train, val, test)

    run_dir     = OUTPUT_DIR / "improve_p4b" / "model"
    results_dir = OUTPUT_DIR / "improve_p4b" / "results"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Drop passthrough cols but keep embeddings
    train_log = drop_passthrough(train, keep_text=False).copy()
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

    val_mae  = compute_mae(predictor, val,  val[TARGET],  log_transform=True, keep_text=False)
    test_mae = compute_mae(predictor, test, test[TARGET], log_transform=True, keep_text=False)
    print_results(4, val_mae, test_mae)

    test_log = drop_passthrough(test, keep_text=False).copy()
    test_log[TARGET] = np.log1p(test_log[TARGET])
    results_dir.mkdir(parents=True, exist_ok=True)
    lb = predictor.leaderboard(test_log, silent=True)
    out = results_dir / "leaderboard.csv"
    lb.to_csv(out, index=False)
    log.info(f"Leaderboard saved → {out}  (scores on log scale)")
    log.info("\n" + lb[["model", "score_test", "score_val"]].to_string(index=False))


# ── Phase 5: Final Run ────────────────────────────────────────────────────────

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
    Phase 5: Final Run — Hurdle model with full AutoGluon model zoo.

    Feature set: Phase 3 exactly (log1p target + user lag features).
    tweet_text is NOT used — Phase 4A showed val/test divergence indicating
    the text features overfit to time-bound vocabulary, and the existing NLP
    columns (sentiment, dominant_emotion, rhetorical_style, …) already cover
    the text signal.

    Two-stage setup:
      1) Classifier predicts whether TARGET > 0
      2) Regressor predicts TARGET value on rows where TARGET > 0

    Both stages use best_quality_v150 (full model zoo, bagging + stacking)
    with the Phase 5 time budget split across the two stages.
    """
    log.info("══ Phase 5: Final Run — Hurdle + Full Model Zoo (best_quality_v150) ══")
    log.info(f"  Time budget : {TIME_LIMIT}s")
    log.info(f"  Features    : log1p target + user lag (no tweet_text)")
    log.info(f"  Models      : two-stage hurdle; each stage uses best_quality_v150")

    cls_time_limit = max(60, TIME_LIMIT // 2)
    reg_time_limit = max(60, TIME_LIMIT - cls_time_limit)

    run_hurdle_model(
        train,
        val,
        test,
        phase_id=5,
        output_subdir="improve_p5",
        classifier_fit_kwargs={"presets": "best_quality_v150"},
        regressor_fit_kwargs={"presets": "best_quality_v150"},
        classifier_time_limit=cls_time_limit,
        regressor_time_limit=reg_time_limit,
        clip_non_negative=True,
        show_leaderboard_tables=True,
    )


# ── Phase 6: Tabular Foundation Model Benchmark ──────────────────────────────

# Non-TFM model types to exclude so only foundation models run under extreme preset
_NON_TFM = ["GBM", "CAT", "XGB", "RF", "XT", "NN_TORCH", "FASTAI", "LR", "KNN"]


def phase6(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """
        Phase 6: Tabular Foundation Model (TFM) Benchmark with Hurdle model.

    Feature set: identical to Phase 5 (log1p target + user lag features, no tweet_text).

    Key differences from Phase 5:
        - Two-stage hurdle setup (classifier for TARGET>0, regressor for TARGET>0 rows).
        - Restricts BOTH stages to TFMs only via excluded_model_types + extreme preset.
      Available TFMs depend on installation:
        Standard AG v1.5  : FTTransformer, TabM
        + tabarena install : TabPFNv2, TabICL, Mitra, TabDPT
        (pip install autogluon.tabular[tabarena])
    - Subsamples the most recent TRAIN_SUBSAMPLE (default 20%) of train rows
      (chronological tail, not random). TFMs scale poorly to 1.47M rows;
      295K most-recent rows keeps run time manageable while giving TFMs the
      best historical context closest to the val/test distribution.
    - Disables bagging and stacking (one model instance per TFM type) in both stages.

    NOTE on comparability:
    Phase 6 trains on fewer rows than Phase 5, so MAE is not directly
    comparable as a like-for-like improvement. Treat it as a standalone
    TFM capability benchmark alongside Phase 5's GBM ensemble results.
    """
    log.info("══ Phase 6: TFM Benchmark + Hurdle Model ══")
    log.info(f"  Subsample   : most recent {TRAIN_SUBSAMPLE:.0%} of train  (override: AG_SUBSAMPLE=0.10)")
    log.info(f"  Models      : two-stage hurdle, both stages TFM-only (extreme + exclusions)")
    log.info(f"  Time budget : {TIME_LIMIT}s")

    train, val, test = add_user_lag_features(train, val, test)

    # Take the most recent TRAIN_SUBSAMPLE fraction of train (chronological tail).
    # train is already sorted oldest→newest from preprocess.py split_data().
    # This gives TFMs the most recent historical context and avoids mixing
    # future rows into past folds (no chronological leakage).
    n_sample = max(1, int(len(train) * TRAIN_SUBSAMPLE))
    train_sub = train.iloc[-n_sample:]
    log.info(f"  Train rows  : {n_sample:,} (most recent {TRAIN_SUBSAMPLE:.0%}) | val: {len(val):,} | test: {len(test):,} (full)")

    cls_time_limit = max(60, TIME_LIMIT // 2)
    reg_time_limit = max(60, TIME_LIMIT - cls_time_limit)

    tfm_fit_kwargs = {
        "presets": "extreme",
        "excluded_model_types": _NON_TFM,
        "num_bag_folds": 0,
        "num_stack_levels": 0,
    }

    run_hurdle_model(
        train_sub,
        val,
        test,
        phase_id=6,
        output_subdir="improve_p6",
        classifier_fit_kwargs=tfm_fit_kwargs,
        regressor_fit_kwargs=tfm_fit_kwargs,
        classifier_time_limit=cls_time_limit,
        regressor_time_limit=reg_time_limit,
        clip_non_negative=True,
        show_leaderboard_tables=True,
        apply_user_lag=False,
    )

# ── Phase 7: Hurdle Model ────────────────────────────────────────────────────────

def phase7(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """
    Phase 7: Two-stage Hurdle Model.

    Stage 1 (Classifier): predict whether TARGET is > 0 (binary).
    Stage 2 (Regressor): train only on rows with TARGET > 0 to predict value.

    Final prediction rule:
      if classifier predicts 0  -> prediction = 0
      if classifier predicts 1  -> prediction = regressor prediction (expm1 inverted)
    """
    log.info("══ Phase 7: Hurdle Model (Zero-vs-Positive + Positive Regressor) ══")
    run_hurdle_model(
        train,
        val,
        test,
        phase_id=7,
        output_subdir="improve_p7",
        classifier_fit_kwargs={
            "hyperparameters": FAST_HYPERPARAMS,
            "num_bag_folds": 5,
            "num_stack_levels": 1,
        },
        regressor_fit_kwargs={
            "hyperparameters": FAST_HYPERPARAMS,
            "num_bag_folds": 5,
            "num_stack_levels": 1,
        },
        classifier_time_limit=TIME_LIMIT,
        regressor_time_limit=TIME_LIMIT,
        clip_non_negative=False,
        show_leaderboard_tables=False,
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info(f"╔══════════════════════════════════════════════════════╗")
    log.info(f"║  improve.py  |  Phase {PHASE}  |  Budget {TIME_LIMIT}s")
    log.info(f"╚══════════════════════════════════════════════════════╝")

    train, val, test = load_splits()

    if PHASE in ("1", 1):
        phase1(train, val, test)
    elif PHASE in ("2", 2):
        phase2(train, val, test)
    elif PHASE in ("3", 3):
        phase3(train, val, test)
    elif PHASE in ("4", 4):
        phase4(train, val, test)
    elif PHASE in ("4b", "4B"):
        phase4_embeddings(train, val, test)
    elif PHASE in ("5", 5):
        phase5(train, val, test)
    elif PHASE in ("6", 6):
        phase6(train, val, test)
    elif PHASE in ("7", 7):
        phase7(train, val, test)
    else:
        raise ValueError(f"AG_PHASE={PHASE} is not implemented yet (valid: 1–7, 4b)")


if __name__ == "__main__":
    main()
