"""
config.py — Central configuration for the engagement prediction pipeline.
Edit only this file to change targets, paths, and model settings.

Paths are resolved automatically — no manual edits needed on the HPC.
"""
from pathlib import Path
import os as _os

# ─── Paths ────────────────────────────────────────────────────────────────────
# HPC workspace
_slurm_submit_dir = _os.environ.get("SLURM_SUBMIT_DIR")
_HPC_ROOT = Path(_slurm_submit_dir) if _slurm_submit_dir else None

# Auto-detect: use HPC paths if the workspace exists, otherwise fall back to local
#
# Dataset versions:
#   v1 (original)  : tweets_proactive_merged.parquet
#                    — no graph features; used for Phase 5A (final baseline without graph features)
#   v2 (enriched)  : tweets_proactive_merged_with_comm_type.parquet
#                    — adds Community_ID (Leiden) and cluster (Type I/II/III)
#                    — used for Phase 5B (full model zoo + graph) and Phase 6 (TFM benchmark)
if _HPC_ROOT.exists():
    DATA_PATH      = _HPC_ROOT / "data/tweets_proactive_merged_with_comm_type.parquet"
    OUTPUT_DIR     = _HPC_ROOT / "outputs"
    RAW_TWEETS_CSV = _HPC_ROOT / "data/tweet_final.csv"
else:
    DATA_PATH      = Path("data/tweets_proactive_merged_with_comm_type.parquet")
    OUTPUT_DIR     = Path("outputs")
    RAW_TWEETS_CSV = Path("data/tweet_final.csv")

SPLITS_DIR    = OUTPUT_DIR / "splits"       # Baseline splits (v1) — never overwrite
SPLITS_V2_DIR = OUTPUT_DIR / "splits_v2"   # Enriched splits for improve.py (Phase 5B + Phase 6)

# ─── AutoGluon settings ───────────────────────────────────────────────────────
# Override via environment variables set by submit.sh (--export):
#   AG_PRESETS     — "extreme" (H100, default) | "medium" (A100)
#   AG_TIME_LIMIT  — seconds; default 43200 (12 h for H100)
#
# 'extreme' preset enables all Tabular Foundation Models (Mitra, TabICL, TabDPT,
# TabM, TabPFNMix) on top of the full GBM/XGB/CAT/NN stack with bagging + stacking.
# Requires: pip install autogluon.tabular[tabarena]
PRESETS    = _os.environ.get("AG_PRESETS", "extreme")
TIME_LIMIT = int(_os.environ.get("AG_TIME_LIMIT", "43200"))  # default 12 h
NUM_GPUS   = int(_os.environ.get("AG_NUM_GPUS", "1"))  # override: AG_NUM_GPUS=0 for CPU-only runs

# Run-scoped output dirs — each preset gets its own subfolder so runs never overwrite each other
# Layout: outputs/<run_name>/model|results|shap
# AG_RUN_NAME overrides the folder name independently of the AutoGluon preset,
# e.g. AG_PRESETS=extreme AG_RUN_NAME=extreme_a100 → outputs/extreme_a100/
_RUN_NAME   = _os.environ.get("AG_RUN_NAME", PRESETS)
_RUN_DIR    = OUTPUT_DIR / _RUN_NAME
MODEL_DIR   = _RUN_DIR / "model"           # AutoGluon saves everything here
RESULTS_DIR = _RUN_DIR / "results"         # Leaderboard, metrics, Layer 1 & 3 plots
SHAP_DIR    = _RUN_DIR / "shap"            # Layer 2 SHAP outputs

# ─── Target ───────────────────────────────────────────────────────────────────
TARGET      = "retweet_count"         # Column to predict
# Data shows extreme right skew: mean=26, median=3, max=494,058
# MAE is used because:
#   - RMSLE not available in this AutoGluon version
#   - MAE is more robust to outliers than RMSE (not dominated by viral tweets)
#   - MAPE excluded: engagement_count can be 0, causing division-by-zero
EVAL_METRIC = "mean_absolute_error"

# ─── Column roles from schema ─────────────────────────────────────────────────

# Pure identifiers — never used as features
ID_COLS = ["tweet_id", "username"]

# Columns kept in splits_v2 for downstream feature engineering in improve.py.
# tweet_text is joined from RAW_TWEETS_CSV on tweet_id during _run_v2().
# All three are excluded from model features via drop_passthrough() in improve.py.
PASSTHROUGH_COLS = ["tweet_id", "username", "tweet_text"]

# Raw timestamp — parsed into time features, then dropped
TIMESTAMP_COL = "created_at"

# Other engagement metrics — drop to prevent data leakage
# (they are directly related to overall engagement and may leak label information)
LEAKAGE_COLS = [
    "like_count",
    "retweet_count",
    "reply_count",
    "reply_to_like_ratio",
    "engagement_count",
]

# Graph-derived community features — must be cast to string before any split is saved.
# community_id is an integer output from the Leiden algorithm; without explicit casting
# AutoGluon treats it as continuous numeric (implying community 100 > community 2),
# which is semantically wrong — community IDs are arbitrary labels with no ordinal meaning.
# cluster is float64 (1.0/2.0/3.0) with ~10% NaN — cast to string, NaN → "unknown".
COMMUNITY_COLS = ["community_id", "cluster"]

# Sparse NER columns (VARCHAR, often null) — converted to binary has_* flags
NER_SPARSE_COLS = [
    "ner_ordinal", "ner_quantity", "ner_percent", "ner_money", "ner_cardinal",
    "ner_date", "ner_time", "ner_event", "ner_fac", "ner_gpe", "ner_norp",
    "ner_loc", "ner_language", "ner_law", "ner_org", "ner_person",
    "ner_product", "ner_work_of_art",
]

# Categorical columns used in Layer 3 group-statistics analysis
CATEGORICAL_ANALYSIS_COLS = [
    "sentiment",
    "dominant_emotion",
    "topic",
    "theme",
    "rhetorical_style",
    "label_type",
    "label_consequences",
    "actor_type",
    "user_type",
    "cluster",        # graph community type (1/2/3 or "unknown")
    "community_id",   # Leiden community label (high cardinality)
]

# ─── Train / Val / Test split ─────────────────────────────────────────────────
SPLIT_BY_TIME = True    # True  → chronological split (preserves temporal order)
                        # False → random split
TRAIN_RATIO   = 0.70
VAL_RATIO     = 0.15
TEST_RATIO    = 0.15
RANDOM_SEED   = 42

# HYPERPARAMETERS = None → do NOT restrict model selection.
# The 'extreme' preset already defines the optimal model set and search space;
# overriding it would prevent foundation models (Mitra, TabICL, …) from running.
HYPERPARAMETERS = None

# ─── Analysis settings ────────────────────────────────────────────────────────
SHAP_SAMPLE_SIZE  = int(_os.environ.get("AG_SHAP_SAMPLE", "10000"))  # override: AG_SHAP_SAMPLE=1000 for CPU runs
SHAP_BACKGROUND   = 200     # Background dataset size for the SHAP explainer
TOP_N_FEATURES    = 20      # Features shown in importance & SHAP bar plots
