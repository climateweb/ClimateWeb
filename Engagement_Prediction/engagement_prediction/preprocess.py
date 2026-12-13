"""
preprocess.py — Data loading, feature engineering, and train/val/test splitting.

Run this FIRST before train.py.

What it does:
  1. Load raw tweet data (.parquet or .csv)
  2. Extract time features from created_at
  3. Convert sparse NER VARCHAR columns → binary has_* flags
  4. Drop ID columns and leakage columns
  5. Split into train / val / test (chronological by default)
  6. Save splits to outputs/splits/
"""

import logging
import os
import pandas as pd
import numpy as np
from pathlib import Path

from config import (
    DATA_PATH, SPLITS_DIR, SPLITS_V2_DIR, RAW_TWEETS_CSV, TARGET,
    ID_COLS, TIMESTAMP_COL, LEAKAGE_COLS, NER_SPARSE_COLS,
    PASSTHROUGH_COLS, SPLIT_BY_TIME, TRAIN_RATIO, VAL_RATIO, RANDOM_SEED,
    COMMUNITY_COLS,
)

# Set AG_SPLITS_V2=1 to produce splits_v2/ with passthrough cols (tweet_id,
# username, tweet_text) retained for use by improve.py.
# Default (0) reproduces the original baseline splits unchanged.
_V2 = os.environ.get("AG_SPLITS_V2", "0") == "1"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─── Step 1: Load ─────────────────────────────────────────────────────────────

def load_data(path: Path) -> pd.DataFrame:
    log.info(f"Loading data from: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path, low_memory=False)
    else:
        raise ValueError(f"Unsupported format '{suffix}'. Use .parquet or .csv")
    log.info(f"Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


# ─── Step 2: Feature engineering ──────────────────────────────────────────────

def engineer_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Parse created_at and extract cyclical / categorical time signals."""
    if TIMESTAMP_COL not in df.columns:
        log.warning(f"Column '{TIMESTAMP_COL}' not found — skipping time features")
        return df

    log.info("Extracting time features from created_at")
    dt = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce", utc=True)

    df["hour_of_day"]   = dt.dt.hour                           # 0–23
    df["day_of_week"]   = dt.dt.dayofweek                      # 0=Mon, 6=Sun
    df["month"]         = dt.dt.month                          # 1–12
    df["year"]          = dt.dt.year
    df["is_weekend"]    = (dt.dt.dayofweek >= 5).astype(int)   # Sat/Sun = 1
    df["is_peak_hours"] = dt.dt.hour.isin(range(8, 22)).astype(int)  # 8am–10pm

    df.drop(columns=[TIMESTAMP_COL], inplace=True)
    return df


def engineer_ner_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert sparse NER VARCHAR columns to binary presence flags.

    Original columns store entity strings (e.g. 'Paris, France') or are null.
    We only care whether an entity type appears at all, not its value.
    Original columns are dropped after conversion.
    """
    existing = [c for c in NER_SPARSE_COLS if c in df.columns]
    if not existing:
        return df

    log.info(f"Converting {len(existing)} sparse NER columns → binary has_* flags")
    for col in existing:
        df[f"has_{col}"] = (
            df[col].notna() & (df[col].astype(str).str.strip() != "")
        ).astype(int)
    df.drop(columns=existing, inplace=True)
    return df


def fix_boolean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert boolean-like columns to int (AutoGluon prefers 0/1).

    Two cases found in the real data:
    1. emotion_* columns  → actual Python bool dtype  → handled by select_dtypes
    2. 'verified' column  → object dtype storing the strings 'True'/'False'/None
                          → select_dtypes misses it; needs explicit mapping
    """
    # Case 1: proper bool dtype (emotion_anger, emotion_joy, …)
    bool_cols = df.select_dtypes(include="bool").columns.tolist()
    if bool_cols:
        log.info(f"Converting {len(bool_cols)} bool columns to int")
        df[bool_cols] = df[bool_cols].astype(int)

    # Case 2: 'verified' stored as object strings 'True'/'False' with ~90k nulls
    if "verified" in df.columns and df["verified"].dtype == object:
        log.info("Converting 'verified' (object strings) → int, filling nulls with 0")
        df["verified"] = (
            df["verified"]
            .map({"True": 1, "False": 0, True: 1, False: 0})
            .fillna(0)
            .astype(int)
        )

    return df


def cast_community_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cast community_id and cluster to string so AutoGluon treats them as
    categorical, not numeric.

    community_id is an int64 output from the Leiden algorithm.  Without
    this cast AutoGluon infers it as a continuous numeric feature, implying
    an ordinal relationship (community 100 > community 2) that does not exist
    — community labels are arbitrary identifiers with no magnitude meaning.

    cluster is float64 (1.0 / 2.0 / 3.0) with ~10% NaN for users not
    assigned to a community type.  NaN is filled with "unknown" before
    casting to string so AutoGluon sees a clean categorical without missing
    values.  The float values are converted to clean integers ("1", "2", "3")
    rather than "1.0" etc.

    Columns not present in df (e.g. old dataset without graph features) are
    silently skipped so the function is safe to call on any split.
    """
    present = [c for c in COMMUNITY_COLS if c in df.columns]
    if not present:
        return df
    log.info(f"Casting community cols to string (categorical): {present}")
    for col in present:
        if df[col].isna().any():
            n_null = df[col].isna().sum()
            log.info(f"  {col}: filling {n_null:,} NaN with 'unknown'")
            df[col] = df[col].fillna("unknown")
        # Convert float like 1.0 → "1", int like 3406 → "3406"
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].apply(lambda x: str(int(x)) if x != "unknown" else x)
        else:
            df[col] = df[col].astype(str)
    return df


# ─── Step 3: Clean ────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame, keep_cols: list | None = None) -> pd.DataFrame:
    """Drop identifiers, leakage columns, and rows with missing target.

    keep_cols: columns to exempt from the ID_COLS drop (e.g. passthrough cols
               that will be used for feature engineering but not as model inputs).
    """
    keep_cols = keep_cols or []
    # Drop ID columns — they are not predictive (unless explicitly kept)
    drop_ids = [c for c in ID_COLS if c in df.columns and c not in keep_cols]
    if drop_ids:
        log.info(f"Dropping ID columns: {drop_ids}")
        df.drop(columns=drop_ids, inplace=True)

    # Drop leakage columns — but never drop the active target column
    drop_leakage = [c for c in LEAKAGE_COLS if c in df.columns and c != TARGET]
    if drop_leakage:
        log.info(f"Dropping leakage columns: {drop_leakage}")
        df.drop(columns=drop_leakage, inplace=True)

    # Drop rows where target is null
    n_before = len(df)
    df = df.dropna(subset=[TARGET])
    dropped = n_before - len(df)
    if dropped:
        log.warning(f"Dropped {dropped:,} rows with null target")

    log.info(f"Clean dataset: {len(df):,} rows × {len(df.columns)} columns")
    return df


# ─── Step 4: Split ────────────────────────────────────────────────────────────

def split_data(df: pd.DataFrame):
    """
    Split into train / val / test.

    Chronological split (SPLIT_BY_TIME=True) is strongly recommended for
    Twitter data — it avoids leaking future information into training.
    """
    if SPLIT_BY_TIME and {"year", "month", "hour_of_day"}.issubset(df.columns):
        log.info("Using chronological split (train → val → test by time)")
        df = df.sort_values(
            ["year", "month", "day_of_week", "hour_of_day"],
            na_position="first",
        ).reset_index(drop=True)
    else:
        log.info("Using random split")
        df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    n       = len(df)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    train = df.iloc[:n_train]
    val   = df.iloc[n_train : n_train + n_val]
    test  = df.iloc[n_train + n_val :]

    log.info(
        f"Split sizes → train: {len(train):,} | val: {len(val):,} | test: {len(test):,}"
    )
    return train, val, test


# ─── Main ─────────────────────────────────────────────────────────────────────

def run():
    if _V2:
        _run_v2()
    else:
        _run_v1()


def _run_v1():
    """Original baseline preprocessing — saves to splits/. Never modified."""
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data(DATA_PATH)
    df = engineer_time_features(df)
    df = engineer_ner_features(df)
    df = fix_boolean_columns(df)
    df = cast_community_features(df)
    df = clean_data(df)

    train, val, test = split_data(df)

    train.to_parquet(SPLITS_DIR / "train.parquet", index=False)
    val.to_parquet(  SPLITS_DIR / "val.parquet",   index=False)
    test.to_parquet( SPLITS_DIR / "test.parquet",  index=False)

    log.info(f"Splits saved to: {SPLITS_DIR}/")
    log.info("Next step: python train.py")


def _run_v2():
    """V2 preprocessing — identical to v1 but retains passthrough cols
    (tweet_id, username, tweet_text) for use in improve.py.
    Saves to splits_v2/ so baseline splits remain untouched.
    """
    SPLITS_V2_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data(DATA_PATH)
    df = engineer_time_features(df)
    df = engineer_ner_features(df)
    df = fix_boolean_columns(df)
    df = cast_community_features(df)

    # Determine which passthrough cols actually exist in the raw data
    present_passthrough = [c for c in PASSTHROUGH_COLS if c in df.columns]
    missing = set(PASSTHROUGH_COLS) - set(present_passthrough)
    if missing:
        log.warning(f"Passthrough cols not found in raw data (skipped): {sorted(missing)}")
    if present_passthrough:
        log.info(f"Retaining passthrough cols for splits_v2: {present_passthrough}")

    # Join tweet text from raw CSV on tweet_id
    if RAW_TWEETS_CSV.exists():
        log.info(f"Loading raw tweets from: {RAW_TWEETS_CSV}")
        _ID_CANDIDATES   = ["tweet_id", "conversation_id"]
        _TEXT_CANDIDATES = ["text", "tweet_text", "full_text"]
        raw = pd.read_csv(RAW_TWEETS_CSV, usecols=lambda c: c in _ID_CANDIDATES + _TEXT_CANDIDATES)
        # Resolve ID column
        id_col   = next((c for c in _ID_CANDIDATES   if c in raw.columns), None)
        text_col = next((c for c in _TEXT_CANDIDATES if c in raw.columns), None)
        if id_col and text_col:
            raw = raw[[id_col, text_col]].rename(columns={id_col: "tweet_id", text_col: "tweet_text"})
            raw["tweet_id"] = pd.to_numeric(raw["tweet_id"], errors="coerce").astype("Int64")
            df["tweet_id"]  = pd.to_numeric(df["tweet_id"],  errors="coerce").astype("Int64")
            before = len(df)
            df = df.merge(raw, on="tweet_id", how="left")
            log.info(f"Joined tweet text (id_col='{id_col}', text_col='{text_col}') → {df['tweet_text'].notna().sum():,}/{before:,} rows have text")
        else:
            log.warning(f"Could not find id/text cols in raw CSV — id tried: {_ID_CANDIDATES}, text tried: {_TEXT_CANDIDATES}")
    else:
        log.warning(f"RAW_TWEETS_CSV not found — splits_v2 will not contain tweet text: {RAW_TWEETS_CSV}")

    # Clean as normal, but exempt passthrough cols from the ID_COLS drop
    present_passthrough = [c for c in ["tweet_id", "username", "tweet_text"] if c in df.columns]
    df = clean_data(df, keep_cols=present_passthrough)

    train, val, test = split_data(df)

    train.to_parquet(SPLITS_V2_DIR / "train.parquet", index=False)
    val.to_parquet(  SPLITS_V2_DIR / "val.parquet",   index=False)
    test.to_parquet( SPLITS_V2_DIR / "test.parquet",  index=False)

    log.info(f"V2 splits saved to: {SPLITS_V2_DIR}/")
    log.info(f"Passthrough cols included: {present_passthrough}")
    log.info("Next step: AG_PHASE=1 python improve.py")


if __name__ == "__main__":
    run()
