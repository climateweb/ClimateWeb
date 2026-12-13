#!/usr/bin/env python3
"""
prep_data.py — Build the TFM-ready feature matrices from splits_v2.

Reproduces the global engagement model's feature set (config.py + improve.py):
  - adds user lag features (chronological shift(1), train-median fill)   [improve.add_user_lag_features]
  - drops passthrough (tweet_id, username, tweet_text) and leakage cols   [config LEAKAGE_COLS]
  - encodes string categoricals to numeric so TabPFN-3 / TabFM can ingest them:
      * low-cardinality  -> ordinal codes (fit on train, unseen -> -1)
      * high-cardinality (community_id) -> frequency encoding (fit on train)

Outputs (Parquet, float32 features + target column) to outputs/tfm_data/:
  X_train.parquet y_train.parquet  X_val.parquet y_val.parquet  X_test.parquet y_test.parquet
  feature_groups.json  (feature -> {Historical performance, User identity, Content and style,
                                    Network context, Temporal})  for the Table-3 agreement artifact

Run locally (data already present):
    cd 4_Engagement_Prediction/engagement_prediction
    python tfm_benchmark/prep_data.py
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE      = Path(__file__).resolve().parent
ENG_ROOT  = HERE.parent                              # .../engagement_prediction
SPLITS    = ENG_ROOT / "outputs" / "splits_v2"
OUT       = ENG_ROOT / "outputs" / "tfm_data"
OUT.mkdir(parents=True, exist_ok=True)

TARGET       = "engagement_count"
PASSTHROUGH  = ["tweet_id", "username", "tweet_text"]
LEAKAGE      = ["like_count", "retweet_count", "reply_count", "reply_to_like_ratio"]
HIGH_CARD    = ["community_id"]                       # frequency-encode
LOWCARD_CAT  = ["sentiment", "dominant_emotion", "topic", "theme", "rhetorical_style",
                "label_type", "label_consequences", "actor_type", "user_type", "cluster"]

# Table-3 grouping (mirrors postprocess_importance.py::map_feature_to_group)
TEMPORAL     = {"hour_of_day", "day_of_week", "month", "year", "is_weekend", "is_peak_hours"}
HISTORICAL   = {"user_lag1", "user_rolling5_mean"}
USER_IDENTITY_SRC = {"user_type", "verified", "actor_type"}
NETWORK_SRC  = {"community_id", "cluster"}

def _group_for(feat: str) -> str:
    base = feat[:-5] if feat.endswith("_code") else (feat[:-5] if feat.endswith("_freq") else feat)
    if base in HISTORICAL or feat in HISTORICAL:              return "Historical performance"
    if base in USER_IDENTITY_SRC:                             return "User identity"
    if base in NETWORK_SRC:                                   return "Network context"
    if feat in TEMPORAL:                                      return "Temporal"
    return "Content and style"   # sentiment, emotion_*, topic, theme, rhetorical_style, labels, ner_*


def add_user_lag_features(train, val, test):
    """Exact port of improve.add_user_lag_features (chronological, no leakage)."""
    fill = float(train[TARGET].median())
    n_tr, n_va = len(train), len(val)
    full = pd.concat([train, val, test], ignore_index=True)
    g = full.groupby("username")[TARGET]
    full["user_lag1"]          = g.shift(1).fillna(fill)
    full["user_rolling5_mean"] = g.transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean()).fillna(fill)
    print(f"  lag fill (train median) = {fill:.1f}; "
          f"user_lag1 coverage={ (full['user_lag1']!=fill).mean():.1%}")
    return (full.iloc[:n_tr].copy(),
            full.iloc[n_tr:n_tr + n_va].copy(),
            full.iloc[n_tr + n_va:].copy())


def main():
    print("Loading splits_v2 …")
    train = pd.read_parquet(SPLITS / "train.parquet")
    val   = pd.read_parquet(SPLITS / "val.parquet")
    test  = pd.read_parquet(SPLITS / "test.parquet")
    print(f"  train={len(train):,}  val={len(val):,}  test={len(test):,}")

    train, val, test = add_user_lag_features(train, val, test)

    # ---- encode categoricals (fit on train only) ----
    for col in HIGH_CARD:
        freq = train[col].astype(str).value_counts(normalize=True)
        for df in (train, val, test):
            df[col + "_freq"] = df[col].astype(str).map(freq).fillna(0.0)

    for col in LOWCARD_CAT:
        cats = {v: i for i, v in enumerate(train[col].astype(str).unique())}
        for df in (train, val, test):
            df[col + "_code"] = df[col].astype(str).map(cats).fillna(-1).astype(int)

    drop = set(PASSTHROUGH + LEAKAGE + [TARGET] + HIGH_CARD + LOWCARD_CAT)
    feat_cols = [c for c in train.columns if c not in drop]

    # sanity: every feature must be numeric now
    non_numeric = [c for c in feat_cols if not pd.api.types.is_numeric_dtype(train[c])]
    assert not non_numeric, f"non-numeric features remain: {non_numeric}"

    groups = {c: _group_for(c) for c in feat_cols}
    (OUT / "feature_groups.json").write_text(json.dumps(groups, indent=2))

    for name, df in [("train", train), ("val", val), ("test", test)]:
        X = df[feat_cols].astype("float32")
        X.to_parquet(OUT / f"X_{name}.parquet", index=False)
        pd.DataFrame({TARGET: df[TARGET].astype("float32").values}).to_parquet(
            OUT / f"y_{name}.parquet", index=False)

    print(f"\nWrote {len(feat_cols)} features → {OUT}")
    from collections import Counter
    print("  group sizes:", dict(Counter(groups.values())))
    print("  features:", feat_cols)


if __name__ == "__main__":
    main()
