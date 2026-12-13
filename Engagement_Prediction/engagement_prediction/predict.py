"""
predict.py — Run inference on new / unseen tweets using the trained model.

Usage:
    python predict.py --input data/new_tweets.parquet --output outputs/predictions.csv

What it does:
  1. Load trained AutoGluon model
  2. Apply the same preprocessing as preprocess.py (no target column needed)
  3. Predict engagement_count for each tweet
  4. Save results with original tweet_id attached
"""

import argparse
import logging
import pandas as pd
from pathlib import Path

from autogluon.tabular import TabularPredictor

from config import (
    MODEL_DIR, OUTPUT_DIR, TARGET,
    ID_COLS, TIMESTAMP_COL, LEAKAGE_COLS, NER_SPARSE_COLS,
)
from preprocess import engineer_time_features, engineer_ner_features, fix_boolean_columns

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def load_new_data(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path, low_memory=False)
    else:
        raise ValueError(f"Unsupported format: {suffix}")
    log.info(f"Loaded {len(df):,} rows for inference")
    return df


def preprocess_for_inference(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Preprocess new data the same way as training — returns:
      (ids_df, features_df)

    ids_df      → tweet_id / username to join back to predictions
    features_df → columns ready for predictor.predict()
    """
    df = df.copy()

    # Keep IDs separate so we can attach them to predictions
    id_cols_present = [c for c in ID_COLS if c in df.columns]
    ids_df = df[id_cols_present].copy() if id_cols_present else pd.DataFrame()

    # Drop IDs from features
    df.drop(columns=id_cols_present, errors="ignore", inplace=True)

    # Drop any target / leakage columns if present in new data
    drop_cols = [c for c in [TARGET] + LEAKAGE_COLS if c in df.columns]
    if drop_cols:
        log.info(f"Dropping target/leakage columns from input: {drop_cols}")
        df.drop(columns=drop_cols, inplace=True)

    # Apply the same feature engineering as training
    df = engineer_time_features(df)
    df = engineer_ner_features(df)
    df = fix_boolean_columns(df)

    return ids_df, df


def run(input_path: Path, output_path: Path):
    # Load model
    log.info(f"Loading model from: {MODEL_DIR}")
    predictor = TabularPredictor.load(str(MODEL_DIR))

    # Load and preprocess
    raw = load_new_data(input_path)
    ids_df, features_df = preprocess_for_inference(raw)

    # Predict
    log.info("Running inference …")
    preds = predictor.predict(features_df)

    # Combine IDs + predictions
    result = ids_df.copy().reset_index(drop=True)
    result[f"predicted_{TARGET}"] = preds.values

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    log.info(f"Predictions saved → {output_path}")
    log.info(f"Preview:\n{result.head(5).to_string(index=False)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict engagement_count for new tweets")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to new tweets (.parquet or .csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / "predictions.csv",
        help="Where to save predictions (default: outputs/predictions.csv)",
    )
    args = parser.parse_args()
    run(args.input, args.output)
