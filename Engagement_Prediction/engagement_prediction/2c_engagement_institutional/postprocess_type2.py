"""
postprocess_type2.py — Reload saved Type II model and generate analysis.

Steps:
  1. Leaderboard (cached, fast)
  2. MAE + MSE on val/test (skip if already done by train_type2.py)
  3. Group statistics for all content features (mean + median)
  4. Permutation feature importance (opt-in, slow)

Usage:
    python 2c_engagement_institutional/postprocess_type2.py
    AG_FEAT_IMP=1 python 2c_engagement_institutional/postprocess_type2.py
"""

import logging
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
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
CLUSTER_VALUE = "2.0"  # stored as "2.0" in splits_v2
DO_FEAT_IMP = os.environ.get("AG_FEAT_IMP", "0") == "1"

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

ID_COLS = ["tweet_id", "username"]
GRAPH_COLS = ["community_id", "cluster"]

ANALYSIS_COLS = [
    "sentiment", "dominant_emotion", "rhetorical_style", "label_type",
    "label_consequences", "topic", "theme", "actor_type", "user_type",
]

CLIP_Q = 0.95


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_and_filter():
    train = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val = pd.read_parquet(SPLITS_DIR / "val.parquet")
    test = pd.read_parquet(SPLITS_DIR / "test.parquet")
    train = train[train["cluster"] == CLUSTER_VALUE].copy()
    val = val[val["cluster"] == CLUSTER_VALUE].copy()
    test = test[test["cluster"] == CLUSTER_VALUE].copy()
    log.info(f"Type II: train {len(train):,} | val {len(val):,} | test {len(test):,}")
    return train, val, test


def add_user_lag_features(train, val, test):
    fill_value = float(train[TARGET].median())
    n_train, n_val = len(train), len(val)
    full = pd.concat([train, val, test], ignore_index=True)
    grp = full.groupby("username")[TARGET]
    full["user_lag1"] = grp.shift(1).fillna(fill_value)
    full["user_rolling5_mean"] = grp.transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).mean()
    ).fillna(fill_value)
    return (
        full.iloc[:n_train].copy(),
        full.iloc[n_train:n_train + n_val].copy(),
        full.iloc[n_train + n_val:].copy(),
    )


def drop_non_features(df):
    to_drop = [c for c in ID_COLS + GRAPH_COLS if c in df.columns]
    return df.drop(columns=to_drop)


def group_stats(df, col):
    overall_mean = df[TARGET].mean()
    overall_median = df[TARGET].median()
    g = df.groupby(col)[TARGET].agg(["count", "mean", "median", "std", "max"])
    g = g.sort_values("mean", ascending=False)
    g["mean_ratio"] = (g["mean"] / overall_mean).round(2)
    g["median_ratio"] = (g["median"] / overall_median).round(2)
    g.columns = ["Count", "Mean", "Median", "Std", "Max", "Mean/Overall", "Median/Overall"]
    return g


def draw_boxplot(df, col, out_path):
    order = (df.groupby(col)[TARGET].median()
               .sort_values(ascending=False).index.tolist())
    if col == "topic":
        order = order[:10]
        df = df[df[col].isin(order)]
    xmax = df[TARGET].quantile(CLIP_Q)
    clipped = df[df[TARGET] <= xmax]
    strip_sample = clipped.sample(min(3000, len(clipped)), random_state=42)

    fig, ax = plt.subplots(figsize=(10, max(4, len(order) * 0.5)))
    sns.boxplot(data=clipped, x=TARGET, y=col, order=order,
                orient="h", showfliers=False, width=0.5, linewidth=0.8, ax=ax)
    sns.stripplot(data=strip_sample, x=TARGET, y=col, order=order,
                  orient="h", color="black", alpha=0.18, size=2, ax=ax, jitter=True)
    means = clipped.groupby(col)[TARGET].mean().reindex(order)
    ax.scatter(means.values, range(len(order)), color="red", marker="o", s=36,
               zorder=5, label="mean")
    ax.set_xlim(0, xmax * 1.02)
    ax.set_xlabel(TARGET, fontsize=9)
    ax.set_ylabel("")
    ax.set_title(f"{col} — Type II (Institutional), n={len(df):,}", fontsize=11, fontweight="bold")
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    log.info(f"Loading model from: {MODEL_DIR}")
    predictor = TabularPredictor.load(str(MODEL_DIR))

    # ── Step 1: Leaderboard ──────────────────────────────────────────────
    lb_path = RESULTS_DIR / "leaderboard.csv"
    if lb_path.exists():
        log.info(f"Step 1: Leaderboard exists -> {lb_path} (skip)")
    else:
        lb = predictor.leaderboard(silent=True)
        lb.to_csv(lb_path, index=False)
        log.info(f"Leaderboard saved -> {lb_path}")

    # ── Load data ────────────────────────────────────────────────────────
    train, val, test = load_and_filter()
    train, val, test = add_user_lag_features(train, val, test)

    # ── Step 2: MAE + MSE ────────────────────────────────────────────────
    metrics_path = RESULTS_DIR / "metrics.csv"
    if metrics_path.exists():
        log.info(f"Step 2: Metrics exist -> {metrics_path} (skip)")
    else:
        log.info("Step 2: Computing MAE + MSE...")
        rows = []
        for split_name, split_df in [("val", val), ("test", test)]:
            feat = drop_non_features(split_df).drop(columns=[TARGET])
            preds = np.expm1(predictor.predict(feat).values)
            errors = preds - split_df[TARGET].values
            mae = float(np.mean(np.abs(errors)))
            mse = float(np.mean(errors ** 2))
            rmse = float(np.sqrt(mse))
            rows.append({"split": split_name, "mae": mae, "mse": mse, "rmse": rmse, "n": len(split_df)})
            log.info(f"  {split_name}: MAE={mae:.4f}  MSE={mse:.2f}  RMSE={rmse:.4f}")
        pd.DataFrame(rows).to_csv(metrics_path, index=False)
        log.info(f"Metrics saved -> {metrics_path}")

    # ── Step 3: Group statistics ─────────────────────────────────────────
    gs_dir = RESULTS_DIR / "group_stats"
    plot_dir = RESULTS_DIR / "boxplots"
    if gs_dir.exists():
        log.info(f"Step 3: Group stats exist -> {gs_dir} (skip)")
    else:
        gs_dir.mkdir(parents=True, exist_ok=True)
        plot_dir.mkdir(parents=True, exist_ok=True)
        log.info("Step 3: Computing group statistics...")

        overall_mean = test[TARGET].mean()
        overall_median = test[TARGET].median()
        log.info(f"  Type II test: mean={overall_mean:.1f}, median={overall_median:.1f}")

        for col in ANALYSIS_COLS:
            if col not in test.columns:
                continue
            g = group_stats(test, col)
            g.to_csv(gs_dir / f"{col}.csv")
            draw_boxplot(test, col, plot_dir / f"{col}_vs_{TARGET}.png")
            log.info(f"  {col}: {len(g)} groups")

    # ── Step 4: Feature importance (opt-in) ──────────────────────────────
    fi_path = RESULTS_DIR / "feature_importance.csv"
    if not DO_FEAT_IMP:
        log.info("Step 4: Skipping feature importance (set AG_FEAT_IMP=1)")
    elif fi_path.exists():
        log.info(f"Step 4: Feature importance exists -> {fi_path} (skip)")
    else:
        log.info("Step 4: Computing permutation feature importance...")
        test_log = drop_non_features(test).copy()
        test_log[TARGET] = np.log1p(test[TARGET].values)
        fi = predictor.feature_importance(test_log, silent=True)
        fi.to_csv(fi_path)
        log.info(f"Feature importance saved -> {fi_path}")
        log.info(f"\nTop 20:\n{fi.head(20).to_string()}")

    log.info("Postprocessing complete.")


if __name__ == "__main__":
    main()
