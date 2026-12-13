#!/usr/bin/env python3
"""
conv_benchmark.py — Matched-context CONVENTIONAL baselines for the TFM benchmark.

Runs the engagement paper's *winning* model families as standalone regressors
(NO AutoGluon bagging / stacking / weighted-ensemble machinery), on the SAME
feature matrix and the SAME support rows as the TFMs, so every model is compared
apples-to-apples.

Why these three: the paper's headline number (WeightedEnsemble_L2, RMSLE 1.274)
is dominated by CatBoost — the leaderboard shows WeightedEnsemble 0.780 == CatBoost
0.780 (log-MAE), i.e. the ensemble adds ~nothing over CatBoost alone. LightGBM and
a neural net are the other members of that winning set. Running them as clean single
models is faithful *and* makes the claim sharp ("a zero-tuning foundation model matches
a strong tuned CatBoost at small data") without the ensemble-engineering confound.

Design (mirrors tfm_benchmark.py exactly so the columns line up):
  * SAME data:   outputs/tfm_data/X_{split}.parquet  (all-numeric, encoded once, fit on train)
  * SAME rows:   draw_context(seed, n) is identical to tfm_benchmark → paired comparison
  * SAME target: fit on log1p(engagement); predict; expm1; clip>=0
  * Metric:      RMSLE (log space, primary) + MAE (original scale)
  * Seeds:       random support-set draws → mean±std over seeds

Models (--models, comma list): catboost, lightgbm, mlp
  catboost : CatBoostRegressor (loss RMSE on log target) — the paper's winner
  lightgbm : LGBMRegressor (L2)
  mlp      : StandardScaler + sklearn MLPRegressor (indicative NN; the paper's exact
             NeuralNetTorch config lives inside AutoGluon and needs it to reproduce)

Examples:
  # cluster smoke (fast, val, subsampled eval):
  python conv_benchmark.py --models catboost,lightgbm,mlp --contexts 1000 --seeds 1 --eval val --eval-n 20000
  # full matched grid on TEST (fills the vault table columns):
  python conv_benchmark.py --models catboost,lightgbm,mlp \
      --contexts 1000,5000,10000,20000,30000,50000 --seeds 5 --final
"""
from __future__ import annotations
import argparse, os, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TFM_DATA", HERE.parent / "outputs" / "tfm_data"))
RESULTS = Path(os.environ.get("TFM_RESULTS", HERE / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)
TARGET = "engagement_count"
RNG_BASE = 42   # MUST match tfm_benchmark.py so support rows are identical across models


# ───────────────────────── data / metrics / sampling (ported verbatim) ─────────────────────────
def load_split(name: str):
    X = pd.read_parquet(DATA / f"X_{name}.parquet")
    y = pd.read_parquet(DATA / f"y_{name}.parquet")[TARGET].to_numpy(dtype=np.float64)
    return X, y


def rmsle(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.clip(y_pred, 0, None) - y_true)))


def draw_context(X, y, n, seed):
    """IDENTICAL to tfm_benchmark.draw_context → same rows per (seed, n) across all models."""
    if n >= len(X):
        return X, y
    rng = np.random.default_rng(RNG_BASE + seed)
    idx = rng.choice(len(X), size=n, replace=False)
    return X.iloc[idx], y[idx]


# ───────────────────────── models ─────────────────────────
def build_model(name: str, n_cpus: int):
    if name == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(loss_function="RMSE", random_seed=0,
                                 thread_count=n_cpus, verbose=0)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(objective="regression", random_state=0,
                             n_estimators=500, n_jobs=n_cpus, verbosity=-1)
    if name == "mlp":
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(256, 128), activation="relu",
                         early_stopping=True, n_iter_no_change=15, max_iter=300,
                         random_state=0),
        )
    raise ValueError(f"unknown model {name}")


# Bound log-space predictions before expm1: max observed target is ~494k, so log1p≈13.1.
# 14.0 (≈1.2M) is a safe ceiling that tames pathological outputs (e.g. an unstable MLP)
# without touching well-behaved tree predictions.
_LOG_PRED_MAX = 14.0


def fit_predict(name, n_cpus, X_ctx, y_ctx, X_eval):
    """Fit on log1p target, predict, invert to original scale."""
    model = build_model(name, n_cpus)
    model.fit(X_ctx.to_numpy(np.float32), np.log1p(y_ctx).astype(np.float64))
    preds = np.asarray(model.predict(X_eval.to_numpy(np.float32)), np.float64)
    preds = np.clip(preds, 0.0, _LOG_PRED_MAX)
    return np.clip(np.expm1(preds), 0, None)


# ───────────────────────── run ─────────────────────────
def run_curve(args, X_tr, y_tr, X_eval, y_eval, eval_name, n_cpus):
    for model_name in args.models:
        rows = []
        for n_ctx in args.contexts:
            for seed in range(args.seeds):
                t0 = time.time()
                Xc, yc = draw_context(X_tr, y_tr, n_ctx, seed)
                preds = fit_predict(model_name, n_cpus, Xc, yc, X_eval)
                r, m = rmsle(y_eval, preds), mae(y_eval, preds)
                dt = time.time() - t0
                rows.append(dict(model=model_name, eval=eval_name, context=n_ctx, seed=seed,
                                 rmsle=r, mae=m, secs=round(dt, 1), eval_n=len(X_eval)))
                print(f"  {model_name:9s} ctx={n_ctx:>7} seed={seed} "
                      f"RMSLE={r:.4f} MAE={m:.3f} ({dt:.0f}s)", flush=True)
                # incremental save — a later failure can't wipe completed runs
                tag = "final_test" if args.final else f"curve_{eval_name}"
                pd.DataFrame(rows).to_csv(RESULTS / f"{model_name}_{tag}_raw.csv", index=False)
        df = pd.DataFrame(rows)
        agg = (df.groupby("context")
                 .agg(rmsle_mean=("rmsle", "mean"), rmsle_std=("rmsle", "std"),
                      mae_mean=("mae", "mean"), mae_std=("mae", "std"))
                 .reset_index())
        tag = "final_test" if args.final else f"curve_{eval_name}"
        agg.to_csv(RESULTS / f"{model_name}_{tag}_agg.csv", index=False)
        print(f"\nsaved → {RESULTS}/{model_name}_{tag}_*.csv")
        print(agg.to_string(index=False), "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="catboost,lightgbm,mlp",
                    help="comma list: catboost,lightgbm,mlp")
    ap.add_argument("--contexts", default="1000,5000,10000,20000,30000,50000")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--eval", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="score the TEST split (else --eval)")
    ap.add_argument("--eval-n", type=int, default=0, help="subsample eval to N rows (0=full; smoke only)")
    args = ap.parse_args()
    args.models = [m for m in str(args.models).split(",") if m]
    args.contexts = [int(x) for x in str(args.contexts).split(",") if x]

    n_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))

    print("Loading feature matrices …")
    X_tr, y_tr = load_split("train")
    eval_name = "test" if args.final else args.eval
    X_eval, y_eval = load_split(eval_name)
    if args.eval_n and args.eval_n < len(X_eval):
        rng = np.random.default_rng(RNG_BASE)
        idx = rng.choice(len(X_eval), args.eval_n, replace=False)
        X_eval, y_eval = X_eval.iloc[idx].reset_index(drop=True), y_eval[idx]
        print(f"  [smoke] eval subsampled to {args.eval_n} rows")
    print(f"  train={len(X_tr):,}  {eval_name}={len(X_eval):,}  features={X_tr.shape[1]}  "
          f"models={args.models}  cpus={n_cpus}")

    run_curve(args, X_tr, y_tr, X_eval, y_eval, eval_name, n_cpus)


if __name__ == "__main__":
    main()
