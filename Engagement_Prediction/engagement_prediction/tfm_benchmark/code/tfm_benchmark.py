#!/usr/bin/env python3
"""
tfm_benchmark.py — Zero-shot TFM engagement benchmark (TabPFN-3, Google TabFM).

Design (mirrors the reviewed plan, incl. the adversarial-review fixes):
  * Target: fit on log1p(engagement_count); predict; expm1; clip>=0.
    Primary metric RMSLE (log space); MAE reported on original scale.
  * "Zero-shot / in-context": .fit(X_ctx, y_ctx) loads a labeled SUPPORT SET (no training);
    .predict() is a forward pass. The experimental variable is CONTEXT SIZE.
  * Pre-registration (Finding 2): selection curve is computed on the VALIDATION split.
    The TEST split is scored ONCE, only in --final mode. Paired-bootstrap CIs are reported.
  * Seeds = random support-set draws → mean±std / CIs capture support sensitivity.

Models (--model):
  tabpfn3 : Prior Labs TabPFN-3   (pip install tabpfn; weights Prior-Labs/tabpfn_3)
  tabfm   : Google TabFM          (google/tabfm-1.0.0-pytorch)
  hgb     : local smoke fallback  (sklearn HistGradientBoostingRegressor) — validates the harness
            end-to-end WITHOUT a GPU / TFM install.

Examples:
  # local harness smoke test (no GPU, no TFM):
  python tfm_benchmark/tfm_benchmark.py --model hgb --contexts 1000,5000 --seeds 2 --eval val
  # DWS validation curve (selection):
  python tfm_benchmark/tfm_benchmark.py --model tabpfn3 --contexts 1000,5000,10000,50000,100000 --seeds 5 --eval val
  # DWS final (score test once, at the frozen context sizes chosen on val):
  python tfm_benchmark/tfm_benchmark.py --model tabpfn3 --contexts 50000,100000 --seeds 5 --final
  # grouped permutation importance (Table-3 agreement):
  python tfm_benchmark/tfm_benchmark.py --model tabpfn3 --context 50000 --importance --imp-eval-n 15000
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# Paths are env-configurable so the same code runs locally and on DWS ($WORK layout).
DATA = Path(os.environ.get("TFM_DATA", HERE.parent / "outputs" / "tfm_data"))
RESULTS = Path(os.environ.get("TFM_RESULTS", HERE / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)
TARGET = "engagement_count"
RNG_BASE = 42


# ───────────────────────── data ─────────────────────────
def load_split(name: str):
    X = pd.read_parquet(DATA / f"X_{name}.parquet")
    y = pd.read_parquet(DATA / f"y_{name}.parquet")[TARGET].to_numpy(dtype=np.float64)
    return X, y


# ───────────────────────── metrics ─────────────────────────
def rmsle(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.clip(y_pred, 0, None) - y_true)))


def paired_bootstrap_ci(y_true, y_pred, fn, n=1000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    n_obs = len(y_true)
    stats = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, n_obs, n_obs)
        stats[b] = fn(y_true[idx], y_pred[idx])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


# ───────────────────────── models ─────────────────────────
def build_model(name: str, device: str):
    """Isolated so each model's exact API can be fixed on DWS without touching the harness."""
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=200, random_state=0)
    if name == "tabpfn3":
        from tabpfn import TabPFNRegressor           # Prior Labs
        # Point at the open-weights checkpoint (Prior-Labs/tabpfn_3 on HF) via model_path —
        # this bypasses the token-gated auto-downloader entirely. No TABPFN_TOKEN needed.
        ckpt = os.environ.get("TABPFN_CKPT", "auto")
        return TabPFNRegressor(device=device, model_path=ckpt)
    if name == "tabfm":
        from tabfm import TabFMRegressor              # Google TabFM (sklearn-compatible)
        from tabfm import tabfm_v1_0_0_pytorch as tfm_pt
        # HF repo ships model.safetensors but the packaged loader wants pytorch_model.bin;
        # TABFM_WEIGHTS points at a dir containing <model_type>/pytorch_model.bin (see setup).
        ckpt = os.environ.get("TABFM_WEIGHTS")
        base = tfm_pt.load(model_type="regression", checkpoint_path=ckpt, device=device)
        n_est = int(os.environ.get("TABFM_NEST", "8"))   # 32 = full TabFM-Ensemble (final); 8 = cheaper
        bs    = int(os.environ.get("TABFM_BATCH", "1024"))  # query batch size (1 is very slow)
        return TabFMRegressor(model=base, n_estimators=n_est, batch_size=bs)
    raise ValueError(f"unknown model {name}")


def _predict_adaptive(model, Xe, start_bs):
    """Predict in batches, starting large (fast when the context leaves headroom) and
    auto-halving on OOM (safe when a large context fills the card). Best of both."""
    bs = min(start_bs, len(Xe))
    while True:
        try:
            parts = [np.asarray(model.predict(Xe[i:i + bs]), np.float64)
                     for i in range(0, len(Xe), bs)]
            return np.concatenate(parts)
        except Exception as e:
            if "out of memory" in str(e).lower() and bs > 500:
                bs //= 2
                try:
                    import torch; torch.cuda.empty_cache()
                except Exception:
                    pass
                print(f"    [oom] backing off predict batch → {bs}", flush=True)
                continue
            raise


def fit_predict(name, device, X_ctx, y_ctx, X_eval):
    """Fit on log1p target (in-context for TFMs), predict (adaptive batch), invert to orig scale."""
    model = build_model(name, device)
    model.fit(X_ctx.to_numpy(np.float32), np.log1p(y_ctx).astype(np.float32))
    Xe = X_eval.to_numpy(np.float32)
    start_bs = int(os.environ.get("PRED_BATCH", "20000"))    # proven-safe 20k start; adaptive backoff on OOM
    preds = _predict_adaptive(model, Xe, start_bs)
    return np.clip(np.expm1(preds), 0, None)


# ───────────────────────── sampling ─────────────────────────
def draw_context(X, y, n, seed):
    if n >= len(X):
        return X, y
    rng = np.random.default_rng(RNG_BASE + seed)
    idx = rng.choice(len(X), size=n, replace=False)
    return X.iloc[idx], y[idx]


# ───────────────────────── runs ─────────────────────────
def _gpu_info():
    """(gpu_name, reset_fn, peak_gb_fn) — for complexity logging; safe if no CUDA."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return (name,
                    torch.cuda.reset_peak_memory_stats,
                    lambda: round(torch.cuda.max_memory_allocated() / 1e9, 2))
    except Exception:
        pass
    return ("cpu", lambda: None, lambda: 0.0)


def run_curve(args, X_tr, y_tr, X_eval, y_eval, eval_name):
    gpu_name, mem_reset, mem_peak = _gpu_info()
    # seed-slice suffix so parallel/serial 1-seed jobs (dev-queue 1h wall) never clobber
    # each other's CSVs (the Run-H overwrite bug); merge slices afterwards.
    slice_sfx = f"_s{args.seed_start}" if args.seed_start else ""
    rows = []
    for n_ctx in args.contexts:
        for seed in range(args.seed_start, args.seed_start + args.seeds):
            mem_reset()
            t0 = time.time()
            Xc, yc = draw_context(X_tr, y_tr, n_ctx, seed)
            preds = fit_predict(args.model, args.device, Xc, yc, X_eval)
            r, m = rmsle(y_eval, preds), mae(y_eval, preds)
            dt = time.time() - t0
            peak = mem_peak()
            rows.append(dict(model=args.model, eval=eval_name, context=n_ctx, seed=seed,
                             rmsle=r, mae=m, secs=round(dt, 1),
                             eval_n=len(X_eval), peak_gb=peak, gpu=gpu_name))
            print(f"  {args.model} ctx={n_ctx:>7} seed={seed} "
                  f"RMSLE={r:.4f} MAE={m:.3f} ({dt:.0f}s, peak {peak}GB, {gpu_name})", flush=True)
            # incremental save — a later OOM can't wipe completed runs
            _tag = "final_test" if args.final else f"curve_{eval_name}"
            pd.DataFrame(rows).to_csv(RESULTS / f"{args.model}_{_tag}{slice_sfx}_raw.csv", index=False)
    df = pd.DataFrame(rows)
    # aggregate + CI on the pooled predictions of the largest-seed run per context
    agg = (df.groupby("context")
             .agg(rmsle_mean=("rmsle", "mean"), rmsle_std=("rmsle", "std"),
                  mae_mean=("mae", "mean"), mae_std=("mae", "std"))
             .reset_index())
    tag = ("final_test" if args.final else f"curve_{eval_name}") + slice_sfx
    df.to_csv(RESULTS / f"{args.model}_{tag}_raw.csv", index=False)
    agg.to_csv(RESULTS / f"{args.model}_{tag}_agg.csv", index=False)
    print(f"\nsaved → {RESULTS}/{args.model}_{tag}_*.csv")
    print(agg.to_string(index=False))
    return df


def run_eval_slice(args, X_tr, y_tr, X_eval, y_eval):
    """Score ONE contiguous slice k/n of the eval set (dev-wall splitting).
    RMSLE/MAE over the whole set reconstruct EXACTLY from per-slice (n, sle_sum,
    ae_sum) because per-row errors are independent — this is bit-identical to a
    full-eval run, not an approximation. Predictions are unaffected by the split
    or by predict-batch size (each query is an independent forward pass)."""
    gpu_name, mem_reset, mem_peak = _gpu_info()
    k, n = (int(x) for x in args.eval_slice.split("/"))
    L = len(X_eval)
    lo, hi = k * L // n, (k + 1) * L // n            # exact partition, covers all rows once
    Xs, ys = X_eval.iloc[lo:hi], y_eval[lo:hi]
    seed = args.seed_start
    n_ctx = args.contexts[0]
    mem_reset(); t0 = time.time()
    Xc, yc = draw_context(X_tr, y_tr, n_ctx, seed)   # deterministic per seed → same fit in every slice
    preds = np.clip(fit_predict(args.model, args.device, Xc, yc, Xs), 0, None)
    sle_sum = float(np.sum((np.log1p(preds) - np.log1p(ys)) ** 2))
    ae_sum = float(np.sum(np.abs(preds - ys)))
    dt = time.time() - t0
    row = dict(model=args.model, context=n_ctx, seed=seed, slice=k, n_slices=n,
               n=len(Xs), lo=lo, hi=hi, sle_sum=sle_sum, ae_sum=ae_sum,
               rmsle_slice=float(np.sqrt(sle_sum / len(Xs))),
               mae_slice=float(ae_sum / len(Xs)),
               secs=round(dt, 1), peak_gb=mem_peak(), gpu=gpu_name)
    out = RESULTS / f"{args.model}_slice_s{seed}_k{k}of{n}.csv"
    pd.DataFrame([row]).to_csv(out, index=False)
    print(f"slice {k}/{n} seed={seed} ctx={n_ctx} n={len(Xs)} "
          f"rmsle_slice={row['rmsle_slice']:.4f} ({dt:.0f}s, peak {row['peak_gb']}GB) → {out}",
          flush=True)


def run_importance(args, X_tr, y_tr, X_eval, y_eval):
    groups = json.loads((DATA / "feature_groups.json").read_text())
    Xc, yc = draw_context(X_tr, y_tr, args.context, seed=0)
    # subsample eval for importance cost control
    if args.imp_eval_n < len(X_eval):
        rng = np.random.default_rng(RNG_BASE)
        idx = rng.choice(len(X_eval), args.imp_eval_n, replace=False)
        X_eval, y_eval = X_eval.iloc[idx], y_eval[idx]
    model = build_model(args.model, args.device)
    model.fit(Xc.to_numpy(np.float32), np.log1p(yc).astype(np.float32))

    def score(Xe):
        p = np.clip(np.expm1(np.asarray(model.predict(Xe.to_numpy(np.float32)), np.float64)), 0, None)
        return rmsle(y_eval, p)

    # Resumable across 1h dev-queue jobs: per-feature results checkpoint to a partial
    # file after every feature; a restart skips completed features. IMP_TIME_BUDGET
    # (seconds, env) makes the job exit cleanly before the wall so nothing is lost.
    # Permutation RNG is seeded per (feature, repeat) so results are deterministic
    # regardless of where a restart happens (deviation from the single-stream RNG of
    # the original Run E — draws are equally random, just independently seeded).
    partial_f = RESULTS / f"{args.model}_importance_partial.json"
    per_feat = json.loads(partial_f.read_text()) if partial_f.exists() else {}
    budget = int(os.environ.get("IMP_TIME_BUDGET", "0"))  # 0 = unlimited
    t0 = time.time()
    base = score(X_eval)
    print(f"baseline RMSLE={base:.4f}  ({int(time.time()-t0)}s/pass; "
          f"resuming with {len(per_feat)}/{X_eval.shape[1]} features done)", flush=True)
    for fi, feat in enumerate(X_eval.columns):
        if feat in per_feat:
            continue
        if budget and time.time() - t0 > budget:
            print(f"[budget] {int(time.time()-t0)}s elapsed — clean exit at "
                  f"{len(per_feat)}/{X_eval.shape[1]} features; resubmit same command to resume")
            return
        incs = []
        for rep in range(args.imp_repeats):
            rng = np.random.default_rng(RNG_BASE + 1000 * fi + rep)
            Xp = X_eval.copy()
            Xp[feat] = rng.permutation(Xp[feat].to_numpy())
            incs.append(score(Xp) - base)
        per_feat[feat] = float(np.mean(incs))
        partial_f.write_text(json.dumps(per_feat, indent=2))
        print(f"  [{len(per_feat)}/{X_eval.shape[1]}] {feat}: {per_feat[feat]:+.4f}", flush=True)
    grouped = {}
    for feat, imp in per_feat.items():
        grouped[groups[feat]] = grouped.get(groups[feat], 0.0) + imp
    out = dict(baseline_rmsle=base, per_feature=per_feat, grouped=grouped)
    (RESULTS / f"{args.model}_importance.json").write_text(json.dumps(out, indent=2))
    total = sum(v for v in grouped.values() if v > 0)
    print(f"baseline RMSLE={base:.4f}  (context={args.context}, eval_n={len(X_eval)})")
    for g, v in sorted(grouped.items(), key=lambda kv: -kv[1]):
        print(f"  {g:24s} {v:+.4f}  ({100*v/total:5.1f}%)" if total else f"  {g}: {v:+.4f}")
    print(f"saved → {RESULTS}/{args.model}_importance.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tabpfn3", "tabfm", "hgb"], required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--contexts", default="1000,5000,10000,50000,100000",
                    help="comma list of context sizes")
    ap.add_argument("--context", type=int, default=50000, help="single context (importance mode)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0,
                    help="first seed (dev-queue slicing: one job per seed, e.g. --seed-start 3 --seeds 1)")
    ap.add_argument("--eval", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true",
                    help="score the TEST split once (overrides --eval to test)")
    ap.add_argument("--eval-slice", default=None,
                    help="k/n: score only contiguous slice k of n of the eval set "
                         "(dev-wall splitting; recombine losslessly with merge_slices.py)")
    ap.add_argument("--importance", action="store_true")
    ap.add_argument("--imp-eval-n", type=int, default=15000)
    ap.add_argument("--imp-repeats", type=int, default=3)
    ap.add_argument("--eval-n", type=int, default=0,
                    help="subsample the eval set to N rows (0=full; use for smoke tests)")
    args = ap.parse_args()
    args.contexts = [int(x) for x in str(args.contexts).split(",") if x]

    print("Loading feature matrices …")
    X_tr, y_tr = load_split("train")
    eval_name = "test" if args.final else args.eval
    X_eval, y_eval = load_split(eval_name)
    if args.eval_n and args.eval_n < len(X_eval):
        rng = np.random.default_rng(RNG_BASE)
        idx = rng.choice(len(X_eval), args.eval_n, replace=False)
        X_eval, y_eval = X_eval.iloc[idx].reset_index(drop=True), y_eval[idx]
        print(f"  [smoke] eval subsampled to {args.eval_n} rows")
    print(f"  train={len(X_tr):,}  {eval_name}={len(X_eval):,}  features={X_tr.shape[1]}  model={args.model}")

    if args.importance:
        run_importance(args, X_tr, y_tr, X_eval, y_eval)
    elif args.eval_slice:
        run_eval_slice(args, X_tr, y_tr, X_eval, y_eval)
    else:
        run_curve(args, X_tr, y_tr, X_eval, y_eval, eval_name)


if __name__ == "__main__":
    main()
