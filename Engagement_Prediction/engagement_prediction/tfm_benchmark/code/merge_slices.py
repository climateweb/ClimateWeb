#!/usr/bin/env python3
"""merge_slices.py <seed> — recombine dev-wall eval slices for one seed into a
standard final-test raw CSV row, bit-identical to an un-split full-eval run.

full RMSLE = sqrt(sum(sle_sum) / sum(n));  full MAE = sum(ae_sum) / sum(n).
Writes tabfm_final_test_s<seed>_raw.csv so the orchestrator's Phase-3 merge picks
it up alongside the un-split seeds 0/1.
"""
import glob, os, sys
import pandas as pd
import numpy as np

RES = os.environ.get("TFM_RESULTS",
                     os.path.join(os.environ.get("WS", "."), "results_h100"))
seed = int(sys.argv[1])
model = os.environ.get("MODEL", "tabfm")

fs = sorted(glob.glob(f"{RES}/{model}_slice_s{seed}_k*of*.csv"))
if not fs:
    sys.exit(f"no slice files for seed {seed}")
df = pd.concat([pd.read_csv(f) for f in fs])
n_slices = int(df["n_slices"].iloc[0])
if df["slice"].nunique() != n_slices:
    sys.exit(f"seed {seed}: have slices {sorted(df['slice'].unique())}, need {n_slices} — not merging")

tot_n = int(df["n"].sum())
rmsle = float(np.sqrt(df["sle_sum"].sum() / tot_n))
mae = float(df["ae_sum"].sum() / tot_n)
row = dict(model=model, eval="test", context=int(df["context"].iloc[0]), seed=seed,
           rmsle=rmsle, mae=mae, secs=float(df["secs"].sum()),
           eval_n=tot_n, peak_gb=float(df["peak_gb"].max()), gpu=df["gpu"].iloc[0])
out = f"{RES}/{model}_final_test_s{seed}_raw.csv"
pd.DataFrame([row]).to_csv(out, index=False)
print(f"seed {seed}: {n_slices} slices, n={tot_n} → RMSLE={rmsle:.4f} MAE={mae:.3f} → {out}")
