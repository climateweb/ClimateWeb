#!/usr/bin/env python3
"""consolidate_results.py — gather the scattered TFM-benchmark result CSVs
(DWS Run C/H/I + reseed30k + HoreKa Run J/K) into canonical, machine-readable
files under consolidated/. Stdlib only (no pandas) — runs anywhere.

Authoritative numbers = the frozen master table in the vault note
"TFM Benchmark - Results Log.md". TabFM 1k-20k test cells were reconstructed
from SLURM logs after the Run-H CSV-overwrite bug (marked source=log); every
other cell is a full 5-seed aggregate from a raw CSV (source=csv).
"""
import csv, glob, json, math, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "consolidated"; OUT.mkdir(exist_ok=True)

def agg(paths, model, eval_="test"):
    """mean/std/n of rmsle & mae per context from raw per-seed CSVs."""
    by_ctx = {}
    for p in paths:
        if not os.path.exists(p): continue
        for r in csv.DictReader(open(p)):
            if r.get("model") != model or r.get("eval", eval_) != eval_: continue
            c = int(r["context"]); by_ctx.setdefault(c, {"rmsle": [], "mae": []})
            by_ctx[c]["rmsle"].append(float(r["rmsle"])); by_ctx[c]["mae"].append(float(r["mae"]))
    out = {}
    for c, d in by_ctx.items():
        n = len(d["rmsle"])
        mean = lambda xs: sum(xs) / len(xs)
        std = lambda xs: math.sqrt(sum((x - mean(xs))**2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
        out[c] = dict(rmsle_mean=mean(d["rmsle"]), rmsle_std=std(d["rmsle"]),
                      mae_mean=mean(d["mae"]), mae_std=std(d["mae"]), n_seeds=n)
    return out

R = ROOT / "results"; R30 = ROOT / "results_reseed30k"; RH = ROOT / "results_h100"

# TabFM: 30k from reseed dir, 50k from HoreKa merged per-seed; 1k-20k from logs (authoritative)
tabfm_csv = agg([str(R30 / "tabfm_curve_test_raw.csv")] +
                glob.glob(str(RH / "tabfm_final_test*_raw.csv")), "tabfm")
tabfm_log = {  # reconstructed from SLURM logs, Run H (source=log)
    1000:  (1.302, 0.008, 32.43, 0.09), 5000: (1.263, 0.004, 32.02, 0.26),
    10000: (1.260, 0.004, 31.90, 0.05), 20000: (1.2595, 0.00218, 31.93, 0.04)}

CONTEXTS = [1000, 5000, 10000, 20000, 30000, 50000]

# Real per-seed aggregates (mean+std) from ALL available test raws per model.
tabpfn = agg([str(R/"tabpfn3_final_test_raw.csv"), str(R/"tabpfn3_curve_test_raw.csv")], "tabpfn3")
catb   = agg([str(R/"catboost_final_test_raw.csv")], "catboost")
lgbm   = agg([str(R/"lightgbm_final_test_raw.csv")], "lightgbm")

def cell(a, c, log_tab=None):
    """(rmsle_mean, rmsle_std, mae_mean, mae_std, n) from agg dict, or log fallback."""
    if c in a:
        d = a[c]; return (d["rmsle_mean"], d["rmsle_std"], d["mae_mean"], d["mae_std"], d["n_seeds"])
    rm, rs, ma, ms = log_tab[c]; return (rm, rs, ma, ms, "3-5")

MODELS = [("TabFM", tabfm_csv, tabfm_log), ("TabPFN-3", tabpfn, None),
          ("CatBoost", catb, None), ("LightGBM", lgbm, None)]

# 1) master comparison with real std columns, long format
with open(OUT / "master_comparison_test.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model","context","rmsle_mean","rmsle_std","mae_mean","mae_std","n_seeds"])
    w.writerow(["AutoGluon_ensemble", "full", 1.274, "", 32.04, "", ""])
    for name, a, lg in MODELS:
        for c in CONTEXTS:
            rm, rs, ma, ms, n = cell(a, c, lg)
            w.writerow([name, c, round(rm,4), round(rs,4), round(ma,3), round(ms,3), n])

# 2) TabFM full test curve with provenance + spread
with open(OUT / "tabfm_curve_test_full.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["context","rmsle_mean","rmsle_std","mae_mean","mae_std","n_seeds","source"])
    for c in CONTEXTS:
        if c in tabfm_csv:
            a = tabfm_csv[c]
            w.writerow([c, round(a["rmsle_mean"],4), round(a["rmsle_std"],4),
                        round(a["mae_mean"],3), round(a["mae_std"],3), a["n_seeds"], "csv"])
        else:
            rm, rs, ma, ms = tabfm_log[c]
            w.writerow([c, rm, rs, ma, ms, "3-5", "log"])

# 3) importance comparison (three learners), from the two JSONs + ensemble Table-3
def grouped_share(p):
    d = json.load(open(p)); g = d["grouped"]; tot = sum(v for v in g.values() if v > 0)
    return {k: 100 * v / tot for k, v in g.items()}, d["baseline_rmsle"]
tabfm_imp, tabfm_base = grouped_share(RH / "tabfm_importance.json")
tabpfn_imp, tabpfn_base = grouped_share(R / "tabpfn3_importance.json")
ENS = {"Historical performance": 67.2, "User identity": 17.9}  # paper Table 3
groups = ["Historical performance","User identity","Content and style","Network context","Temporal"]
with open(OUT / "importance_comparison.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["feature_group","tabfm_pct","tabpfn3_pct","ensemble_pct"])
    for g in groups:
        w.writerow([g, round(tabfm_imp.get(g,0),1), round(tabpfn_imp.get(g,0),1), ENS.get(g,"")])

print(f"consolidated → {OUT}")
print(f"  TabFM importance baseline RMSLE={tabfm_base:.4f}; TabPFN-3 baseline={tabpfn_base:.4f}")
for p in sorted(OUT.glob("*.csv")):
    print("   ", p.name, os.path.getsize(p), "bytes")
