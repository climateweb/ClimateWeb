#!/usr/bin/env python3
"""plot_figure3.py — regenerate Figure 3 (data-efficiency curve) from the
consolidated master table. Reads consolidated/master_comparison_test.csv (real
5-seed means+stds), writes figure3_data_efficiency.{pdf,png}.

Run on the Mac (matplotlib available):
    python plot_figure3.py
Caption: Data efficiency for global engagement prediction. Points = mean test
RMSLE over five random draws; error bars = one std. CatBoost/LightGBM trained on
the same examples used as context by TabFM/TabPFN v3. Dashed line = full
AutoGluon ensemble on 1.47M rows (RMSLE 1.274). Lower is better.
"""
import csv, os
from pathlib import Path
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CSV = HERE.parent / "consolidated" / "master_comparison_test.csv"

series, ensemble = {}, None
for r in csv.DictReader(open(CSV)):
    if r["model"] == "AutoGluon_ensemble":
        ensemble = float(r["rmsle_mean"]); continue
    series.setdefault(r["model"], []).append(
        (int(r["context"]), float(r["rmsle_mean"]), float(r["rmsle_std"] or 0)))

STYLE = {  # (colour, marker, label) — order = legend order
    "TabFM":    ("#d62728", "o", "TabFM (in-context)"),
    "TabPFN-3": ("#1f77b4", "s", "TabPFN v3 (in-context)"),
    "CatBoost": ("#2ca02c", "^", "CatBoost (same examples)"),
    "LightGBM": ("#ff7f0e", "D", "LightGBM (same examples)"),
}

fig, ax = plt.subplots(figsize=(6.4, 4.2))
for m, (col, mk, lab) in STYLE.items():
    pts = sorted(series[m])
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]; es = [p[2] for p in pts]
    ax.errorbar(xs, ys, yerr=es, color=col, marker=mk, ms=6, lw=1.8, capsize=3, label=lab)
if ensemble:
    ax.axhline(ensemble, ls="--", color="0.35", lw=1.3,
               label=f"AutoGluon ensemble, full data ({ensemble:.3f})")

ax.set_xscale("log")
ax.set_xlabel("Context size (in-context examples / training rows)")
ax.set_ylabel("Test RMSLE")
ax.set_title("Data efficiency for global engagement prediction")
ax.grid(True, which="both", ls=":", alpha=0.4)
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
for ext in ("pdf", "png"):
    out = HERE.parent / f"figure3_data_efficiency.{ext}"
    fig.savefig(out, dpi=200); print("wrote", out)
