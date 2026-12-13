# TFM Benchmark — consolidated results (2026-07-19)

Canonical, machine-readable outputs for the ClimateWeb TFM engagement benchmark.
Regenerate with `python code/consolidate_results.py` (stdlib only).

## Files
- `master_comparison_test.csv` — 4 models × {1k,5k,10k,20k,30k,50k} + ensemble(full).
  5-seed mean/std for RMSLE & MAE on the 316,070-row chronological test set.
- `tabfm_curve_test_full.csv` — TabFM test curve with provenance (`source`: `csv`
  = full 5-seed aggregate; `log` = reconstructed from SLURM logs after the Run-H
  CSV-overwrite bug, TabFM 1k–20k only).
- `importance_comparison.csv` — grouped permutation importance (%) for three
  learners: TabFM (Run K), TabPFN-3 (Run E), AutoGluon ensemble (paper Table 3).

## Provenance
- TabFM 30k = DWS reseed job 283587 (5 seeds); TabFM 50k = HoreKa H100 Run J
  (5 seeds, seeds 2–4 via lossless 2-way eval split, verified bit-identical).
- TabFM 1k–20k = SLURM-log reconstruction (raw CSV lost to the Run-H overwrite).
- CatBoost/LightGBM/TabPFN-3 = full per-seed raw CSVs (DWS Run C/H/I).
- Numbers match the frozen master table in the vault note
  `📨 Archives/Projects/ClimateWeb/TFM Benchmark - Results Log.md`.

## Figure
`python code/plot_figure3.py` → `figure3_data_efficiency.{pdf,png}` (needs matplotlib).

## Headline
TabFM owns ≤20k (floor ~1.260 from 5k) but its curve turns **up** past 20k at
n_est=1 (30k 1.272, 50k 1.289); TabPFN-3 & CatBoost keep improving to 50k
(1.265, 1.262). Data-efficiency win for TFMs, not universal superiority.
