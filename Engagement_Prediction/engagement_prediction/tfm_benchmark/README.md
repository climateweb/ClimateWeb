# TFM Benchmark — Tabular Foundation Models for engagement prediction

Zero-shot tabular foundation models (**TabPFN v3**, **Google TabFM**) vs the
paper's conventional models (**CatBoost**, **LightGBM**) on global engagement
prediction, holding the 50-feature set fixed and sweeping the number of
in-context / training examples. Anchor: the full AutoGluon ensemble on 1.47M
rows (RMSLE 1.274, Table 5).

## Layout
- `code/` — benchmark harness (`tfm_benchmark.py`), conventional baselines
  (`conv_benchmark.py`), data prep (`prep_data.py`), SLURM scripts, the HoreKa
  eval-split orchestrator (`orchestrate_tfm_climateweb.sh` + `merge_slices.py`),
  consolidation (`consolidate_results.py`) and figure (`plot_figure3.py`).
- `consolidated/` — canonical machine-readable results (see its README).
- `results/`, `results_h100/` — per-seed metric CSVs + permutation-importance
  JSONs (metrics only; no data).

Data matrices, model weights and envs are intentionally **not** committed
(see `.gitignore`) — rebuild via `prep_data.py` and `env_setup_*.sh`.

## Headline
Both foundation models reach the ensemble's accuracy from a small fraction of
the data (TabFM from 5k, TabPFN v3 by 20–30k), with no gradient training. TabFM
is the most sample-efficient (floor ~1.260 by 5k) but at n_est=1 its accuracy
degrades past 20k (50k = 1.289); TabPFN v3 keeps improving to 50k (1.265) at
2.84 GB. Permutation importance across three learners (TabFM, TabPFN v3,
AutoGluon) agrees on the same feature hierarchy: recent history + user identity
dominate. Full write-up: `consolidated/master_comparison_test.csv`.
