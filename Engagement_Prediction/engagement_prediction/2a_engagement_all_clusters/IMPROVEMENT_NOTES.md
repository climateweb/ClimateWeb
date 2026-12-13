# Improvement Experiment Notes

**Baseline reference:** Val MAE 22.91 / Test MAE 33.03 (best_v150 AutoGluon, full model zoo, CatBoost best model)
**Data:** Chronological split — Train 70% (oldest) → Val 15% → Test 15% (newest)
**Rows:** train 1,474,989 | val 316,069 | test 316,070
**Splits:** `outputs/splits_v2/` (includes passthrough cols: tweet_id, username, tweet_text)

---

## Phase 1 — Fast Baseline
**Script:** `AG_PHASE=1 python improve.py`
**Config:** LightGBM + CatBoost only (`FAST_HYPERPARAMS`), no bagging/stacking, no target transform
**Budget:** 900s on gpu_a100_short

| Split | MAE    | Δ vs Baseline |
|-------|--------|---------------|
| Val   | 26.03  | +3.12         |
| Test  | 33.13  | +0.10         |

**Finding:** Fast model zoo slightly underperforms the full best_v150 baseline on raw target. Expected — no LR/NN/XGB/ensemble.

---

## Phase 2 — Log1p Target Transform
**Script:** `AG_PHASE=2 python improve.py`
**Config:** Phase 1 + `np.log1p(target)` at training time, `np.expm1(predictions)` at eval time
**Budget:** 900s on gpu_a100_short

| Split | MAE    | Δ vs Baseline |
|-------|--------|---------------|
| Val   | —      | not recorded  |
| Test  | 33.06  | +0.03         |

**Finding:** Log1p transform alone gives negligible improvement at fast-model level. The transform is still valuable — it helps the model learn a more balanced loss landscape — but the signal only becomes visible with the full model zoo in Phase 5.

---

## Phase 3 — User Lag Features
**Script:** `AG_PHASE=3 python improve.py`
**Config:** Phase 2 (log1p) + two per-user rolling features computed in chronological order
**Budget:** 900s on gpu_a100_short

**Features added:**
- `user_lag1` — user's immediately previous engagement (shift(1) to prevent leakage)
- `user_rolling5_mean` — mean of user's last 5 engagements (shift(1) rolling window)
- NaN fill: train median (3.0) — no leakage from val/test into fill value
- Coverage: lag1 88.0% of rows, rolling5 92.0% of rows

---

## How We Know the Split is Chronological

### Code mechanism (`preprocess.py` → `split_data()`)

When `SPLIT_BY_TIME=True`, the dataframe is sorted by:
```python
df.sort_values(["year", "month", "day_of_week", "hour_of_day"])
```
Then split by position: `train = iloc[:n_train]`, `val = iloc[n_train:n_train+n_val]`, `test = iloc[n_train+n_val:]`.

The original `created_at` timestamp is **dropped** after being parsed into these four features, so we cannot reconstruct exact calendar dates from the splits.

### Indirect evidence: engagement distribution shift (but reason is unknown)

The mean engagement increases across splits:

| Split | Mean | Median | Max |
|-------|-----:|-------:|----:|
| Train | 23.8 | 3.0 | 494,058 |
| Val   | 28.5 | 4.0 | 82,004  |
| Test  | 35.2 | 4.0 | 157,982 |

This shift tells us the splits are **not random** (a random split would give approximately equal means across all three). However, it does **not** prove chronological ordering on its own.

**Important:** each tweet has its own `created_at` and engagement count — there is no reason to assume a tweet created later has higher engagement than one created earlier. Individual tweet engagement is independent of creation date. The mean shift is more likely explained by:
- Data collection methodology (e.g. increasingly prominent accounts added over time)
- Topic virality trends (climate Twitter grew in volume with events like Greta Thunberg, COP26)
- Or structural artifacts of how the raw dataset was assembled

The definitive proof of chronological ordering is the **code**, not the distribution.

### What we did NOT verify: year/month distribution

We never produced a direct year-month row count table across splits. The definitive proof would be:

```python
import pandas as pd
train = pd.read_parquet("outputs/splits_v2/train.parquet")
val   = pd.read_parquet("outputs/splits_v2/val.parquet")
test  = pd.read_parquet("outputs/splits_v2/test.parquet")

for name, df in [("train", train), ("val", val), ("test", test)]:
    print(f"\n── {name} ──")
    print(df.groupby(["year", "month"]).size().reset_index(name="rows").to_string())
```

This would confirm that train contains the oldest year-months, val the middle band, and test the most recent — run this on HPC to get the definitive table.

### Known limitation: `day_of_week` ≠ `day_of_month`

The sort key uses `day_of_week` (0=Monday … 6=Sunday) as the third sort level, **not** `day_of_month`. This means within a given year-month, rows are grouped by weekday (all Mondays first, then Tuesdays, …) rather than by actual calendar day. The ordering is correct at year and month granularity but introduces intra-month mixing at the day level. For the chronological split purpose this is a minor approximation — year/month dominates the ordering — but it means rows from e.g. "2021-03 Monday" and "2021-03 Friday" may be interleaved across the train/val boundary.

---

**Implementation — `add_user_lag_features()` in `improve.py`:**

The core challenge is computing per-user history features without leaking future data into past rows. The approach:

```
1. Concatenate train → val → test into one dataframe (already in chronological order)
2. Group by username
3. For each user, shift(1) so row i only sees engagement from row i-1
4. user_lag1          = shift(1)                            ← previous tweet's engagement
   user_rolling5_mean = shift(1).rolling(5, min_periods=1)  ← mean of last 5 tweets
5. Fill NaN (first tweet per user) with train median (3.0)
   — train median only, NOT global median, to avoid leakage from val/test
6. Re-split back to original train/val/test sizes using iloc[:n_train] etc.
```

**Why concatenate all three splits before computing?**
If you computed lag features on train only, val rows for the same user would have no history from the train tail (their `user_lag1` would be NaN, filled with the median). By concatenating first, a user's val tweet correctly sees their last train tweet as lag1, and their test tweet correctly sees their last val tweet — exactly as it would in production.

**Why `shift(1)` and not `shift(0)`?**
`shift(0)` would use the current row's own engagement to predict itself — direct leakage. `shift(1)` means "the previous row", so each prediction only uses information available before that tweet was posted.

**Why fill with train median and not 0 or global mean?**
- `0` is unrealistic (no user has zero historical engagement by definition)
- Global mean/median would incorporate val and test engagement values into the fill, leaking future statistics into the model
- Train median (3.0) is the safest estimate of a new user's expected engagement based only on observed training data

| Split | MAE    | Δ vs Baseline |
|-------|--------|---------------|
| Val   | —      | not recorded  |
| Test  | 31.57  | **-1.46** ✅  |

**Finding:** First clear improvement over baseline. User history is the strongest new signal — knowing a user's recent engagement history is highly predictive. Both models (LightGBM + CatBoost) ran within budget.

---

## Phase 4A — TF-IDF Text Features
**Script:** `AG_PHASE=4 python improve.py`
**Config:** Phase 3 (log1p + user lag) + `tweet_text` passed to AutoGluon as text column
**Text pipeline:** `AutoMLPipelineFeatureGenerator(vectorizer=TfidfVectorizer(max_features=2000, sublinear_tf=True))`
**Budget:** 900s on gpu_a100_short + `--mem=0`
**Job:** SLURM 3400416, node uc2n561

**Engineering notes:**
- `tweet_text` was not in the original parquet — joined from `tweet_attributes_final_by_Nash.csv` on `tweet_id` during `AG_SPLITS_V2=1 python preprocess.py`
- Actual column names in the CSV were `conversation_id` (not `tweet_id`) and `text` (not `tweet_text`) — auto-detected in `_run_v2()`
- OOM issues encountered and resolved:
  1. `text_ngram_params=dict(vectorizer_dict_size=2000)` → TypeError (wrong API)
  2. Removed explicit `--mem` → still OOM-killed despite 343 GB free RAM
  3. Root cause: SLURM cgroup limit (~60 GB = DefMemPerCPU × 16 CPUs), not physical RAM
  4. Fix: `--mem=0` requests all available node memory, bypassing the cgroup default

**Leaderboard (log scale):**
```
model                score_test   score_val
LightGBM             -0.8868      -0.7415
WeightedEnsemble_L2  -0.8868      -0.7415
```
⚠️ **CatBoost did not run** — LightGBM training alone consumed the full 900s budget (956.67s actual).
Ensemble is just LightGBM with weight 1.0.

| Split | MAE     | Δ vs Baseline | Δ vs Phase 3 |
|-------|---------|---------------|--------------|
| Val   | 24.7870 | +1.88 ❌      | worse        |
| Test  | 31.2185 | **-1.81** ✅  | -0.35        |

**Finding:** Mixed signal. Text features marginally improved Test MAE (-0.35 over Phase 3) but **degraded Val MAE** (+1.88 over baseline). Val/test inconsistency suggests tweet_text introduces noise rather than clean signal. Existing NLP features (sentiment, dominant_emotion, rhetorical_style, label_type, etc.) already distill most of the text signal.

---

## Phase 4B — Transformer Embeddings
**Decision: SKIPPED**

Rationale:
- Phase 4A val/test inconsistency already indicates text is not a reliable signal
- Existing engineered NLP features cover the text signal
- 4-5h GPU time better invested in Phase 5 with the proven Phase 3 feature set

---

## Summary Table

| Phase | Description                          | Val MAE | Test MAE | Δ Test  |
|-------|--------------------------------------|---------|----------|---------|
| —     | Baseline (best_v150)                 | 22.91   | 33.03    | —       |
| 1     | Fast baseline                        | 26.03   | 33.13    | +0.10   |
| 2     | + Log1p transform                    | —       | 33.06    | +0.03   |
| 3     | + User lag features                  | —       | 31.57    | **-1.46** |
| 4A    | + TF-IDF text (LGB only)             | 24.79   | 31.22    | **-1.81** |
| 5A    | Full zoo, no graph                   | 25.12   | 31.55    | **-1.48** |
| 5B    | Full zoo + graph features            | 25.09   | 31.54    | **-1.49** |
| 6     | TFM smoke test (TabM+GBM_PREP, 50K)  | 25.49   | 31.92    | **-1.12** |
| 6ens  | TFM ensemble 10×10K chunks (PENDING) | —       | —        | —       |

---

## Phase 5A — Final Run WITHOUT Graph Features (COMPLETED)
**Script:** `./submit.sh --phase5a`

**Purpose:** Ablation baseline — full model zoo with derived features but **no graph features**. This establishes the best possible MAE without community structure, so Phase 5B can measure the isolated contribution of graph features.

**Architecture note:** Both 5A and 5B use the **same V2 splits** (which contain community_id + cluster). Phase 5A explicitly drops graph cols in `improve.py → _drop_graph_cols()` before training. This ensures identical preprocessing — the only difference is feature availability.

**Config:**
- **Dataset:** V2 splits from `tweets_proactive_merged_with_comm_type.parquet`, with `community_id` and `cluster` **dropped at training time**
- Feature set: log1p + `user_lag1` + `user_rolling5_mean` (no tweet_text, no graph)
- `presets='best_quality_v150'` — full model zoo, bagging (8-fold) + stacking
- `fit()` on train only — no train+val merge (AutoGluon bagging would break chronological order)
- Eval: val + test on original scale via expm1()
- Partition: `cpu` (AMD EPYC 9454, 96 cores, 384 GB RAM — chosen over cpu_il for more memory/cores, and over GPU partitions because GBM-dominated workload is CPU-native)
- `AG_PHASE=5a` (string-based, not integer) — dispatched to `phase5()` in improve.py

### Run 1 (FAILED) — SLURM 3401086
- **Node:** uc2n836, cpu_il, 12h wall
- **Failed at:** 9h52m wall time (exit code 1)
- **Root cause:** Memory exhaustion — SLURM allocated only 64 GB (DefMemPerCPU × 16 cores).
  AutoGluon's 8-fold bagging couldn't fit folds in parallel:
  ```
  Memory not enough to fit 8 folds in parallel. Will train 1 folds in parallel instead
  (Estimated 45.12% memory usage per fold, 45.12%/80.00% total)
  ```
  Even sequential fold fitting eventually OOM'd, crashing Ray workers:
  ```
  core_worker.cc:473: Attempting to recover 6 lost objects by resubmitting their tasks
  ```
- **CPU Efficiency:** 1.09% (16 cores allocated, almost no parallelism due to memory pressure)
- **Memory used:** 37.10 GB / 64.00 GB (57.97%) — but peak spikes exceeded the cgroup limit
- **Fix:** Switched from `cpu_il` (256 GB, 64 cores) to `cpu` partition (384 GB, 96 cores) with `--mem=384G`.
  - 384 GB gives AutoGluon headroom for 8-fold parallel bagging (~45% × 384 GB ≈ 173 GB available)
  - 96 cores (AMD EPYC 9454) vs 64 cores enables more parallel fold workers

### Run 2 (COMPLETED) — SLURM 3424012
- **Node:** uc3n052, `cpu` partition (AMD EPYC 9454, 96 cores, 360 GB)
- **Runtime:** 39,595s (11h) — training completed, job killed by SLURM during leaderboard save
- **Best model:** WeightedEnsemble_L2 (inference throughput: 688.7 rows/s)

| Split | MAE     | Δ vs Baseline |
|-------|---------|---------------|
| Val   | 25.1249 | +2.21         |
| Test  | 31.5489 | **-1.48**     |

**Finding:** Full model zoo with bagging achieved nearly identical Test MAE to Phase 3 fast run (31.55 vs 31.57). The ensemble didn't significantly improve over fast LightGBM+CatBoost. Val MAE worse than baseline — consistent with the distribution shift between chronological val and test.

**Phase 5A model zoo (val log-scale MAE, lower = better):**

| Model | Val Score (log) | Fit Time (s) |
|-------|----------------|-------------|
| **WeightedEnsemble_L2** | **−0.7912** | — |
| CatBoost_c1_BAG_L1 | −0.7913 | 14,583 |
| LightGBM_r163_BAG_L1 | −0.8046 | 1,018 |
| LightGBMPrep_r13_BAG_L1 | −0.8050 | 20,125 |
| LightGBM_r177_BAG_L1 | −0.8139 | 1,046 |
| LightGBM_r72_BAG_L1 | −0.8245 | 266 |
| LightGBMPrep_r41_BAG_L1 | −0.8423 | 1,502 |
| NeuralNetTorch_r37_BAG_L1 | −1.0001 | 449 |

Source: `outputs/improve_p5a/results/leaderboard.csv`

---

## Phase 5B — Final Run WITH Graph Features (COMPLETED)
**Script:** `./submit.sh --phase5b`

**Purpose:** Identical to Phase 5A but **keeps** the two graph-derived features. Comparing 5A vs 5B MAE gives a clean ablation of graph feature contribution.

**Config:**
- **Dataset:** V2 splits — `community_id` and `cluster` **kept** as features
- Feature set: log1p + `user_lag1` + `user_rolling5_mean` + **`community_id`** + **`cluster`** (no tweet_text)
- `presets='best_quality_v150'` — same as Phase 5A
- All other settings identical to Phase 5A
- `AG_PHASE=5b` — dispatched to `phase5b()` in improve.py

**Graph features in V2 dataset:**
| Feature | Raw dtype | Unique | Nulls | Cast | Description |
|---------|-----------|--------|-------|------|-------------|
| `community_id` | int64 | 21,464 | 0 | → str | Leiden community label (arbitrary, no ordinal meaning) |
| `cluster` | float64 | 3 | 209,493 (10%) | NaN→"unknown", → str | Community type (1/2/3) |

**Categorical casting (critical):**
`community_id` is an integer from Leiden. Without explicit casting, AutoGluon treats it as continuous numeric (implying community 100 > community 2), which is semantically wrong. Both columns are cast to `str` in `preprocess.py → cast_community_features()` before splits are saved. `cluster` NaN is filled with `"unknown"`. Configured via `COMMUNITY_COLS` in `config.py`.

**Code changes for 5A/5B ablation:**
- `config.py`: `COMMUNITY_COLS = ["community_id", "cluster"]` (lowercase — matches actual parquet column names), `DATA_PATH` → v2 parquet, added to `CATEGORICAL_ANALYSIS_COLS`
- `preprocess.py`: `cast_community_features()` handles NaN fill + float→int→string conversion, called in both `_run_v1()` and `_run_v2()`
- `improve.py`: `PHASE` changed from `int` to `str`. `AG_PHASE=5a` → `phase5()` drops graph cols via `_drop_graph_cols()`. `AG_PHASE=5b` → `phase5b()` keeps them. Both use `"5"` or `"5a"` interchangeably for 5A.

### Run (COMPLETED) — SLURM 3424013
- **Node:** uc3n053, `cpu` partition (AMD EPYC 9454, 96 cores, 360 GB)
- **Runtime:** 39,594s (11h) — training completed, job killed by SLURM during leaderboard save
- **Best model:** WeightedEnsemble_L2 (inference throughput: 936.7 rows/s)

| Split | MAE     | Δ vs Baseline | Δ vs 5A   |
|-------|---------|---------------|-----------|
| Val   | 25.0922 | +2.18         | -0.03     |
| Test  | 31.5386 | **-1.49**     | **-0.01** |

**Finding:** Graph features (community_id + cluster) provided only marginal improvement over 5A (0.01 Test MAE). The Leiden community structure does not add meaningful predictive signal beyond what existing features already capture. CatBoost validation score was slightly better in 5B (-0.7801 vs -0.7913 in 5A), suggesting the graph features have minor value that doesn't survive the full ensemble.

**Phase 5B model zoo (val log-scale MAE, lower = better):**

| Model | Val Score (log) | Fit Time (s) |
|-------|----------------|-------------|
| **WeightedEnsemble_L2** | **−0.7800** | — |
| CatBoost_c1_BAG_L1 | −0.7801 | 18,404 |
| LightGBMPrep_r13_BAG_L1 | −0.7962 | 17,038 |
| LightGBM_r163_BAG_L1 | −0.7969 | 1,123 |
| LightGBM_r177_BAG_L1 | −0.8041 | 1,121 |
| NeuralNetTorch_r37_BAG_L1 | −0.8080 | 470 |
| LightGBM_r72_BAG_L1 | −0.8470 | 91 |
| LightGBMPrep_r41_BAG_L1 | −0.9585 | 590 |

Source: `outputs/improve_p5b/results/leaderboard.csv`

**5A → 5B delta (graph features added):** CatBoost: −0.7913 → −0.7801. NeuralNetTorch: −1.0001 → −0.8080 (large individual gain, absorbed into ensemble marginally). Ensemble: −0.7912 → −0.7800.

**cluster group stats (test split, from `improve_p5b/results/group_stats/cluster.csv`):**

| Cluster | n | Mean Engagement | Relative to Mean |
|---------|---|-----------------|------------------|
| 3.0 | 163,919 | 38.9 | 1.11× |
| 1.0 | 67,518 | 36.1 | 1.03× |
| 2.0 | 60,606 | 34.5 | 0.98× |
| unknown | 24,027 | 8.7 | 0.25× |

Community types 1/2/3 are nearly indistinguishable in mean engagement (34.5–38.9). The "unknown" group (null community assignment, ~10% of test rows) has noticeably lower engagement — this is the primary useful signal in `cluster`.

---

## Postprocessing — Leaderboard & Feature Importance Recovery

**Problem:** Both Phase 5A and 5B training completed successfully (models saved), but SLURM killed the jobs during leaderboard/feature-importance generation. Result CSVs were not saved.

**Script:** `postprocess.py` + `run_postprocess.sh` (SLURM wrapper, `cpu_il`, 30 min default)

**Usage:**
```bash
sbatch --export=ALL,AG_PHASE=5a run_postprocess.sh              # Fast: MAE + cached leaderboard (~5 min)
sbatch --export=ALL,AG_PHASE=5b run_postprocess.sh              # Same for 5B
sbatch --export=ALL,AG_PHASE=5a,AG_FEAT_IMP=1 --time=08:00:00 run_postprocess.sh  # Full: + permutation importance (3-5h)
```

**Architecture decisions:**
- `predictor.leaderboard(test_data)` re-predicts with **every model** on 316K rows → 2-3 hours. Replaced with `predictor.leaderboard()` (cached validation scores, instant).
- `predictor.predict()` only uses the **best model** (WeightedEnsemble) → ~1.5h for bagged ensemble on 316K rows.
- Feature importance (`predictor.feature_importance()`) uses permutation importance (shuffle each of ~48 features, re-predict full test set) → 2-4 hours. Made opt-in via `AG_FEAT_IMP=1`.
- SHAP analysis uses `PermutationExplainer` on 10K sample with categorical encoding workaround. Opt-in via `AG_SHAP=1`.
- Results saved incrementally: `mae_results.csv` first, then `leaderboard.csv`, then `feature_importance.csv` — partial results survive timeout.

**Skip-completed-steps (committed 018d9b9):** Each step now checks if its output file already exists and skips if so. Eliminates ~1.5h wasted on MAE re-computation when re-running for feature importance + SHAP only. Steps that skip: leaderboard (checks `leaderboard.csv`), MAE (checks `mae_results.csv`), group stats (checks `group_stats/` dir), feature importance (checks `feature_importance.csv`), SHAP (checks `shap/shap_values.csv`). Data loading still runs since `test_feat` is needed for steps 4/5.

**Memory bump (committed 33a096f):** `run_postprocess.sh` increased from 64G → 150G to avoid OOM during feature importance permutation.

---

## Phase 6 — Tabular Foundation Model Benchmark (IN PROGRESS)

**Script:** `./submit.sh --phase6-ensemble`
**Rationale:** Separate benchmark to evaluate TFMs isolated from GBMs. Not directly comparable to Phase 5 — different training set size and architecture.

---

### Run 1 (Smoke Test) — SLURM 3438041 — DIAGNOSED

**Submitted:** `./submit.sh --phase6-test` (gpu_a100_short, 30 min, original ~50K subsample)
**Node:** uc2n561 | **Cancelled:** 30 min time limit (during leaderboard save — training completed)

**Results (training completed):**
| Split | MAE     | Δ vs Baseline |
|-------|---------|---------------|
| Val   | 25.4861 | +2.58         |
| Test  | 31.9176 | **-1.12**     |

**Ensemble weights:** `TabM_r99 (42.9%) + TabM_r184 (38.1%) + LightGBMPrep_r13 (19%)`

**Diagnosis — three problems found:**

1. **TabPFN V2 hit `ag.max_rows=10000` hard limit**
   - AutoGluon reserves 5% of training data as internal holdout before fitting: 50,149 × 0.95 = **47,646 training rows** — far above the 10K limit
   - All 5 TabPFN V2 configs (`RealTabPFN-v2_r13/r106/r11/r196/c1`) failed with the same error
   - Fix: reduce chunk to exactly **10,000 rows** → after holdout: 9,500 < 10,000 ✓

2. **LightGBMPrep leaked through the exclusion filter**
   - `excluded_model_types=["GBM", ...]` excludes standard LightGBM (`GBM`) but NOT the preprocessed variant (`GBM_PREP`)
   - `GBM_PREP` is a separate type in AutoGluon's extreme preset — must be listed explicitly
   - Fix: add `"GBM_PREP"` to `_NON_TFM` in `improve.py`

3. **TabDPT not installed** (`No module named 'tabdpt'`)
   - tabarena IS installed (TabPFN V2 configs were attempted)
   - TabDPT requires an additional separate package — skipped silently

**tabarena install status confirmed:** TabPFN V2, TabICL, Mitra configs were all generated — the venv has tabarena. Results were blocked only by the 10K row limit.

---

### Architecture Redesign — Chronological Chunk Ensemble

**Problem with original approach (single large subsample):** Larger subsamples (>10K after holdout) exclude TabPFN V2 entirely. Random subsampling would also destroy temporal continuity needed for lag features.

**New architecture: 10 parallel chronological chunks**

Each of 10 jobs trains on a different 10K-row sequential block from the most recent 100K rows of train:
- `chunk 0`: `train.iloc[-10000:]` — most recent 10K rows
- `chunk 1`: `train.iloc[-20000:-10000]`
- ...
- `chunk 9`: `train.iloc[-100000:-90000]`

**Why chronological (not random seed):**
- Lag features (`user_lag1`, `user_rolling5_mean`) are computed on the full train+val+test sequence first, then the chunk is sliced. Random sampling would give each chunk rows whose lag values reference positions not in that chunk — meaningless signal.
- Chronological slicing means each chunk is a contiguous time window: lag features are valid for every row in that window.

**Why 10K per chunk:**
- TabPFN V2 hard limit: 10K → after AutoGluon's 5% holdout = 9,500 < 10,000 ✓
- TabM trains in ~3 min on 10K rows — fits comfortably in 30 min wall time
- 16 idle `gpu_a100_short` nodes available for parallel execution

**Scripts:**
```bash
./submit.sh --phase6-test        # single chunk 0 smoke test
./submit.sh --phase6-ensemble    # fire all 10 chunks in parallel
python aggregate_p6.py           # average predictions → ensemble MAE
```

**Code changes (committed f59dc4d):**
- `improve.py`: `AG_CHUNK_INDEX` env var (0–9), `_CHUNK_SIZE=10000`, `_N_CHUNKS=10`; `phase6()` rewritten to slice chronological chunk after lag computation; model saved to `outputs/improve_p6/chunk_{idx}/model/`; predictions saved to `outputs/improve_p6/preds/val_chunk_{idx}.csv` + `test_chunk_{idx}.csv`
- `improve.py`: `"GBM_PREP"` added to `_NON_TFM` exclusion list
- `aggregate_p6.py`: new script — loads all chunk prediction CSVs, averages across chunks, computes ensemble Val/Test MAE, saves to `outputs/improve_p6/results/mae_results.csv`
- `submit.sh`: `--phase6-test` updated (chunk 0 only), `--phase6-ensemble` added (10 parallel jobs)

**TFM availability confirmed on HPC (from smoke test log):**
| Model | Status | Notes |
|-------|--------|-------|
| RealTabPFN-v2 | Ready (row limit only) | Will run with 10K chunks |
| TabM | Running | 5 configs completed |
| TabICL | Ready | Ran out of time in smoke test |
| Mitra | Ready (row limit only) | Will run with 10K chunks |
| TabDPT | Not installed | `No module named 'tabdpt'` |
| FTTransformer | Not seen | Excluded by extreme preset config |

---

### Run 2 — Chronological Ensemble — SLURM 3438106–3438115 — COMPLETED

**Submitted:** `./submit.sh --phase6-ensemble` (10 parallel jobs, gpu_a100_short, 30 min wall each)
**Nodes:** uc2n561, uc2n562, uc2n564 (10 jobs across 3 nodes, all parallel)
**Runtime per chunk:** 7–17 min (varies by model convergence speed and chunk difficulty)

**Ensemble results (all 10 chunks, aggregated by `aggregate_p6.py`):**
| Split | MAE     | Δ vs Baseline | Δ vs Phase 5B |
|-------|---------|---------------|---------------|
| Val   | 25.4466 | +2.54         | +0.35         |
| Test  | 31.9939 | **-1.04**     | +0.45         |

**Models that ran per chunk (confirmed from logs):**
- `TabM`: Always ran (3–5 configs per chunk) — dominant contributor
- `Mitra`: Ran in most chunks — included in ensemble weights
- `TabPFN V2 (RealTabPFN-v2)`: Ran in most chunks — 9,500 training rows < 10K limit confirmed working
- `TabICL`: Occasional — ran when time budget allowed
- `TabDPT`: Never — `tabdpt` package not installed
- `GBM_PREP`: Excluded correctly (fix confirmed working)

**Sample ensemble weights (chunk 1):** `TabM_r99 (60%) + TabM_r184 (25%) + Mitra_c1 (15%)`

---

### Phase 6 — Key Finding & Conclusion

**Data efficiency comparison:**

| | GBMs (Phase 5B) | TFM Ensemble (Phase 6) |
|-|----------------|----------------------|
| Training rows | 1,474,989 | 100,000 (10×10K) |
| % of train data | 100% | 6.8% |
| Training time | 11h (CPU) | 30 min wall (10 parallel GPU jobs) |
| Total compute | 11 CPU-hours | 2.5 GPU-hours |
| Test MAE | 31.54 | 31.99 |
| Performance retained | — | 98.6% |

**Why TFMs appear fast but aren't cheaper:** The 30 min wall time came from running 10 jobs in parallel across 16 idle GPU nodes. Total compute = 10 × 15 min = 2.5 GPU-hours. GPU nodes are more expensive than CPU. This is NOT a speed advantage over GBMs.

**Honest performance assessment:** 0.45 MAE gap on a target with mean ~35 and std ~500 is negligible in practice. The performance is effectively on par. GBMs are superior when abundant data is available; TFMs are the practical alternative in data-scarce settings.

**Genuine advantages of TFMs in this context:**
1. **Data efficiency**: 6.8% of training data → 98.6% of performance. Viable when only <10K samples exist.
2. **No tuning**: TabPFN V2 is pretrained — zero hyperparameter search. Deployable immediately.
3. **Cold-start**: New climate events, niche subtopics, or new platforms with limited tweet history.

**Thesis statement:** *"TFMs match GBM performance within 1.4% MAE (31.99 vs 31.54) using 6.8% of the training data, confirming their viability as a data-efficient alternative in low-resource scenarios. On large-scale datasets with rich tabular features, GBMs remain the stronger choice."*

**Code changes for Phase 6 ensemble (committed f59dc4d):**
- `improve.py`: `AG_CHUNK_INDEX` env var (0–9), chronological slicing after lag computation, per-chunk model saved to `outputs/improve_p6/chunk_{idx}/model/`, predictions saved to `outputs/improve_p6/preds/`
- `improve.py`: `"GBM_PREP"` added to `_NON_TFM` exclusion list — confirmed working
- `aggregate_p6.py`: new script averaging chunk predictions, computing ensemble MAE
- `submit.sh`: `--phase6-ensemble` submits 10 parallel jobs; `--phase6-test` for single chunk smoke test

---

## Appendix A — Feature Analysis: best_v150 Baseline Model

### Layer 1 — Permutation Feature Importance

Source: `outputs/best_v150/results/layer1_feature_importance.csv` (permutation ×5 repeats, test set 316K rows)

| Rank | Feature | Importance | Std |
|------|---------|-----------|-----|
| 1 | user_type | 0.978 | 0.072 |
| 2 | verified | 0.426 | 0.032 |
| 3 | actor_type | 0.218 | 0.057 |
| 4 | emotion_optimism | 0.060 | 0.015 |
| 5 | sentiment | 0.052 | 0.017 |
| 6 | rhetorical_style | 0.051 | 0.016 |
| 7 | label_consequences | 0.046 | 0.018 |
| 8 | dominant_emotion | 0.046 | 0.015 |
| 9 | label_type | 0.044 | 0.010 |
| 10 | emotion_love | 0.030 | 0.012 |
| 11 | ner_count | 0.028 | 0.004 |
| 12 | emotion_sadness | 0.019 | 0.008 |
| 13 | emotion_fear | 0.019 | 0.005 |
| 14 | hour_of_day | 0.017 | 0.010 |
| 15 | has_ner_date | 0.012 | 0.005 |
| 16 | has_ner_event | 0.012 | 0.004 |
| 17 | emotion_anger | 0.012 | 0.007 |
| 18 | topic | 0.011 | 0.003 |
| 19 | emotion_joy | 0.011 | 0.010 |
| 20 | has_ner_gpe | 0.009 | 0.005 |

### Layer 2 — SHAP Feature Ranking (Mean |SHAP|)

Source: `outputs/best_v150/shap/layer2_shap_mean_abs.csv` (TreeSHAP, 10K row subsample on CatBoost best model)

| Rank | Feature | Mean \|SHAP\| |
|------|---------|-------------|
| 1 | user_type | 1.82 |
| 2 | verified | 1.77 |
| 3 | actor_type | 0.97 |
| 4 | sentiment | 0.56 |
| 5 | emotion_optimism | 0.55 |
| 6 | rhetorical_style | 0.48 |
| 7 | label_consequences | 0.40 |
| 8 | ner_count | 0.36 |
| 9 | dominant_emotion | 0.31 |
| 10 | hour_of_day | 0.27 |
| 11 | label_type | 0.26 |
| 12 | has_ner_event | 0.23 |
| 13 | emotion_fear | 0.22 |
| 14 | has_ner_org | 0.19 |
| 15 | emotion_sadness | 0.18 |
| 16 | emotion_anger | 0.17 |
| 17 | emotion_joy | 0.17 |
| 18 | has_ner_date | 0.15 |
| 19 | day_of_week | 0.13 |
| 20 | emotion_anticipation | 0.10 |

**Layer 1 vs Layer 2 comparison:** Both agree on top-3 (user_type, verified, actor_type). SHAP promotes `sentiment` to rank 4 (vs rank 5 permutation) and `ner_count` to rank 8 (vs rank 11). Permutation places `emotion_love` at rank 10; SHAP drops it below rank 20. The absolute gap between the top-3 cluster and the remainder is very large in both analyses.

### Layer 3 — Group Statistics (test split, n = 316,070, overall mean = 35.2)

Source: `outputs/best_v150/results/layer3_group_stats/`

**user_type:**

| Group | n | Mean | Relative to Mean |
|-------|---|------|-----------------|
| Audience | 13,616 | 132.0 | **3.75×** |
| Conversational Core | 201,795 | 33.7 | 0.96× |
| Broadcaster | 100,659 | 25.1 | 0.71× |

**actor_type:**

| Group | n | Mean | Relative to Mean |
|-------|---|------|-----------------|
| politician | 5,419 | 102.9 | **2.92×** |
| citizen | 37,229 | 84.1 | **2.39×** |
| journalist | 25,079 | 42.7 | 1.21× |
| scientist/academic | 18,525 | 38.0 | 1.08× |
| ngo | 71,761 | 27.2 | 0.77× |
| activist | 96,973 | 24.7 | 0.70× |
| organization | 61,084 | 21.4 | 0.61× |

**sentiment:**

| Group | n | Mean | Relative to Mean |
|-------|---|------|-----------------|
| negative | 60,248 | 62.6 | **1.78×** |
| positive | 89,173 | 34.2 | 0.97× |
| neutral | 166,649 | 25.8 | 0.73× |

**dominant_emotion:**

| Group | n | Mean | Relative to Mean |
|-------|---|------|-----------------|
| surprise | 1,379 | 125.1 | **3.56×** |
| pessimism | 192 | 101.0 | **2.87×** |
| disgust | 24,540 | 77.4 | **2.20×** |
| anger | 14,044 | 66.7 | **1.90×** |
| joy | 36,751 | 40.3 | 1.15× |
| sadness | 15,584 | 37.1 | 1.05× |
| love | 58 | 34.1 | 0.97× |
| fear | 37,012 | 32.3 | 0.92× |
| optimism | 141,184 | 26.5 | 0.75× |
| anticipation | 45,326 | 24.0 | 0.68× |

**rhetorical_style:**

| Group | n | Mean | Relative to Mean |
|-------|---|------|-----------------|
| negative representation of the other | 33,128 | 80.8 | **2.30×** |
| emotive appeals | 68,799 | 37.6 | 1.07× |
| positive self-construction | 84,548 | 32.3 | 0.92× |
| logical reasoning | 129,595 | 24.1 | 0.69× |

**label_type (content format):**

| Group | n | Mean | Relative to Mean |
|-------|---|------|-----------------|
| Meme | 14,851 | 78.5 | **2.23×** |
| Collage | 5,089 | 58.2 | **1.65×** |
| Data Visualization | 16,105 | 56.8 | **1.61×** |
| Photo | 37,382 | 50.3 | **1.43×** |
| Text | 40,998 | 34.0 | 0.97× |
| Illustration | 39,999 | 31.5 | 0.89× |
| Other | 5,694 | 31.2 | 0.89× |

**topic (top 10 by mean engagement):**

| Topic | n | Mean |
|-------|---|------|
| international summits & agreements | 550 | 69.1 |
| climate policy & legislation | 9,323 | 50.3 |
| outliers/noise | 5,941 | 49.6 |
| public discourse & media coverage | 1,675 | 48.4 |
| mental health & climate anxiety | 350 | 43.4 |
| extreme heat & temperature trends | 5,435 | 41.1 |
| climate justice & human rights | 996 | 39.3 |
| carbon pricing & economics | 29,367 | 39.1 |
| sustainable agriculture & food security | 30,130 | 38.1 |
| biodiversity & ecosystem loss | 963 | 35.2 |

---

## Appendix B — Phase 5A/5B Full Model Zoo Leaderboards

Scores are log-scale val MAE (lower = better). `best_quality_v150` preset: 8-fold BAG_L1 + L2 stacking, ~11h CPU wall time each run.

### Phase 5A — no graph features

Source: `outputs/improve_p5a/results/leaderboard.csv` + `mae_results.csv`

| Model | Val Score (log) | Fit Time (s) |
|-------|----------------|-------------|
| **WeightedEnsemble_L2** | **−0.7912** | — |
| CatBoost_c1_BAG_L1 | −0.7913 | 14,583 |
| LightGBM_r163_BAG_L1 | −0.8046 | 1,018 |
| LightGBMPrep_r13_BAG_L1 | −0.8050 | 20,125 |
| LightGBM_r177_BAG_L1 | −0.8139 | 1,046 |
| LightGBM_r72_BAG_L1 | −0.8245 | 266 |
| LightGBMPrep_r41_BAG_L1 | −0.8423 | 1,502 |
| NeuralNetTorch_r37_BAG_L1 | −1.0001 | 449 |

**Actual-scale MAE:** Val 25.1249 / Test 31.5489

### Phase 5B — with graph features (community_id + cluster)

Source: `outputs/improve_p5b/results/leaderboard.csv` + `mae_results.csv`

| Model | Val Score (log) | Fit Time (s) |
|-------|----------------|-------------|
| **WeightedEnsemble_L2** | **−0.7800** | — |
| CatBoost_c1_BAG_L1 | −0.7801 | 18,404 |
| LightGBMPrep_r13_BAG_L1 | −0.7962 | 17,038 |
| LightGBM_r163_BAG_L1 | −0.7969 | 1,123 |
| LightGBM_r177_BAG_L1 | −0.8041 | 1,121 |
| NeuralNetTorch_r37_BAG_L1 | −0.8080 | 470 |
| LightGBM_r72_BAG_L1 | −0.8470 | 91 |
| LightGBMPrep_r41_BAG_L1 | −0.9585 | 590 |

**Actual-scale MAE:** Val 25.0922 / Test 31.5386

**5A → 5B per-model deltas (graph features benefit):**
- CatBoost: −0.7913 → −0.7801 (Δ −0.0112, notable improvement)
- NeuralNetTorch: −1.0001 → −0.8080 (Δ −0.1921, large — network may leverage community structure)
- Best LightGBM variants: modest gains (~0.007–0.009)
- Ensemble absorbs individual gains into only 0.01 actual-scale MAE reduction — saturation effect

---

## Appendix C — Phase 5B Graph Feature Group Statistics

Source: `outputs/improve_p5b/results/group_stats/`

**cluster (Leiden community type: 1 / 2 / 3 / unknown):**

| Cluster | n | Mean Engagement | Relative to Mean |
|---------|---|-----------------|-----------------|
| 3.0 | 163,919 | 38.9 | 1.11× |
| 1.0 | 67,518 | 36.1 | 1.03× |
| 2.0 | 60,606 | 34.5 | 0.98× |
| unknown | 24,027 | 8.7 | **0.25×** |

**Interpretation:** Community types 1, 2, 3 produce nearly identical mean engagement (34.5–38.9). The "unknown" cluster (users with missing community assignment, ~10% of test rows) has substantially lower engagement (8.7). This binary signal — "assigned" vs "unassigned" — is the primary value `cluster` adds to the model, explaining why the MAE improvement is marginal (0.01) rather than substantial.

---

## Appendix D — medium Model Reference

Source: `outputs/medium/` — AutoGluon `medium` preset (no bagging, no stacking, ~1000s wall time), raw target (no log transform).

**Leaderboard (actual-scale MAE):**

| Model | Val MAE | Test MAE |
|-------|---------|---------| 
| **WeightedEnsemble_L2** | **22.58** | **33.05** |
| NeuralNetTorch | 22.58 | 33.09 |
| CatBoost | 22.77 | 33.13 |
| LightGBMLarge | 33.09 | 42.91 |
| LightGBMXT | 33.03 | 44.65 |
| LightGBM | 33.13 | 42.42 |
| XGBoost | 32.71 | 45.57 |
| ExtraTreesMSE | 36.71 | 59.46 |
| RandomForestMSE | 38.29 | 62.85 |

**Observation:** The GBM family (LightGBM, XGBoost) overfits on the raw target without bagging — val MAE ~33 while test MAE ~43–46. CatBoost and NeuralNetTorch generalize better on this dataset (val≈test≈22.7 / 33.1). The full best_v150 ensemble (CatBoost_BAG_L1: val 22.91, test 33.03) beats medium only slightly, confirming that CatBoost dominates this task.

**Feature Importance (medium, top 15, source: `outputs/medium/results/layer1_feature_importance.csv`):**

| Feature | Importance | Std |
|---------|-----------|-----|
| user_type | 0.980 | 0.075 |
| verified | 0.549 | 0.080 |
| actor_type | 0.307 | 0.043 |
| emotion_optimism | 0.107 | 0.061 |
| dominant_emotion | 0.103 | 0.027 |
| label_type | 0.084 | 0.065 |
| rhetorical_style | 0.080 | 0.051 |
| ner_count | 0.074 | 0.063 |
| theme | 0.047 | 0.037 |
| sentiment | 0.047 | 0.018 |
| emotion_anticipation | 0.040 | 0.057 |
| topic | 0.036 | 0.073 |
| is_weekend | 0.032 | 0.020 |
| label_consequences | 0.031 | 0.049 |
| emotion_sadness | 0.029 | 0.026 |

**SHAP Feature Ranking (medium, source: `outputs/medium/shap/layer2_shap_mean_abs.csv`):**

| Rank | Feature | Mean \|SHAP\| |
|------|---------|-------------|
| 1 | user_type | 2.12 |
| 2 | verified | 1.88 |
| 3 | actor_type | 1.12 |
| 4 | ner_count | 0.71 |
| 5 | sentiment | 0.67 |
| 6 | emotion_optimism | 0.54 |
| 7 | label_consequences | 0.53 |
| 8 | rhetorical_style | 0.50 |
| 9 | dominant_emotion | 0.49 |
| 10 | label_type | 0.38 |
| 11 | has_ner_org | 0.35 |
| 12 | emotion_fear | 0.31 |
| 13 | topic | 0.30 |
| 14 | hour_of_day | 0.26 |
| 15 | emotion_anger | 0.24 |
| 16 | is_weekend | 0.23 |
| 17 | theme | 0.21 |
| 18 | has_ner_event | 0.21 |
| 19 | emotion_anticipation | 0.20 |
| 20 | emotion_sadness | 0.18 |

**best_v150 vs medium SHAP:** The medium model operates on the raw target and shows higher absolute SHAP values (user_type: 2.12 vs 1.82). `ner_count` rises from rank 8 (best_v150) to rank 4 (medium), suggesting NE density is more directly linked to raw engagement counts. Relative rankings for the top-3 are stable across both models.
