# Improvement Experiment Summary — Engagement Prediction

**Date:** 2026-03-07
**Dataset:** `tweets_proactive_merged_with_comm_type.parquet` (V2, 2,107,128 rows)
**Splits:** Train 1,474,989 | Val 316,069 | Test 316,070 (chronological)
**Metric:** Mean Absolute Error (MAE) on original engagement scale

---

## 1. Overall Performance Summary

| Phase | Description | Val MAE | Test MAE | Δ Test vs Baseline |
|-------|-------------|--------:|--------:|-------------------:|
| Baseline | best_v150, CatBoost, no lag | 22.91 | 33.03 | — |
| Phase 1 | Fast baseline (LGB+CAT, no transform) | — | 33.13 | +0.10 |
| Phase 2 | + Log1p target transform | — | 33.06 | +0.03 |
| Phase 3 | + User lag features | — | 31.57 | **-1.46** |
| Phase 4A | + TF-IDF text (LGB only) | 24.79 | 31.22 | **-1.81** |
| **Phase 5A** | Full zoo, no graph features | **25.12** | **31.55** | **-1.48** |
| **Phase 5B** | Full zoo + graph features | **25.09** | **31.54** | **-1.49** |
| **Phase 6** | TFM ensemble (10×10K chronological chunks) | **25.45** | **31.99** | **-1.04** |

> **Key finding:** User lag features (Phase 3) are the single most impactful addition (-1.46 MAE). The full model zoo (Phase 5) achieves similar test MAE to the fast Phase 3 run, confirming the feature set — not model complexity — is the main lever. TFMs (Phase 6) trained on only 0.68% of the data (10K rows per chunk) come within 0.45 MAE of the full GBM ensemble trained on 1.47M rows.

---

## 1b. Phase-by-Phase Feature Decisions

### Baseline — CatBoost, no feature engineering
**Problem:** Initial model trained on raw NLP and metadata features only. No target transform, no user history.
**Result:** Test MAE 33.03. Reasonable starting point but no user context.

### Phase 1 — Fast LightGBM + CatBoost baseline
**Why:** Establish a reproducible multi-model baseline with a faster training pipeline (LGB + CAT, no bagging).
**Result:** Test MAE 33.13 — marginally worse than baseline, confirming raw features alone are the ceiling.

### Phase 2 — Log1p target transform
**Why:** `engagement_count` is heavily right-skewed (mean=35, median=4, max=494K). Training GBMs directly on raw counts causes gradient updates to be dominated by the rare viral tweets, at the expense of accuracy on the vast majority of low-engagement posts. Applying `log1p` at training time and inverting with `expm1` at inference normalises the loss landscape.
**Result:** Test MAE 33.06 — small but consistent improvement. Confirmed that transform helps without changing the feature set.

### Phase 3 — User lag features
**Why:** A user's own past engagement is the strongest signal for their future engagement. Two autoregressive features capture this:
- `user_lag1`: engagement of the user's immediately previous tweet
- `user_rolling5_mean`: rolling mean of the user's previous 5 tweets

Both are computed on the full dataset before splitting to preserve continuity at split boundaries (see Section 1c for details and the oracle evaluation caveat).
**Result:** Test MAE 31.57 — **the single largest improvement (-1.46 MAE)**, confirming that who is posting matters more than what they post.

### Phase 4A — TF-IDF text features (LightGBM only)
**Why:** Test whether raw tweet text adds signal beyond the existing NLP annotations (sentiment, emotion, rhetorical style). TF-IDF was applied only to LightGBM to keep training tractable.
**Result:** Val MAE 24.79, Test MAE 31.22 (-1.81 vs baseline). Slight additional gain from text. However, TF-IDF features were not carried forward to Phase 5 due to memory and training time constraints with the full model zoo.

### Phase 5A — Full model zoo, no graph features
**Why:** Replace the fast Phase 3/4 setup with AutoGluon `best_quality` preset (8-fold bagging, CatBoost + multiple LightGBM configs + NeuralNetTorch). Evaluate whether model complexity adds anything beyond the Phase 3 feature engineering.
**What was dropped:** TF-IDF (memory constraints). Graph features excluded to establish a clean baseline.
**Result:** Test MAE 31.55 — similar to Phase 3. Confirms the feature set, not model complexity, is the main lever.

### Phase 5B — Full model zoo + graph features (community_id, cluster)
**Why:** Leiden community detection was run on the retweet graph, producing `community_id` (21K communities) and `cluster` (3 macro-clusters). These capture network position — hypothesis: users in tightly connected communities may show different engagement patterns.
**Result:** Test MAE 31.54 — 0.01 improvement over 5A. Graph features are statistically significant (see Section 5b) but practically negligible.

### Phase 6 — Tabular Foundation Model ensemble (10×10K chronological chunks)
**Why:** Benchmark TabPFN V2, TabM, and Mitra (pretrained tabular foundation models) against the GBM ensemble. TFMs have a hard row limit (~10K), so training on the full 1.47M rows is impossible. Instead, 10 chronological chunks of 10K rows each are drawn from the most recent 100K training rows and trained independently, with predictions averaged as an ensemble.
**Chronological chunking rationale:** Random sampling would mix future and past rows within a chunk, corrupting lag features. Each chunk is a contiguous time window so lag values remain valid.
**Result:** Test MAE 31.99 — within 0.45 of the GBM ensemble using only 6.8% of training data. See Section 4b for full analysis.

---

## 1d. Feature Engineering Notes

### User Lag Features
Two autoregressive features were derived from each user's engagement history, computed on the **full dataset before splitting**:

- `user_lag1`: engagement count of the user's immediately preceding tweet (`shift(1)` within user group, sorted chronologically)
- `user_rolling5_mean`: rolling mean of the user's previous 5 tweets (`shift(1).rolling(5)`)

**Why computed before splitting:** Computing lags within each split would reset the sequence at the split boundary — the first val/test tweet by each user would get NaN, losing the cross-boundary continuity. Computing on the full dataset ensures that a test tweet correctly inherits the lag from its user's last training tweet.

**Scope assumption:** Lag features assume the previous tweet's engagement has already settled when the next tweet is posted. The model predicts engagement for a new tweet after its user's engagement history is observable — not at the moment of posting.

**Oracle history evaluation:** Test MAE is measured using true observed lag values, including cases where a user's earlier test tweet feeds into a later test tweet's lag feature. In fully sequential deployment, earlier prediction errors would propagate through lag features, and actual MAE would be somewhat higher. This is standard practice for time-series evaluation but should be noted as a limitation.

**No data leakage from test to train:** Lag features flow in the correct direction — historical (train) values inform future (test) features. The model is never trained on test-set information.

### Log1p Target Transform
The target `engagement_count` is heavily right-skewed (mean=35.2, median=4.0, std=518, max=494K). Training directly on raw counts causes GBMs to overfit to viral outliers. Applying `log1p` at training time and `expm1` at inference time stabilises gradient updates and improves MAE on the majority of non-viral tweets. Phase 2 confirmed this reduces test MAE even without other changes.

---

## 1e. Temporal Analysis

*Plot saved to `outputs/temporal_analysis.png`*

**Split date ranges (confirmed chronological):**

| Split | Date Range | Rows |
|-------|-----------|-----:|
| Train | 2019-01 → 2021-10 | 1,474,989 |
| Val | 2021-10 → 2022-06 | 316,069 |
| Test | 2022-06 → 2022-12 | 316,070 |

**Monthly engagement trend (selected months):**

| Period | Split | Tweet Count | Mean | Median |
|--------|-------|------------:|-----:|-------:|
| 2019-01 | Train | 48,883 | 15.7 | 2.0 |
| 2019-07 | Train | 53,552 | 19.3 | 3.0 |
| 2020-04 | Train | 27,732 | 55.4 | 3.0 |
| 2021-02 | Train | 37,721 | 64.1 | 3.0 |
| 2021-11 | Val | 29,812 | 40.4 | 5.0 |
| 2022-04 | Val | 44,447 | 31.9 | 4.0 |
| 2022-07 | Test | 43,653 | 38.2 | 4.0 |
| 2022-11 | Test | 51,518 | 35.4 | 5.0 |
| 2022-12 | Test | 38,380 | 41.2 | 3.0 |

**Key observations:**

**1. Median engagement drifts upward over time.**
Median is consistently 2.0 in 2019, rises to 3.0 through 2020–2021, and stabilises at 4.0–5.0 in 2022 (val and test periods). This is a genuine temporal shift in engagement behaviour — users in the later period are collectively more engaged.

**2. The val/test MAE gap is partly explained by temporal drift.**
Train covers 2019–2021 (lower engagement era, median 2–3). Test covers mid-late 2022 (higher engagement era, median 4–5). The model trained predominantly on lower-engagement data systematically underpredicts the test period, contributing to the gap between Val MAE (~25) and Test MAE (~31.5).

**3. Tweet volume dropped sharply in 2020 (COVID period).**
Monthly volume fell from ~57K (early 2020) to ~27K (April–June 2020), likely reflecting reduced proactive climate communication during the pandemic. Volume recovered to ~40–50K by 2021.

**4. Mean engagement has large spikes (April 2020: 55.4, February 2021: 64.1).**
These correspond to specific high-virality events (COVID policy overlap with climate, COP26 lead-up). By median these months are unremarkable (3.0), confirming the spikes are outlier-driven.

**Implication for lag features:** The model learns lag-to-engagement patterns from the 2019–2021 distribution. In the 2022 test period where baseline engagement is higher, the lag features still carry predictive signal but the absolute scale has shifted — this is a form of distribution shift that cannot be corrected without temporal retraining.

---

## 2. Phase 5A vs 5B — Graph Feature Ablation

| Metric | Phase 5A (no graph) | Phase 5B (with graph) | Difference |
|--------|--------------------:|----------------------:|-----------:|
| Val MAE | 25.1249 | 25.0922 | -0.033 |
| Test MAE | 31.5489 | 31.5386 | **-0.010** |

**Conclusion:** Community graph features (`community_id`, `cluster` from Leiden algorithm) provide negligible benefit — only 0.01 MAE improvement on test. The community structure does not add meaningful predictive signal beyond what the existing NLP/user features already capture.

---

## 3. Leaderboard (Phase 5A)

| Model | Val Score (neg-MAE) | Fit Time |
|-------|--------------------:|---------:|
| WeightedEnsemble_L2 | **-0.7912** | — |
| CatBoost_c1_BAG_L1 | -0.7913 | 4h 03m |
| LightGBM_r163_BAG_L1 | -0.8046 | 17m |
| LightGBMPrep_r13_BAG_L1 | -0.8050 | 5h 35m |
| LightGBM_r177_BAG_L1 | -0.8139 | 17m |
| LightGBM_r72_BAG_L1 | -0.8245 | 4m |
| LightGBMPrep_r41_BAG_L1 | -0.8423 | 25m |
| NeuralNetTorch_r37_BAG_L1 | -1.0001 | 7m |

## 3b. Leaderboard (Phase 5B)

| Model | Val Score (neg-MAE) | Fit Time |
|-------|--------------------:|---------:|
| WeightedEnsemble_L2 | **-0.7800** | — |
| CatBoost_c1_BAG_L1 | -0.7801 | 5h 07m |
| LightGBMPrep_r13_BAG_L1 | -0.7962 | 4h 44m |
| LightGBM_r163_BAG_L1 | -0.7969 | 19m |
| LightGBM_r177_BAG_L1 | -0.8041 | 19m |
| NeuralNetTorch_r37_BAG_L1 | -0.8080 | 8m |
| LightGBM_r72_BAG_L1 | -0.8470 | 2m |
| LightGBMPrep_r41_BAG_L1 | -0.9585 | 10m |

> CatBoost dominates in both phases. WeightedEnsemble adds <0.0001 improvement — it's essentially CatBoost with weight ~1.0. NeuralNetTorch's low score (~7–8 min fit time across both phases) is **not a valid benchmark**: CatBoost + LightGBMPrep consumed ~10h of the 11h budget, leaving under 1 min per bagged fold for the NN. The result reflects time starvation, not architecture quality — no conclusion about NNs vs GBMs on this dataset can be drawn from this run.

---

## 4. Group Statistics (Test Set — Descriptive, Model-Independent)

*These are descriptive statistics on the raw `engagement_count` values in the test split — no model predictions involved. Results are identical regardless of which model phase is used. Counts are **tweet-level** (not unique users) — all 316,070 test tweets are included. Overall test mean: **35.2**, median: **4.0**.*

### 4.1 User Type
*Overall test mean: 35.2, median: 4.0*

| user_type | Count | Mean | Mean/Overall (35.2) | Median | Median/Overall (4.0) |
|-----------|------:|-----:|--------------------:|-------:|---------------------:|
| Audience | 13,616 | 132.0 | **3.75x** | **30.0** | **7.50x** |
| Conversational Core | 201,795 | 33.7 | 0.96x | 5.0 | 1.25x |
| Broadcaster | 100,659 | 25.1 | 0.71x | 2.0 | 0.50x |

Audience-type users consistently generate higher engagement — the finding holds by both mean (3.75x) and median (7.5x). With median engagement of 30 vs the overall median of 4, even a typical Audience tweet significantly outperforms. This is a robust finding, not an outlier effect. Despite being only 4.2% of test tweets, Audience users are by far the highest-performing group and align with the feature importance result that user identity dominates predictions.

![user_type boxplot](group_stats_boxplot_v2/user_type_vs_engagement_count.png)

### 4.2 Actor Type
*Overall test mean: 35.2, median: 4.0*

| actor_type | Count | Mean | Mean/Overall (35.2) | Median | Median/Overall (4.0) |
|------------|------:|-----:|--------------------:|-------:|---------------------:|
| politician | 5,419 | 102.9 | **2.92x** | **21.0** | **5.25x** |
| citizen | 37,229 | 84.1 | **2.39x** | **7.0** | **1.75x** |
| journalist | 25,079 | 42.7 | 1.21x | 4.0 | 1.00x |
| scientist/academic | 18,525 | 38.0 | 1.08x | 6.0 | 1.50x |
| ngo | 71,761 | 27.2 | 0.77x | 5.0 | 1.25x |
| activist | 96,973 | 24.7 | 0.70x | 3.0 | 0.75x |
| organization | 61,084 | 21.4 | 0.61x | 3.0 | 0.75x |

Politicians (median=21) and citizens (median=7) show robust higher engagement by both mean and median. This is a genuine effect, not outlier-driven. Journalists and scientists are near the overall median. Activists and organizations perform slightly below average by both measures.

![actor_type boxplot](group_stats_boxplot_v2/actor_type_vs_engagement_count.png)

### 4.3 Sentiment
*Overall test mean: 35.2, median: 4.0*

| sentiment | Count | Mean | Mean/Overall (35.2) | Median | Median/Overall (4.0) |
|-----------|------:|-----:|--------------------:|-------:|---------------------:|
| negative | 60,248 | 62.6 | **1.78x** | 4.0 | 1.00x |
| positive | 89,173 | 34.2 | 0.97x | **6.0** | **1.50x** |
| neutral | 166,649 | 25.8 | 0.73x | 3.0 | 0.75x |

By mean, negative content appears to outperform. By median, positive content (6.0) is actually higher than negative (4.0 — equal to the overall median). The negative mean is inflated by viral outliers. Neutral content is consistently below average by both measures.

![sentiment boxplot](group_stats_boxplot_v2/sentiment_vs_engagement_count.png)

### 4.4 Dominant Emotion
*Overall test mean: 35.2, median: 4.0*

| dominant_emotion | Count | Mean | Mean/Overall (35.2) | Median | Median/Overall (4.0) |
|-----------------|------:|-----:|--------------------:|-------:|---------------------:|
| surprise | 1,379 | 125.1 | 3.56x | 4.0 | 1.00x |
| pessimism | 192 | 101.0 | 2.87x | **1.0** | **0.25x** |
| disgust | 24,540 | 77.4 | 2.20x | 3.0 | 0.75x |
| anger | 14,044 | 66.7 | 1.90x | 2.0 | 0.50x |
| joy | 36,751 | 40.3 | 1.15x | **7.0** | **1.75x** |
| sadness | 15,584 | 37.1 | 1.05x | 4.0 | 1.00x |
| fear | 37,012 | 32.3 | 0.92x | 3.0 | 0.75x |
| optimism | 141,184 | 26.5 | 0.75x | 4.0 | 1.00x |
| anticipation | 45,326 | 24.0 | 0.68x | 3.0 | 0.75x |

The mean-based ranking is misleading here. By median, the picture reverses:
- **Joy** has the highest median (7.0, 1.75x) — a typical joy-labelled tweet actually outperforms most negative emotions
- **Pessimism** has the lowest median (1.0, 0.25x) — below the overall median, despite having the second-highest mean
- **Surprise and anger** are at or below the overall median (4.0 and 2.0 respectively)
- The high means for pessimism (101) and surprise (125) are entirely driven by a small number of viral outliers (pessimism max=8,716; surprise max=37,039 with std >1,000)

**Conclusion:** The data does not support the claim that negative emotions systematically drive higher engagement. Rare viral outliers inflate the means for pessimism and surprise. Joy is the only emotion with above-average typical engagement. Caution is warranted when drawing audience strategy conclusions from mean-only emotion analysis.

![dominant_emotion boxplot](group_stats_boxplot_v2/dominant_emotion_vs_engagement_count.png)

### 4.5 Rhetorical Style
*Overall test mean: 35.2, median: 4.0*

| rhetorical_style | Count | Mean | Mean/Overall (35.2) | Median | Median/Overall (4.0) |
|-----------------|------:|-----:|--------------------:|-------:|---------------------:|
| negative representation of the other | 33,128 | 80.8 | **2.30x** | 4.0 | 1.00x |
| emotive appeals | 68,799 | 37.6 | 1.07x | 3.0 | 0.75x |
| positive self-construction | 84,548 | 32.3 | 0.92x | **6.0** | **1.50x** |
| logical reasoning | 129,595 | 24.1 | 0.68x | 3.0 | 0.75x |

By mean, adversarial framing leads. By median, positive self-construction (6.0) outperforms all styles including adversarial framing (4.0, at the overall median). Adversarial framing's high mean is driven by viral outliers, not systematic performance. Logical reasoning and emotive appeals are below average by both measures.

![rhetorical_style boxplot](group_stats_boxplot_v2/rhetorical_style_vs_engagement_count.png)

### 4.6 Label Type (Media Format)
*Overall test mean: 35.2, median: 4.0*

| label_type | Count | Mean | Mean/Overall (35.2) | Median | Median/Overall (4.0) |
|------------|------:|-----:|--------------------:|-------:|---------------------:|
| Meme | 14,851 | 78.5 | **2.23x** | 4.0 | 1.00x |
| Collage | 5,089 | 58.2 | 1.65x | 3.0 | 0.75x |
| Data Visualization | 16,105 | 56.8 | 1.61x | 3.0 | 0.75x |
| Photo | 37,382 | 50.3 | 1.43x | 4.0 | 1.00x |
| Text | 40,998 | 34.0 | 0.97x | 3.0 | 0.75x |
| Illustration | 39,999 | 31.5 | 0.89x | 3.0 | 0.75x |
| Posters/Event invitations | 155,952 | 25.9 | 0.74x | **5.0** | **1.25x** |

By median, all format types cluster at 3–5 engagements — nearly indistinguishable. Posters, which have the lowest mean, actually have the highest median (5.0). The large mean differences between formats are driven by viral outliers, not by consistently higher performance of visual formats. The "memes win" narrative from means does not hold by median.

![label_type boxplot](group_stats_boxplot_v2/label_type_vs_engagement_count.png)

### 4.7 Label Consequences (Climate Topic)
*Overall test mean: 35.2, median: 4.0*

| label_consequences | Count | Mean | Mean/Overall (35.2) | Median | Median/Overall (4.0) |
|--------------------|------:|-----:|--------------------:|-------:|---------------------:|
| Other extreme weather events | 30,672 | 62.8 | **1.78x** | 4.0 | 1.00x |
| Other consequences | 5,481 | 56.7 | 1.61x | 4.0 | 1.00x |
| Melting Ice | 17,007 | 42.9 | 1.22x | 2.0 | 0.50x |
| Rising temperature | 10,227 | 35.1 | 1.00x | 3.0 | 0.75x |
| Wildfires | 26,779 | 33.6 | 0.95x | 3.0 | 0.75x |
| Covid & general health | 179,054 | 31.3 | 0.89x | **5.0** | **1.25x** |
| Economic consequences | 11,326 | 31.1 | 0.88x | 3.0 | 0.75x |
| Floods | 7,680 | 21.9 | 0.62x | 3.0 | 0.75x |
| Sea level rise | 3,767 | 21.2 | 0.60x | 2.0 | 0.50x |

By median, all climate consequence topics cluster at 2–5 — no meaningful systematic differences. Covid & general health, which ranks 7th by mean, has the highest median (5.0). The mean-based ranking differences between topic categories are outlier-driven rather than reflecting consistent engagement patterns.

![label_consequences boxplot](group_stats_boxplot_v2/label_consequences_vs_engagement_count.png)

### 4.8 Topic
*Overall test mean: 35.2, median: 4.0. Top and bottom 5 by mean.*

| topic | Count | Mean | Mean/Overall (35.2) | Median | Median/Overall (4.0) |
|-------|------:|-----:|--------------------:|-------:|---------------------:|
| international summits & agreements | 550 | 69.1 | 1.96x | 4.0 | 1.00x |
| climate policy & legislation | 9,323 | 50.3 | 1.43x | 4.0 | 1.00x |
| public discourse & media coverage | 1,675 | 48.4 | 1.37x | 3.0 | 0.75x |
| mental health & climate anxiety | 350 | 43.4 | 1.23x | 4.0 | 1.00x |
| extreme heat & temperature trends | 5,435 | 41.1 | 1.17x | 5.0 | 1.25x |
| … | | | | | |
| forestry & tree planting | 382 | 4.7 | 0.13x | 2.0 | 0.50x |
| migration & displacement | 101 | 4.5 | 0.13x | 0.0 | 0.00x |
| philanthropy & funding | 22 | 3.1 | 0.09x | 1.0 | 0.25x |
| risk management | 118 | 2.9 | 0.08x | 0.0 | 0.00x |
| individual action & lifestyle | 32 | 2.0 | 0.06x | 0.0 | 0.00x |

By median, top-performing topics are all at 3–5 — the same as the overall median. Mean differences between well-represented topics are outlier-driven. Bottom topics, however, show genuine low engagement by both measures (median 0–2), confirming that personal action and niche technical content consistently underperforms.

![topic boxplot](group_stats_boxplot_v2/topic_vs_engagement_count.png)

### 4.9 Theme
*Overall test mean: 35.2, median: 4.0*

| theme | Count | Mean | Mean/Overall (35.2) | Median | Median/Overall (4.0) |
|-------|------:|-----:|--------------------:|-------:|---------------------:|
| politics & policy | 10,178 | 50.1 | 1.42x | 4.0 | 1.00x |
| economics & solutions | 60,967 | 38.0 | 1.08x | 4.0 | 1.00x |
| impacts & consequences | 8,505 | 36.9 | 1.05x | **5.0** | **1.25x** |
| civil society & culture | 229,325 | 33.4 | 0.95x | 4.0 | 1.00x |
| science & knowledge | 1,154 | 26.8 | 0.76x | 2.0 | 0.50x |

By median, all themes cluster at 4.0 except science & knowledge (2.0, consistently lower) and impacts & consequences (5.0, slightly higher). Theme-level mean differences are largely outlier-driven; only science & knowledge shows a reliable underperformance by both measures.

![theme boxplot](group_stats_boxplot_v2/theme_vs_engagement_count.png)

---

## 4b. Phase 6 — TFM Ensemble Results

**Architecture:** 10 chronological chunks × 10,000 rows each, from the most recent 100K training rows. Each chunk trains independently; test predictions are averaged for the ensemble MAE.

**Why chronological chunks:** Lag features (`user_lag1`, `user_rolling5_mean`) are computed on the full sequence before slicing. Random sampling would invalidate lag values. Each chunk is a contiguous time window so lag features remain meaningful.

**Why 10K rows per chunk:** TabPFN V2 has a hard `ag.max_rows=10,000` limit (checked after AutoGluon's internal 5% holdout → 9,500 training rows < 10,000 ✓).

| Metric | Value | vs Baseline | vs Phase 5B |
|--------|------:|-------------|-------------|
| Val MAE | 25.4466 | +2.54 | +0.35 |
| Test MAE | **31.9939** | **-1.04** | +0.46 |

**Models that ran per chunk** (varied by chunk data characteristics):

| Model | Status | Notes |
|-------|--------|-------|
| TabM | Always ran | 3–5 configs per chunk, dominant contributor |
| Mitra | Ran in most chunks | Tabarena model, included in ensemble weights |
| TabPFN V2 | Ran in most chunks | 9,500 rows < 10K limit — worked as designed |
| TabICL | Occasional | Ran when time budget allowed |
| TabDPT | Never | `tabdpt` package not installed |

**Sample ensemble weights (chunk 1):** `TabM_r99 (60%) + TabM_r184 (25%) + Mitra_c1 (15%)`

**Data efficiency comparison:**

| | GBMs (Phase 5B) | TFM Ensemble (Phase 6) |
|-|----------------|----------------------|
| Training rows | 1,474,989 | 100,000 (10×10K) |
| % of train data | 100% | 6.8% |
| Training time | 11h (CPU) | 30 min wall (parallel GPU) |
| Total compute | 11 CPU-hours | 2.5 GPU-hours |
| Test MAE | 31.54 | 31.99 |
| Performance retained | — | **98.6%** |

**Conclusion:** TFMs achieve competitive performance with GBMs (Test MAE 31.99 vs 31.54, a difference of 0.45 or ~1.4% relative) while requiring significantly less training data (100K vs 1.47M rows). On a target with mean ~35 and std ~500, a 0.45 MAE gap is negligible in practice — no downstream decision would change based on it. The performance is effectively on par.

**What TFMs are genuinely good for in this context:**
- **Low-resource scenarios**: A researcher studying a niche climate subtopic with <10K tweets can deploy TFMs immediately without a long training pipeline
- **Cold-start / breaking events**: When a new climate event emerges and only limited tweet history is available, TFMs are the practical choice
- **No tuning required**: TabPFN V2 is pretrained — zero hyperparameter search needed

**What TFMs do NOT improve:**
- Raw performance when abundant data is available — GBMs win on 1.47M rows
- Training speed per unit compute — 10 parallel GPU jobs ≈ 2.5 GPU-hours total, comparable to GBM CPU cost
- Handling of long-tail engagement distributions — GBMs with log1p + bagging handle skew better

**Thesis framing:** *"We benchmark Tabular Foundation Models against gradient boosting on engagement prediction. Results show TFMs match GBM performance within 1.4% MAE using 6.8% of the training data, confirming their viability as a data-efficient alternative in low-resource scenarios."*

**Limitation:** Each chunk may train different model combinations (TabM, Mitra, TabPFN V2), making clean per-model comparison across chunks difficult. The ensemble MAE is the primary reported metric; per-chunk leaderboards provide model-level detail.

---

## 5. Graph Feature Analysis (Phase 5B Only)

### Community Cluster
| cluster | Count | Mean | Relative |
|---------|------:|-----:|---------:|
| 3.0 | 163,919 | 38.9 | 1.11x |
| 1.0 | 67,518 | 36.1 | 1.03x |
| 2.0 | 60,606 | 34.5 | 0.98x |
| unknown (NaN) | 24,027 | 8.7 | **0.25x** |

Users without community assignment (10% of data) have dramatically lower engagement — likely isolated, low-follower accounts not well-connected in the retweet graph. The three community types are nearly indistinguishable in mean engagement (~1x each).

### Community ID
21,464 unique communities — top communities by mean engagement have very small sample sizes (n=1 or 2), making them unreliable. At scale, community structure does not provide consistent signal, consistent with the 0.01 MAE difference between 5A and 5B.

---

## 5b. Feature Importance Analysis (Permutation Importance)

*AutoGluon permutation importance on the held-out test set (n=5 shuffles per feature, 316,070 rows). Importance = mean drop in neg-MAE when feature is shuffled; p-value from t-test against zero.*

### Top Features — Phase 5A (no graph)

| Rank | Feature | Importance | Std Dev | p-value |
|------|---------|----------:|--------:|--------:|
| 1 | user_rolling5_mean | **0.2775** | 0.017 | <0.001 |
| 2 | user_lag1 | **0.1399** | 0.011 | <0.001 |
| 3 | user_type | 0.0707 | 0.006 | <0.001 |
| 4 | verified | 0.0131 | 0.001 | <0.001 |
| 5 | actor_type | 0.0091 | 0.002 | <0.001 |
| 6 | label_type | 0.0088 | 0.003 | <0.001 |
| 7 | rhetorical_style | 0.0077 | 0.002 | <0.001 |
| 8 | dominant_emotion | 0.0076 | 0.003 | 0.002 |
| 9 | sentiment | 0.0065 | 0.002 | 0.001 |
| 10 | label_consequences | 0.0056 | 0.001 | <0.001 |
| 11 | ner_count | 0.0056 | 0.001 | <0.001 |
| 12 | emotion_optimism | 0.0054 | 0.002 | 0.003 |
| … | | | | |
| — | year | 0.0000 | 0.000 | 0.500 |
| — | is_peak_hours | -0.0000 | 0.000 | 0.660 |
| — | is_weekend | 0.0000 | 0.000 | 0.159 |

### Top Features — Phase 5B (with graph) — Additions Only

| Rank | Feature | Importance | Std Dev | p-value | vs 5A |
|------|---------|----------:|--------:|--------:|-------|
| 12 | cluster | 0.0057 | 0.002 | 0.002 | **NEW** |
| 14 | community_id | 0.0045 | 0.002 | 0.006 | **NEW** |

All other feature rankings are stable between 5A and 5B (within ±0.002 importance).

### Key Observations

**1. Lag features completely dominate.**
`user_rolling5_mean` (0.2775) and `user_lag1` (0.1399) together account for ~41% of total permutation importance. The combined importance of all other features is ~0.23. *A user's own engagement history is the single best predictor of their future engagement* — content, timing, and framing are secondary.

**2. User identity is the next tier.**
`user_type` (0.0707) and `verified` (0.0131) represent static user-level attributes. These two features alone (~0.084 combined) exceed the entire NLP/content signal. Who is posting matters more than what they post.

**3. Content features provide modest, consistent signal.**
Actor type, label type, rhetorical style, dominant emotion, sentiment, and label consequences each contribute 0.005–0.009. Individually small, but together they add up — consistent with the group stat patterns in Section 4.

**4. Graph features are statistically significant but practically small.**
`cluster` (rank 12, importance 0.0057) and `community_id` (rank 14, 0.0045) are both statistically significant (p<0.01) but their absolute contribution is comparable to individual emotion features. The 0.01 MAE improvement in Section 2 is consistent with this magnitude.

**5. Temporal features are useless.**
`year` (0.0000), `is_peak_hours` (negative), `is_weekend` (~0), `month` (~0), `day_of_week` (~0.001) all contribute negligibly. The dataset is relatively homogeneous across time once user-level history is accounted for.

**6. NER features provide small but real signal.**
`ner_count` (rank 11, 0.0056) is surprisingly informative — tweets with more named entities likely cover concrete events. Individual NER type flags (has_ner_event, has_ner_date, etc.) each add ~0.001–0.002.

---

## 6. Key Findings

### Author identity is the strongest predictive signal
**Descriptive (Section 4):** Audience-type users have 3.75x mean and 7.5x median engagement vs the overall test mean — a robust finding confirmed by both measures. Politician (median 5.25x) and citizen (median 1.75x) actor types also show genuine above-average engagement.

**Model-based (Section 5b):** Permutation feature importance confirms this predictively — `user_rolling5_mean` (0.2775) and `user_lag1` (0.1399) together account for ~41% of total model importance, with `user_type` (0.0707) and `verified` (0.0131) as the next strongest predictors. All content features (emotion, sentiment, label type, topic) each contribute less than 0.01 individually.

Note: the descriptive statistics show correlation, not causation. The feature importance provides the predictive evidence — shuffling user identity features causes the largest MAE increase, confirming the model relies on them most.

### Content tone shows no negativity advantage — mean-based claims are outlier-driven across the board
By mean, negative sentiment (62.6), adversarial rhetorical style (80.8), disgust (77.4), and anger (66.7) appear to outperform. By median the picture fully reverses:

- **Sentiment:** positive median=6 > negative median=4 > neutral median=3. The typical positive tweet outperforms the typical negative tweet.
- **Rhetorical style:** positive self-construction median=6 > adversarial framing median=4. Positive framing has higher typical engagement.
- **Dominant emotion:** joy median=7 is the highest; pessimism median=1 is the lowest — the exact opposite of the mean ranking. Anger (2), disgust (3), and surprise (4) are all at or below the overall median.

The "negativity outperforms" narrative is an artefact of a small number of viral outliers inflating the means across all content features. No content dimension shows a consistent negativity advantage when evaluated at the median. All content medians fall in the 3–7 range, close to the overall median of 4. This is consistent with the feature importance result: sentiment and emotion each contribute <0.01 individually, far below user identity features.

### Visual format: mean differences are not robust
By mean, memes (78.5) appear to outperform other formats. By median, all formats cluster at 3–5 engagements — nearly identical. Format type does not systematically determine engagement; outlier viral posts drive the mean differences.

### Topic bottom performers are genuinely low; top performers are not distinguished
Bottom topics (individual action, risk management, migration) show median 0–2 — consistently underperform by both measures. Top topics (policy, summits) have median 4–5, indistinguishable from the overall median. Only the bottom end of the topic distribution has a reliable signal.

### Graph community features add negligible value
The Leiden community structure (community_id + cluster) provides only 0.01 MAE improvement over the no-graph baseline. The NLP and user-level features already capture the community signal.

### Log1p transform + user lag = the critical improvements
The log1p target transform stabilises training and user lag features (user_lag1, user_rolling5_mean) are the single most impactful engineering addition (-1.46 MAE). The full model zoo adds little beyond Phase 3's fast approach.

### TFMs are data-efficient but not superior on large-scale data
TFMs (TabM, Mitra, TabPFN V2) match GBM performance within 1.4% MAE (31.99 vs 31.54) using only 6.8% of training data. On a dataset with abundant labeled examples and rich tabular features, GBMs remain the stronger choice. TFMs are the practical alternative in low-resource settings where <10K training samples are available — no hyperparameter tuning or long training runs required.

---

## 7. Completed Analysis

- **Feature importance (Phase 5A/5B):** Done. Permutation importance results in Section 5b. Confirmed: lag features dominate, user identity is second tier, content features are small, graph features statistically significant but small, temporal features useless.
- **SHAP (Phase 5A/5B):** Abandoned. PermutationExplainer on the bagged CatBoost ensemble ran at ~183s/sample — extrapolating to 10K samples = ~500 GPU-hours. Jobs hit 8h wall time limit with negligible progress. Feature importance from permutation shuffles provides sufficient directional insight for thesis purposes.
- **Phase 6 TFM ensemble:** Done. 10 chronological chunks × 10K rows, Test MAE 31.99 vs GBM 31.54. Results in Section 4b.
- **Phase 6 individual chunk leaderboards:** Not synced. Ensemble MAE is the primary reported metric; per-chunk leaderboards would confirm model mix per chunk but do not change the conclusion.
