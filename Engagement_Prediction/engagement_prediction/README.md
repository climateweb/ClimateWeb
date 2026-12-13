# Engagement Prediction

Predicts `engagement_count` (likes + retweets + replies) for climate-related tweets using AutoGluon on BWUniCluster 3.0.

## Directory Structure

```
engagement_prediction/
├── config.py          # All paths, targets, model settings — edit here only
├── preprocess.py      # Data loading, feature engineering, train/val/test split
├── train.py           # AutoGluon TabularPredictor training + leaderboard
├── analyze.py         # Feature importance (L1), SHAP (L2), group stats (L3)
├── predict.py         # Inference on new/unseen tweets
├── run_h100.sh        # SLURM job script (do not submit directly)
├── submit.sh          # Wrapper — always use this to submit jobs
└── sync_hpc.sh        # Helper to sync code/data between local and HPC
```

## Reproduce on BWUniCluster 3.0

### 1. First-time setup (run once)

SSH into the cluster and clone the repo into `$HOME`:

```bash
ssh <your_username>@uc3.scc.kit.edu
git clone https://github.com/climateweb/ClimateWeb.git $HOME/ClimateWeb
```

Create the workspace directories for data and outputs:

```bash
mkdir -p /pfs/work9/workspace/scratch/<your_username>-topic_modeling_data/engagement_prediction/data
mkdir -p /pfs/work9/workspace/scratch/<your_username>-topic_modeling_data/engagement_prediction/outputs
```

Update `config.py` with your username:

```python
# Line 11 in config.py — replace <your_username> with your username
_HPC_ROOT = Path("/pfs/work9/workspace/scratch/<your_username>-topic_modeling_data/engagement_prediction")
```

### 2. Upload the data

The input file `tweets_proactive_merged.parquet` is not in git (too large). Copy it to the workspace:

```bash
# From your local machine (after running ./sync_hpc.sh open):
./sync_hpc.sh push-data

# Or copy directly on the cluster from a shared location
cp /path/to/tweets_proactive_merged.parquet \
   /pfs/work9/workspace/scratch/<your_username>-topic_modeling_data/engagement_prediction/data/
```

### 3. Submit a job

Always use `submit.sh` — it pre-creates the logs directory before SLURM tries to write to it.

```bash
cd $HOME/ClimateWeb/Engagement_Prediction/engagement_prediction

# Test run — A100, 30 min, medium_quality preset (check env + preprocess)
./submit.sh

# Full production run — H100, 9h, extreme preset
./submit.sh --full
```

Monitor:
```bash
squeue -u $USER
tail -f /pfs/work9/workspace/scratch/$USER-topic_modeling_data/engagement_prediction/logs/slurm_<job_id>.err
```

### 4. Pipeline steps (run automatically by the job)

| Step | Script | Output |
|------|--------|--------|
| 1 | `preprocess.py` | `outputs/splits/{train,val,test}.parquet` |
| 2 | `train.py` | `outputs/model/`, `outputs/results/leaderboard.csv` |
| 3 | `analyze.py` | Feature importance, SHAP plots, group stats (see below) |

### 5. Download results

```bash
# From your local machine:
./sync_hpc.sh pull-outputs   # downloads results/, shap/, splits/ (skips large model/)
./sync_hpc.sh pull-model     # also downloads the model weights (several GB)
```

## Output Files

```
outputs/
├── splits/
│   ├── train.parquet
│   ├── val.parquet
│   └── test.parquet
├── model/                              # AutoGluon model directory
├── results/
│   ├── leaderboard.csv                 # All models ranked by MAE
│   ├── layer1_feature_importance.csv
│   ├── layer1_feature_importance.png
│   └── layer3_group_stats_summary.png
└── shap/
    ├── layer2_shap_values.csv
    ├── layer2_shap_mean_abs.csv
    ├── layer2_shap_beeswarm.png
    └── layer2_shap_bar.png
```

## Run Inference on New Data

```bash
python predict.py \
  --input /path/to/new_tweets.parquet \
  --output /path/to/predictions.csv
```

The model must already be trained (`outputs/model/` must exist).

## Key Configuration (`config.py`)

| Setting | Default | Description |
|---------|---------|-------------|
| `TARGET` | `engagement_count` | Column to predict |
| `EVAL_METRIC` | `mean_absolute_error` | Optimisation metric |
| `PRESETS` | `extreme` (full) / `medium_quality` (test) | AutoGluon preset, controlled by `TRAIN_MODE` env var |
| `TIME_LIMIT` | `25200` (7h) | Training budget in seconds |
| `SPLIT_BY_TIME` | `True` | Chronological split to avoid data leakage |

## Models Trained

AutoGluon fits and stacks the following models:

- **LightGBM** — fast gradient boosting, GPU-accelerated
- **CatBoost** — gradient boosting with native categorical support, GPU
- **XGBoost** — CUDA hist method
- **NeuralNetTorch** — tabular MLP, PyTorch
- **WeightedEnsemble** — stacked ensemble over L1 models (usually best)

With `extreme` preset, AutoGluon additionally uses tabular foundation models.

## Notes

- The workspace (`/pfs/work9/...`) has an **expiry date** — data and outputs there may be deleted after a period of inactivity. Keep a backup of `tweets_proactive_merged.parquet` elsewhere.
- Code lives in `$HOME` (permanent). Data/outputs live in the workspace (fast I/O).
- The virtual environment is created automatically on the first run (~10 min). Subsequent runs reuse it.
- Do not call `sbatch run_h100.sh` directly — always use `./submit.sh` so the logs directory is created first.
