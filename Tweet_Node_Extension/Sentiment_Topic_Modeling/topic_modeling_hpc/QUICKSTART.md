# Quick Start Guide - HPC Submission

## Prerequisites Checklist

- [ ] Access to BwUniCluster 3.0
- [ ] Data file uploaded to HPC
- [ ] Python environment set up (virtual env or conda)
- [ ] Dependencies installed (`pip install -r requirements.txt`)

## Step-by-Step Setup

### 1. Transfer Large Data File to HPC

**For large input files, use one of these methods:**

#### Option A: Transfer to Home Directory (for smaller files)
```bash
# From your local machine
scp tweet_attributes_final_by_Nash.csv username@uc3.scc.kit.edu:~/
```

#### Option B: Transfer to Workspace (Recommended for large files)

**Step 1: Allocate workspace on cluster**
```bash
# SSH to cluster first
ssh username@uc3.scc.kit.edu

# Allocate workspace (e.g., 50 GB for data)
ws_allocate topic_modeling_data 50

# Note the workspace path (will be shown after allocation)
# Example: /pfs/work9/workspace/scratch/username-topic_modeling_data/
```

**Step 2: Transfer data file to workspace**
```bash
# From your local machine
scp tweet_attributes_final_by_Nash.csv username@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/username-topic_modeling_data/
```

#### Option C: Using rsync (Best for large files - resumable)
```bash
# From your local machine
rsync -avz --progress tweet_attributes_final_by_Nash.csv username@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/username-topic_modeling_data/
```

### 2. Upload Scripts to HPC

Upload the entire `topic_modeling_hpc` folder:

```bash
# Option 1: To home directory
scp -r topic_modeling_hpc/ username@uc3.scc.kit.edu:~/

# Option 2: To workspace (if you want everything together)
scp -r topic_modeling_hpc/ username@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/username-topic_modeling_data/
```

### 3. Connect to HPC and Navigate to Folder

```bash
ssh username@uc3.scc.kit.edu

# If scripts are in home directory
cd ~/topic_modeling_hpc

# OR if scripts are in workspace
cd /pfs/work9/workspace/scratch/username-topic_modeling_data/topic_modeling_hpc
```

### 3. Set Up Environment

```bash
# Option A: Virtual Environment
python3 -m venv ~/venv/bertopic_env
source ~/venv/bertopic_env/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Option B: Conda
conda create -n bertopic_env python=3.11
conda activate bertopic_env
pip install -r requirements.txt
```

### 4. Edit Submission Script

Edit `submit_bertopic.sh`:

```bash
nano submit_bertopic.sh
```

**Required changes:**
- Line 62-66: Set `INPUT_FILE` to your data file path
  - If in home: `INPUT_FILE="$HOME/tweet_attributes_final_by_Nash.csv"`
  - If in workspace: `INPUT_FILE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data/tweet_attributes_final_by_Nash.csv"`
- Line 35 or 40: Uncomment and set your virtual environment path

**Optional adjustments:**
- Resource requirements (lines 5-8): Adjust based on dataset size
- Parameters (lines 67-69): Adjust `MIN_CLUSTER_SIZE`, `SAMPLE_SIZE`, etc.

### 5. Submit Job

```bash
sbatch submit_bertopic.sh
```

### 6. Monitor Job

```bash
# Check job status
squeue -u $USER

# View output (replace JOBID with your job ID)
tail -f logs/slurm_JOBID.out

# View errors
tail -f logs/slurm_JOBID.err
```

## Example Configuration

### Small Test Run (10K samples)
```bash
# In submit_bertopic.sh, set:
SAMPLE_SIZE=10000
MIN_CLUSTER_SIZE=50
#SBATCH --time=04:00:00
#SBATCH --mem=32gb
```

### Full Dataset Run
```bash
# In submit_bertopic.sh, set:
SAMPLE_SIZE=""  # Empty = full dataset
MIN_CLUSTER_SIZE=150
#SBATCH --time=24:00:00
#SBATCH --mem=64gb
```

## Output Location

After job completion, results will be in:
```
topic_modeling_hpc/
└── output_YYYYMMDD_HHMMSS/
    ├── logs/
    ├── model/
    └── results/
```

## Troubleshooting

**Job fails immediately?**
- Check that input file path is correct
- Verify Python environment is activated
- Check module loading commands

**Out of memory?**
- Reduce `SAMPLE_SIZE`
- Increase `--mem` in SLURM script
- Use smaller embedding model

**Job times out?**
- Increase `--time` limit
- Use `SAMPLE_SIZE` for testing first

For more details, see `README_HPC.md`

