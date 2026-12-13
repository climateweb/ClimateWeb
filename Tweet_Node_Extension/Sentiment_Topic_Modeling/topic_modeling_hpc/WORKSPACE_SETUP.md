# Workspace Setup Guide for BwUniCluster 3.0

This guide explains how to set up and manage workspaces on BwUniCluster 3.0 for your topic modeling project.

## What is a Workspace?

Workspaces are dedicated storage areas on BwUniCluster 3.0 designed for:
- Large datasets that exceed home directory quotas
- Computational outputs and results
- Temporary data that doesn't need to be permanently stored
- Collaborative projects

**Workspace Path Format:**
```
/pfs/work9/workspace/scratch/<username>-<workspace_name>/
```

## Creating a Workspace

### Step 1: Connect to Cluster
```bash
ssh username@uc3.scc.kit.edu
```

### Step 2: Allocate Workspace
```bash
# Allocate workspace with desired size (in GB)
ws_allocate topic_modeling_data 50

# Output example:
# Workspace 'topic_modeling_data' allocated successfully
# Path: /pfs/work9/workspace/scratch/username-topic_modeling_data/
```

### Step 3: Verify Workspace
```bash
# List all your workspaces
ws_list

# Check workspace contents
ls -lh /pfs/work9/workspace/scratch/username-topic_modeling_data/
```

## Organizing Your Project in Workspace

### Recommended Directory Structure
```
/pfs/work9/workspace/scratch/username-topic_modeling_data/
├── data/
│   └── tweet_attributes_final_by_Nash.csv
├── scripts/
│   └── topic_modeling_hpc/
│       ├── topic_modeling_qwen.py
│       ├── submit_bertopic.sh
│       └── requirements.txt
└── outputs/
    └── (will be created by the script)
```

### Setup Commands
```bash
# Navigate to workspace
cd /pfs/work9/workspace/scratch/username-topic_modeling_data/

# Create directory structure
mkdir -p data scripts outputs

# Upload scripts (from local machine)
# scp -r topic_modeling_hpc/ username@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/username-topic_modeling_data/scripts/

# Upload data file (from local machine)
# scp tweet_attributes_final_by_Nash.csv username@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/username-topic_modeling_data/data/
```

## Transferring Large Files to Workspace

### Method 1: scp (Simple)
```bash
# From your local machine
scp largefile.csv username@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/username-topic_modeling_data/data/
```

### Method 2: rsync (Recommended - Resumable)
```bash
# From your local machine
rsync -avz --progress largefile.csv username@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/username-topic_modeling_data/data/
```

**Advantages of rsync:**
- Can resume interrupted transfers
- Shows progress
- More efficient for large files
- Verifies file integrity

### Method 3: Using MobaXterm (Windows)
1. Open MobaXterm
2. Create SSH session to `uc3.scc.kit.edu`
3. Navigate to workspace in file browser
4. Drag and drop files

## Updating Submission Script for Workspace

Edit `submit_bertopic.sh` and set the input file path:

```bash
# If data is in workspace
INPUT_FILE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data/data/tweet_attributes_final_by_Nash.csv"

# If scripts are also in workspace, change to script directory
cd /pfs/work9/workspace/scratch/$USER-topic_modeling_data/scripts/topic_modeling_hpc
```

## Checking Workspace Usage

```bash
# Check workspace size
du -sh /pfs/work9/workspace/scratch/username-topic_modeling_data/

# Check individual directory sizes
du -sh /pfs/work9/workspace/scratch/username-topic_modeling_data/*

# List all workspaces and their sizes
ws_list
```

## Quota Management

### Check Your Quota
```bash
# Home directory quota
lfs quota -uh $(whoami) /pfs/data6

# Workspace doesn't have strict quota but has limits
# Check with: ws_list
```

### Best Practices
1. **Clean up old outputs**: Remove unnecessary files regularly
2. **Use appropriate workspace size**: Don't overallocate
3. **Archive results**: Download important results before releasing workspace
4. **Monitor usage**: Check workspace size periodically

## Releasing a Workspace

**Important:** Releasing a workspace **permanently deletes all data** in it!

```bash
# First, download any important results
scp -r username@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/username-topic_modeling_data/outputs/ ./local_backup/

# Then release the workspace
ws_release topic_modeling_data
```

## Example: Complete Setup Workflow

```bash
# 1. Connect to cluster
ssh username@uc3.scc.kit.edu

# 2. Allocate workspace
ws_allocate topic_modeling_data 50

# 3. Create directory structure
cd /pfs/work9/workspace/scratch/username-topic_modeling_data/
mkdir -p data scripts outputs

# 4. From local machine: Upload scripts
scp -r topic_modeling_hpc/ username@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/username-topic_modeling_data/scripts/

# 5. From local machine: Upload data (using rsync for large file)
rsync -avz --progress tweet_attributes_final_by_Nash.csv \
    username@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/username-topic_modeling_data/data/

# 6. On cluster: Navigate to scripts and edit submission script
cd /pfs/work9/workspace/scratch/username-topic_modeling_data/scripts/topic_modeling_hpc
nano submit_bertopic.sh
# Set INPUT_FILE="/pfs/work9/workspace/scratch/$USER-topic_modeling_data/data/tweet_attributes_final_by_Nash.csv"

# 7. Submit job
sbatch submit_bertopic.sh
```

## Troubleshooting

### Issue: "No space left on device"
**Solution**: 
- Check workspace usage: `du -sh /pfs/work9/workspace/scratch/username-topic_modeling_data/`
- Clean up unnecessary files
- Consider allocating larger workspace: `ws_release` old one, `ws_allocate` new larger one

### Issue: "Permission denied" when accessing workspace
**Solution**: 
- Verify workspace path is correct
- Check that workspace was allocated: `ws_list`
- Ensure you're using your username in the path

### Issue: File transfer interrupted
**Solution**: 
- Use `rsync` instead of `scp` (can resume)
- Use `rsync -avz --progress` to see progress and resume

## Additional Resources

- [BwUniCluster 3.0 File Systems Documentation](https://wiki.bwhpc.de/e/BwUniCluster3.0/Hardware_and_Architecture#File_Systems)
- [Data Transfer Guide](https://wiki.bwhpc.de/e/BwUniCluster3.0/Login/Data_Transfer)
- [Workspace Commands Reference](https://wiki.bwhpc.de/e/BwUniCluster3.0/Hardware_and_Architecture#Workspaces)

