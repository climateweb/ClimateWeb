#!/bin/bash
#SBATCH --job-name=postproc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --partition=cpu_il
#SBATCH --time=08:00:00
#SBATCH --output=/pfs/work9/workspace/scratch/%u-topic_modeling_data/engagement_prediction/logs/post_%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/%u-topic_modeling_data/engagement_prediction/logs/post_%j.err

set -e

echo "Postprocess — Phase ${AG_PHASE:-5a}"
echo "Job ID: $SLURM_JOB_ID | Node: $SLURMD_NODENAME | Start: $(date)"

module purge
module load compiler/gnu/14.2
module load devel/python/3.11.7-gnu-14.2
source ~/venv/autogluon_env/bin/activate

cd ~/ClimateWeb/Engagement_Prediction/engagement_prediction
python postprocess.py

echo "Done: $(date)"
