#!/bin/bash
#SBATCH --job-name=NER_Array_Short
#SBATCH --partition=gpu_a100_short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --array=0-113          # 114 chunks
#SBATCH --output=slurm-%A_%a.out
#SBATCH --error=slurm-%A_%a.err
cd "$SLURM_SUBMIT_DIR"

module purge
module load devel/python/3.11.7-gnu-14.2
module load devel/cuda/12.8

VENV_DIR="$HOME/venvs/ner_trf"
source $VENV_DIR/bin/activate

echo "Running chunk $SLURM_ARRAY_TASK_ID"
python run_ner_chunk_fast_short.py --chunk_id $SLURM_ARRAY_TASK_ID
