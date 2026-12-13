# LLM-Assisted Topic Reduction for BERTopic

Implementation of the methodology from "LLM-Assisted Topic Reduction for BERTopic on Social Media Data" (arXiv:2509.19365).

## Overview

This system reduces BERTopic topics from 2,255 to 50 using Qwen3-30B-A3B LLM with semantic similarity assessment. **Important: This uses existing embeddings from your BERTopic model - no re-embedding is performed.**

### Embeddings Workflow
```
Existing BERTopic Model
├── Document Embeddings (2.2M tweets) ← REUSED, not recalculated
├── Topic Embeddings (2,255 topics) ← REUSED, not recalculated
├── c-TF-IDF Matrices ← Updated during merging
└── Topic Info ← Updated during merging

LLM Reduction Process:
1. Load existing embeddings from model
2. Extract top-10 keywords per topic
3. LLM identifies similar topics
4. Merge topics using BERTopic.merge_topics()
   - Updates c-TF-IDF matrices
   - Reassigns documents
   - NO re-embedding performed
5. Repeat until 50 topics reached
```

## Files

- `topic_reduction_qwen.py` - Main reduction script with multi-GPU support
- `topic_reduction_eval.py` - Evaluation metrics (NPMI coherence, diversity)
- `submit_topic_reduction_qwen.sh` - SLURM job script (28 min sessions)
- `README.md` - This file

## Quick Start

### 1. Sync to HPC

From your local machine:
```bash
cd /path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc

rsync -avzP llm_topic_reduction/ <your_username>@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/${USER}-topic_modeling_data/topic_modeling_hpc/llm_topic_reduction/
```

### 2. Run on HPC

```bash
ssh <your_username>@uc3.scc.kit.edu
cd /pfs/work9/workspace/scratch/${USER}-topic_modeling_data/topic_modeling_hpc/llm_topic_reduction
chmod +x submit_topic_reduction_qwen.sh
sbatch submit_topic_reduction_qwen.sh
```

### 3. Handle 30-Minute Session Limit

The job runs for 28 minutes then times out. After each timeout:
```bash
# Check progress in logs
tail -n 50 logs/topic_reduction_JOBID.out

# Re-submit (automatically resumes from checkpoint)
sbatch submit_topic_reduction_qwen.sh
```

Expected: ~8-10 sessions (28 min each) to complete 2,205 merges.

## Checkpoint System

Three-level checkpointing ensures no progress is lost:

### Level 1: Micro Checkpoints (Every 10 Merges)
- File: `llm_merging/qwen_30b_top10keywords/checkpoints/checkpoint_micro_XXXX.json`
- Size: ~1KB
- Contents: Current iteration, remaining topics, last merge details
- Purpose: Quick resume within seconds

### Level 2: Model Checkpoints (Every 50 Merges)
- File: `llm_merging/qwen_30b_top10keywords/checkpoints/checkpoint_model_XXXX/`
- Size: ~2GB (full BERTopic model)
- Contents: Complete model state with updated embeddings and matrices
- Purpose: Full model recovery

### Level 3: Evaluation Checkpoints (Every 100 Merges)
- File: `llm_merging/qwen_30b_top10keywords/checkpoints/checkpoint_eval_XXXX.json`
- Size: ~10KB
- Contents: NPMI coherence, diversity metrics
- Purpose: Track quality over iterations

## Configuration

Default settings in `submit_topic_reduction_qwen.sh`:
```bash
INPUT_MODEL=../output_with_outlier_reduction/results/exp15_best_overall/model/bertopic_model
OUTPUT_DIR=output/qwen_30b_top10keywords
TARGET_TOPICS=50
NUM_GPUS=4
MODEL=Qwen/Qwen3-30B-A3B
```

## Output Structure

```
llm_merging/qwen_30b_top10keywords/
├── model/
│   └── bertopic_model/        # Final reduced model (50 topics)
├── checkpoints/
│   ├── checkpoint_micro_*.json
│   ├── checkpoint_model_*/
│   └── checkpoint_eval_*.json
├── logs/
│   └── reduction_log.txt
└── results/
    ├── evaluation_results.json
    ├── topic_info.csv
    └── document_topics.csv
```

## Multi-Session Workflow

```
Session 1: [=====>           ] Topics: 2,255 → 1,975 (280 merges)
   ↓ sbatch submit...
Session 2: [========>        ] Topics: 1,975 → 1,695 (280 merges)
   ↓ sbatch submit...
Session 3: [===========>     ] Topics: 1,695 → 1,415 (280 merges)
   ↓ ... repeat ...
Session 8-10: [================] Topics: ~330 → 50 (DONE!)
```

## Troubleshooting

### "No checkpoint found, starting from scratch"
- Normal on first run
- Creates new checkpoint after 10 merges

### "Checkpoint found at iteration X"
- Auto-resume working correctly
- Check logs for progress: `tail logs/topic_reduction_*.out`

### "CUDA out of memory"
- Reduce batch size in code (currently optimized for 4x A100)
- Check GPU availability: `squeue -u $USER`

### "Session timed out after 28 minutes"
- Expected behavior
- Simply re-submit: `sbatch submit_topic_reduction_qwen.sh`
- Progress automatically resumes from last checkpoint

## Performance

- **Single GPU**: 10-15 seconds per merge
- **4x A100 (tensor parallel)**: 3-5 seconds per merge
- **Total runtime**: ~4-5 hours across 8-10 sessions
- **Speedup**: 3-4x with multi-GPU

## Evaluation Metrics

Computed every 100 merges:
- **NPMI Coherence**: Word co-occurrence in sliding windows
- **Topic Diversity**: Unique words / total words ratio
- **Pairwise Diversity**: Avg Jaccard distance between topics

## References

- Paper: arXiv:2509.19365
- Model: Qwen/Qwen3-30B-A3B
- Framework: BERTopic with existing embeddings
