# User Node Extension

A multi-stage ML pipeline for classifying Twitter/X users in climate discourse. Combines **zero-shot LLM ensemble labeling** with **Graph Neural Networks (GNNs)** for semi-supervised user classification.

## User Categories

Users are classified into 8 types: `journalist`, `politician`, `activist`, `ngo`, `scientist/academic`, `citizen`, `organization`, `other`.

## Pipeline Overview

```
Raw tweets/replies (CSV/Parquet)
  │
  ▼
1. User-Document Processing ──► user_document.parquet
  │                               (unified tweets + mentions + replies per user)
  ▼
2. Embedding Generation ──────► user_embedding.parquet
  │                               (sentence-transformers, 385-dim)
  ▼
3. LLM Zero-Shot Labeling ────► labeled_users_{qwen,llama,mixtral}.csv
  │                               (Qwen, Llama, Mixtral via local/Groq/OpenAI)
  ▼
4. Ensemble Voting ──────────► labeled_users_ensemble.csv
  │                               (majority vote + inter-rater agreement)
  ▼
5. Graph Export ──────────────► graph_data_with_masks.pt
  │                               (nodes, edges, features, train/val/test masks)
  ▼
6. GNN Training & Inference ──► predictions on all nodes
                                  (DeepGraphSAGE, semi-supervised)
```

## Project Structure

```
├── config.py                  # All configurations (Neo4j, LLM, GNN, prompts)
├── requirements.txt
├── src/
│   ├── labeling/              # LLM labeling & ensemble voting
│   │   ├── llm_labeler.py     # Zero-shot classification (multi-provider)
│   │   ├── ensemble.py       # Majority vote + agreement metrics
│   │   ├── analysis.py        # Label analysis utilities
│   │   └── utils.py
│   ├── gnn/                   # Graph neural network models
│   │   ├── models.py          # GraphSAGE & DeepGraphSAGE
│   │   ├── train.py           # Training loop with early stopping
│   │   └── utils.py
│   └── neo4j_utils.py         # Neo4j database interface
├── scripts/
│   ├── user_document_processing.py      # Build user-document table
│   ├── run_embedding.py                 # Generate text embeddings
│   ├── get_data_for_gnn.py              # Prepare graph data
│   ├── export_for_gnn.py                # Export graph to PyTorch format
│   ├── run_llm_labeling.py              # Run LLM labeling pipeline
│   ├── llm_labeling_helper.py           # Merge & analyze LLM results
│   ├── run_train_gnn.py                 # Train / evaluate GNN
│   └── get_hitl_sample.py               # Sample for human annotation
├── notebooks/                 # Analysis & visualization notebooks
├── slurm_scripts/             # SLURM job scripts for cluster execution
├── data/                      # Parquet files & model checkpoints
├── results/                   # Training logs & predictions
└── user_document.md           # Schema docs for user-document table
```

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file with the required API keys:

```
OPENAI_API_KEY=...
HF_TOKEN=...
GROQ_API_KEY=...
NEO4J_URI=...
NEO4J_USER=...
NEO4J_PASSWORD=...
```

## Usage

Run pipeline steps sequentially:

```bash
# 1. Build user-document table
python scripts/00_user_document_processing.py

# 2. Generate embeddings
python scripts/01_run_embedding.py

# 3. Run LLM labeling (supports chunking for parallel SLURM jobs)
python scripts/run_llm_labeling.py --model qwen --chunk_id 0 --total_chunks 4

# 4. Merge results & compute ensemble
python scripts/llm_labeling_helper.py

# 5. Export graph for GNN
python scripts/03_1_export_for_gnn.py

# 6. Train GNN
python scripts/run_train_gnn.py --mode train

# 7. Run inference on all nodes
python scripts/run_train_gnn.py --mode inference
```

## Key Dependencies

- **GNN**: `torch`, `torch-geometric`
- **NLP**: `transformers`, `sentence-transformers`
- **LLM APIs**: `openai`, `groq`
- **Data**: `pandas`, `pyarrow`, `pyspark`
- **Graph DB**: `neo4j`, `graphdatascience`
- **Metrics**: `scikit-learn`, `krippendorff`
