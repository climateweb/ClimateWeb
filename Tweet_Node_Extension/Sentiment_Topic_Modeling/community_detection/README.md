# Neo4j Community Detection

This workspace is set up for community detection using Neo4j Graph Data Science (GDS) with a Python pipeline and optional notebooks.

## Quick start
1. Copy `.env.example` to `.env` and fill in your Neo4j credentials.
2. Create a Python environment and install dependencies listed in `requirements.txt` (or `pyproject.toml` if you prefer).
3. Use scripts in `scripts/` for repeatable runs. Use notebooks in `notebooks/` for exploration.

## Suggested workflow
- `scripts/00_check_connection.py` validates connectivity and shows Neo4j + GDS versions.
- `scripts/10_project_graph.py` creates or refreshes a GDS in-memory graph.
- `scripts/20_run_louvain.py` or `scripts/20_run_leiden.py` runs community detection.
- `scripts/30_export_results.py` writes results to `outputs/`.
- `scripts/40_run_saved_queries.py` runs Cypher queries from `data/community_detection_cyphers.csv`.

The default GDS projection settings now match the example:
`user-mention-graph` over label `User` with relationship type `INTERACTS` (alias `MENTIONS_USER`) and weight property `weight`.
Community assignments are written to `communityId` by default.

## Folder layout
- `config/`: configuration files
- `data/`: raw/interim/processed data
- `notebooks/`: exploratory notebooks
- `outputs/`: results, metrics, figures
- `scripts/`: repeatable CLI scripts
- `src/`: reusable Python modules
- `tests/`: lightweight checks
- `logs/`: run logs
