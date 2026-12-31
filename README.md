<p align="center">
  <a href="https://climateweb.github.io/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/logo-lockup-dark.svg">
      <img src="assets/logo-lockup.svg" alt="ClimateWeb" width="360">
    </picture>
  </a>
</p>

<h3 align="center">A Multimodal Graph Dataset of Authored and Received Climate Discourse on X</h3>

<p align="center">
  <b>AAAI 2027</b> · Special Track on AI for Social Impact
</p>

<p align="center">
  <a href="https://climateweb.github.io/"><img alt="Project page" src="https://img.shields.io/badge/Project-climateweb.github.io-111111?style=flat-square"></a>
  <a href="https://arxiv.org/abs/2612.23115"><img alt="Paper: arXiv 2612.23115" src="https://img.shields.io/badge/arXiv-2612.23115-b31b1b?style=flat-square"></a>
  <img alt="Dataset: Hugging Face, coming" src="https://img.shields.io/badge/Dataset-Hugging%20Face%2C%20coming-lightgrey?style=flat-square">
  <a href="LICENSE"><img alt="Code license: MIT" src="https://img.shields.io/badge/Code-MIT-66c1a5?style=flat-square"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-89d4fd?style=flat-square">
</p>

<p align="center">
  Ching-Yun Cheng<sup>1*</sup> · Chien-Yun Lin<sup>1*</sup> · Anh-Nhat Nguyen<sup>1*</sup> · Kexin Zhang<sup>1*</sup> · Isaac Bravo<sup>2</sup> · Margret Keuper<sup>1,3</sup> · Katharina Prasse<sup>1†</sup><br>
  <sup>1</sup>Data and Web Science Group, University of Mannheim ·
  <sup>2</sup>Technical University of Munich ·
  <sup>3</sup>Max Planck Institute for Informatics, Saarland Informatics Campus<br>
  <sub><b><sup>*</sup>Equal contribution, listed alphabetically</b> · <sup>†</sup>Corresponding author: katharina.prasse@uni-mannheim.de</sub>
</p>

<p align="center">
  <a href="https://www.uni-mannheim.de/dws/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/affiliations/logo-uni-mannheim-dark.svg"><img src="assets/affiliations/logo-uni-mannheim.svg" alt="University of Mannheim" height="46" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.tum.de/en/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/affiliations/logo-tum-dark.svg"><img src="assets/affiliations/logo-tum.svg" alt="Technical University of Munich" height="30" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.mpi-inf.mpg.de/home"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/affiliations/logo-mpi-inf-dark.svg"><img src="assets/affiliations/logo-mpi-inf.svg" alt="Max Planck Institute for Informatics" height="42" align="middle"></picture></a>
</p>

---

This repository holds the code behind **ClimateWeb**, a multimodal knowledge graph of image-bearing climate discourse on X from 2019 to 2022. It covers the enrichment pipeline that builds the graph and the two example analyses reported in the paper.

<p align="center">
  <img src="assets/fig1-climateweb-overview.jpg" alt="ClimateWeb overview: tweets, replies and users linked by authored and received interactions" width="100%">
</p>

| Tweets | Replies | Users | Interactions |
|---:|---:|---:|---:|
| **2,272,218** | **2,784,446** | **910,592** | **12,333,396** |

ClimateWeb separates the content each user **authored** from the content **directed at them**, which echo-chamber analysis needs. Posts carry sentiment, emotion, rhetorical style, named entities, topics and image-derived visual labels. Users carry actor types, communities and brokerage roles.

## Contents

- [Repository map](#repository-map)
- [Getting started](#getting-started)
- [Reproducing the paper](#reproducing-the-paper)
- [Data access](#data-access)
- [Privacy and responsible use](#privacy-and-responsible-use)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## Repository map

Each top-level directory corresponds to a part of the paper.

| Paper | Directory | What it does |
|---|---|---|
| Dataset · *Tweet Node Extension* | [`Tweet_Node_Extension/`](Tweet_Node_Extension) | Sentiment, emotion, rhetorical style and NER ([`Rhetorical_NER/`](Tweet_Node_Extension/Rhetorical_NER)). BERTopic topic modelling with LLM-assisted topic reduction ([`Sentiment_Topic_Modeling/topic_modeling_hpc/`](Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc)). Evaluation against human-annotated references. |
| Dataset · *User Node Extension* | [`User_Node_Extension/`](User_Node_Extension) | Actor-type labels: an LLM ensemble labels seed users, then DeepGraphSAGE propagates the labels to all active users. Includes human-in-the-loop evaluation. |
| Dataset · *Community Detection & Information Brokers* | [`Tweet_Node_Extension/Sentiment_Topic_Modeling/community_detection/`](Tweet_Node_Extension/Sentiment_Topic_Modeling/community_detection), [`Community_Detection/`](Community_Detection) | Leiden on the weighted `interacts` graph (Neo4j GDS), authored/received user profiles, E–I index, and broker identification and typology. |
| Dataset · graph ingestion | [`Write_Neo4j/`](Write_Neo4j) | Writes the enriched tweet and user attributes back into the Neo4j knowledge graph. |
| Example analysis · *Network Isolation & Polarization* | [`Community_Detection/Polarization_Analysis/`](Community_Detection/Polarization_Analysis), [`Community_Detection/community_analysis/`](Community_Detection/community_analysis) | Relates authored–received content gaps to community-level network isolation. |
| Example analysis · *Tweet Engagement Prediction* | [`Engagement_Prediction/`](Engagement_Prediction) | AutoGluon pipeline on a fixed chronological split, community-type models, and the tabular foundation model benchmark (TabPFN v3, TabFM vs. CatBoost and LightGBM) in [`tfm_benchmark/`](Engagement_Prediction/engagement_prediction/tfm_benchmark). |
| Additional, not in the paper | [`Link_Prediction/`](Link_Prediction) | Mention link prediction with RelBench and a heterogeneous GNN, with popularity and past-visit baselines. |

<details>
<summary><b>Graph schema</b></summary>
<p align="center"><img src="assets/fig2-climateweb-schema.png" alt="ClimateWeb graph schema" width="70%"></p>
</details>

## Getting started

Each module is self-contained and has its own `requirements.txt` and README. Use **Python 3.10 or later**: some modules use `match` statements.

```bash
git clone https://github.com/climateweb/ClimateWeb.git
cd ClimateWeb

# one environment per module keeps dependency pins apart, e.g.:
python -m venv .venv && source .venv/bin/activate
pip install -r User_Node_Extension/requirements.txt

# credentials for Neo4j and the LLM providers
cp .env.example .env   # then fill in your values
```

**Placeholders to set.** The scripts started on two HPC systems, BWUniCluster 3.0 and HoreKa. They keep their SLURM headers, but nothing in them is tied to a personal account:

| Placeholder | Meaning |
|---|---|
| `/path/to/climateweb/…` | Your local copy of the data or outputs. Edit the path before running that script. |
| `<your_username>` | Your cluster login. |
| `$USER`, `%u` in `#SBATCH` | Filled in by the shell or SLURM at run time. |
| `$WS` | The HoreKa workspace for the TFM benchmark. The default is `/hkfs/work/workspace/scratch/$USER-climateweb`. |

Raw data, model weights, embeddings and outputs are not tracked; see [`.gitignore`](.gitignore).

## Reproducing the paper

The enrichment runs in stages, and each stage reads from and writes back to the Neo4j graph:

```text
Tweet_Node_Extension ─┐
                      ├─► Write_Neo4j ─► community_detection (Leiden) ─► Community_Detection ─► Polarization_Analysis
User_Node_Extension ──┘                                                        │
                                                                               └─► Engagement_Prediction
```

**Engagement prediction** (the *Tweet Engagement Prediction* example analysis), inside [`Engagement_Prediction/engagement_prediction/`](Engagement_Prediction/engagement_prediction):

```bash
python preprocess.py     # features + fixed chronological 70/15/15 split
python improve.py        # AutoGluon training (see run_improve.sh / submit.sh for SLURM)
python postprocess.py    # metrics on the original scale
python analyze.py        # feature importance and SHAP
```

The fixed split has 1,474,989 train, 316,069 validation and 316,070 test tweets. The full-data AutoGluon ensemble reaches **RMSLE 1.274**. In [`tfm_benchmark/`](Engagement_Prediction/engagement_prediction/tfm_benchmark), **TabFM** matches it with **0.34 % of the training labels**. Machine-readable results are in [`tfm_benchmark/consolidated/`](Engagement_Prediction/engagement_prediction/tfm_benchmark/consolidated). Step-by-step SLURM instructions are in the [module README](Engagement_Prediction/engagement_prediction/README.md).

**Actor types** (*User Node Extension*): see the pipeline diagram and commands in [`User_Node_Extension/README.md`](User_Node_Extension/README.md). It runs LLM labelling, ensemble voting, graph export and DeepGraphSAGE training.

**Topics** (*Tweet Node Extension*): see [`topic_modeling_hpc/QUICKSTART.md`](Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/QUICKSTART.md) and [`llm_topic_reduction/README.md`](Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/README.md).

> [!NOTE]
> The notebooks ship **without outputs**, so the repository contains no tweet text, handles or other user-level content. Run them against the released dataset to regenerate the figures.

## Data access

ClimateWeb will be released as a **gated dataset on Hugging Face**, for research use only. Generated features are licensed **CC BY**. The release will contain:

- **the ClimateWeb graph**: tweets, replies and users, with all enrichments
- **ClimateWeb_User**: the active-user subgraph, with 131,205 users, 3,095,903 weighted `interacts` edges, and community, E–I index and broker attributes
- **the label table** for actor types, with confidence and label source (GNN, LLM, human)
- **the fixed chronological split and baseline results** for engagement prediction

Original tweets and images are **not** redistributed: they remain the property of their authors and X. This README and the [project page](https://climateweb.github.io/) will link the dataset once it is live.

## Privacy and responsible use

The dataset is privacy-preserving by construction:

- User, tweet and reply IDs are replaced by random IDs.
- Text is de-identified with spaCy, Presidio and regex rules, then paraphrased.
- Images are represented only by derived labels.
- Timestamps are coarsened.
- Anonymization runs locally, so no data reaches third parties.

See the [project page](https://climateweb.github.io/#release) and the paper's supplement for details.

**Please do not** use ClimateWeb or this code to re-identify, profile, surveil or target individuals or accounts. Do not use it to make decisions about individuals or to infer their sensitive characteristics, or to build systems that manipulate rather than understand discourse.

## Citation

If you use ClimateWeb or this code, please cite:

```bibtex
@inproceedings{cheng2027climateweb,
  title     = {{ClimateWeb}: A Multimodal Graph Dataset of Authored
               and Received Climate Discourse on {X}},
  author    = {Cheng, Ching-Yun and Lin, Chien-Yun and Nguyen, Anh-Nhat
               and Zhang, Kexin and Bravo, Isaac and Keuper, Margret
               and Prasse, Katharina},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

This entry is provisional: volume, number and pages will be added once the AAAI 2027 proceedings are published. GitHub's **"Cite this repository"** button reads [`CITATION.cff`](CITATION.cff).

## License

The code in this repository is released under the [MIT License](LICENSE). The dataset is released separately on Hugging Face under its own terms (CC BY for generated features, gated research access).

## Acknowledgements

The authors acknowledge support by the state of Baden-Württemberg through bwHPC. We ran a subset of experiments on the University of Mannheim's server. The authors gratefully acknowledge the computing time made available to them on the high-performance computer HoreKa 2 at the National High-Performance Computing Center NHR@KIT. This center is jointly supported by the Federal Ministry of Research, Technology and Space and the state governments participating in the National High-Performance Computing (NHR) joint funding program (https://go-nhr.de/ourpartners). We thank Vasilka Paunova for legal advice, and Tejaswini Medi, Jiawen Xu, and Max Kahl for comments.
