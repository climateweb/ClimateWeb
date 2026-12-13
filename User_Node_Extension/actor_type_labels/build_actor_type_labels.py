"""Build the long-format actor-type label table for the dataset release.

One row per (user, label_source):
    gnn    every active user (212,697): GNN prediction + confidence (max softmax probability)
    llm    every seed user (20,998): LLM-ensemble consensus label (Mixtral tie-break)
    human  the 800 human-annotated users (all in the test split): adjudicated gold label

A human-annotated user therefore has three rows, a seed user two, every other user one.
`split` is the fixed GNN train/val/test split (empty for users outside the seed set).

NOTE: `user` is the lower-cased username. Replace it with the anonymized user ID of the
public release before uploading; raw handles must not be published.

Run from the repo root:
    python actor_type_labels/build_actor_type_labels.py
"""

from pathlib import Path

import pandas as pd

PREDICTIONS = Path("results/predictions_lr_0.005_seed42_best.csv")
CONSENSUS = Path("data/labeled_users_consensus.csv")
SPLIT = Path("data/labeled_users_split.csv")
HITL = Path("data/labeled_users_hitl.csv")
OUTPUT = Path("data/release/actor_type_labels.csv")


def main() -> None:
    pred = pd.read_csv(PREDICTIONS, dtype={"username": str})
    cons = pd.read_csv(CONSENSUS, dtype={"username": str})
    split = pd.read_csv(SPLIT, dtype={"username": str})
    hitl = pd.read_csv(HITL, dtype={"username": str})
    for df in (pred, cons, split, hitl):
        df["user"] = df["username"].str.lower()

    gnn = pred[["user", "actor_type", "confidence"]].assign(label_source="gnn")
    llm = cons[["user", "consensus_label"]].rename(columns={"consensus_label": "actor_type"}).assign(label_source="llm")
    human = hitl[["user", "human_label"]].rename(columns={"human_label": "actor_type"}).assign(label_source="human")

    out = pd.concat([gnn, llm, human], ignore_index=True)
    out = out.merge(split[["user", "label_type"]].rename(columns={"label_type": "split"}), on="user", how="left")
    out["label_source"] = pd.Categorical(out["label_source"], ["gnn", "llm", "human"], ordered=True)
    out = out.sort_values(["user", "label_source"])[["user", "label_source", "actor_type", "confidence", "split"]]

    assert out["user"].isin(set(gnn["user"])).all(), "label for a user without a GNN prediction"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(out):,} rows to {OUTPUT}")
    print(out["label_source"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
