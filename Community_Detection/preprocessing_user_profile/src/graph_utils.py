"""
graph_utils.py  —  shared helpers for climate-discourse network analysis
All chain analysis uses UNWEIGHTED edges (binary: edge exists or not).
"""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Sequence

import networkx as nx
import numpy as np
import pandas as pd

# ── Constants ─────────────────────────────────────────────────────────────────
ACTOR_TYPES = [
    "activist", "citizen", "journalist", "ngo",
    "organization", "politician", "scientist/academic",
]

ACTOR_COLORS = {
    "activist":          "#e63946",
    "citizen":           "#457b9d",
    "journalist":        "#2a9d8f",
    "ngo":               "#e9c46a",
    "organization":      "#f4a261",
    "politician":        "#6a0572",
    "scientist/academic":"#264653",
}

AUTHORED_EMOTION_COLS = [
    "authored_emotion_anger_prob",
    "authored_emotion_anticipation_prob",
    "authored_emotion_disgust_prob",
    "authored_emotion_fear_prob",
    "authored_emotion_joy_prob",
    "authored_emotion_love_prob",
    "authored_emotion_optimism_prob",
    "authored_emotion_pessimism_prob",
    "authored_emotion_sadness_prob",
    "authored_emotion_surprise_prob",
    "authored_emotion_trust_prob",
]

EMOTION_LABELS = [c.replace("authored_emotion_", "").replace("_prob", "")
                  for c in AUTHORED_EMOTION_COLS]

AUTHORED_VT_COLS = [
    "authored_vt_poster_or_event_prob",
    "authored_vt_photo_prob",
    "authored_vt_text_prob",
    "authored_vt_illustration_prob",
    "authored_vt_data_visualization_prob",
    "authored_vt_meme_prob",
    "authored_vt_collage_prob",
    "authored_vt_other_prob",
]
VT_LABELS = [c.replace("authored_vt_", "").replace("_prob", "") for c in AUTHORED_VT_COLS]

AUTHORED_VC_COLS = [
    "authored_vc_covid_and_general_health_prob",
    "authored_vc_other_extreme_prob",
    "authored_vc_wildfires_prob",
    "authored_vc_melting_ice_prob",
    "authored_vc_econ_consq_prob",
    "authored_vc_biod_loss_prob",
    "authored_vc_rising_temp_prob",
    "authored_vc_drought_prob",
    "authored_vc_others_prob",
    "authored_vc_sea_level_rise_prob",
    "authored_vc_floods_prob",
    "authored_vc_human_rights_prob",
]
VC_LABELS = [c.replace("authored_vc_", "").replace("_prob", "") for c in AUTHORED_VC_COLS]

# ── Topic category (authored_topic_* — 10 categories, exact names from BERTopic) ─
# Column names follow the pattern  authored_topic_<topic_slug>_prob
# The exact slugs depend on your BERTopic run; use discover_feature_cols() at
# runtime to retrieve them from the actual DataFrame.
# Placeholder list covers the most common climate-discourse topics —
# add or remove entries to match your model output.
AUTHORED_TOPIC_COLS = [
    "authored_topic_climate_science_prob",
    "authored_topic_climate_policy_prob",
    "authored_topic_energy_transition_prob",
    "authored_topic_fossil_fuels_prob",
    "authored_topic_extreme_weather_prob",
    "authored_topic_climate_activism_prob",
    "authored_topic_international_agreements_prob",
    "authored_topic_biodiversity_prob",
    "authored_topic_public_health_prob",
    "authored_topic_other_prob",
]
TOPIC_LABELS = [c.replace("authored_topic_", "").replace("_prob", "") for c in AUTHORED_TOPIC_COLS]

# ── Rhetorical style (authored_rs_* — 4 styles) ───────────────────────────────
# Classified by LLM; styles: informational, directive, questioning/skeptical,
# narrative/emotional.  Exact column slugs may differ — use discover_feature_cols().
AUTHORED_RS_COLS = [
    "authored_rs_informational_prob",
    "authored_rs_directive_prob",
    "authored_rs_questioning_skeptical_prob",
    "authored_rs_narrative_emotional_prob",
]
RS_LABELS = [c.replace("authored_rs_", "").replace("_prob", "") for c in AUTHORED_RS_COLS]

# ── Received-side mirrors ──────────────────────────────────────────────────────
# Same feature families but aggregated over tweets the user *received*
# (mentions_tweet + mentions_replied).
RECEIVED_EMOTION_COLS = [c.replace("authored_", "received_") for c in AUTHORED_EMOTION_COLS]
RECEIVED_TOPIC_COLS      = [c.replace("authored_", "received_") for c in AUTHORED_TOPIC_COLS]
RECEIVED_RS_COLS      = [c.replace("authored_", "received_") for c in AUTHORED_RS_COLS]
RECEIVED_VT_COLS      = [c.replace("authored_", "received_") for c in AUTHORED_VT_COLS]
RECEIVED_VC_COLS      = [c.replace("authored_", "received_") for c in AUTHORED_VC_COLS]


# ── Runtime column discovery ──────────────────────────────────────────────────
def discover_feature_cols(
    df: pd.DataFrame,
    prefix: str,
    suffix: str = "_prob",
) -> tuple[list[str], list[str]]:
    """
    Discover actual column names for a feature family at runtime.

    Use this when your BERTopic/LLM run produced different slugs than the
    placeholder constants above, or to validate that the constants match
    the real DataFrame.

    Parameters
    ----------
    df     : the user_comm DataFrame (or any DataFrame with the target columns)
    prefix : e.g. "authored_topic_", "authored_rs_", "authored_emotion_"
    suffix : typically "_prob" (default)

    Returns
    -------
    cols   : list of matching column names
    labels : human-readable labels (prefix and suffix stripped)

    Example
    -------
    >>> tc_cols, tc_labels = discover_feature_cols(user_comm, "authored_topic_")
    >>> rs_cols, rs_labels = discover_feature_cols(user_comm, "authored_rs_")
    """
    cols   = [c for c in df.columns if c.startswith(prefix) and c.endswith(suffix)]
    labels = [c[len(prefix):-len(suffix)] for c in cols]
    return cols, labels


def validate_constants(df: pd.DataFrame) -> dict[str, list[str]]:
    """
    Check which declared constant columns are missing from df.
    Returns a dict mapping constant-list name → list of missing columns.
    Useful to run once after loading user_comm to catch mismatches early.

    Example
    -------
    >>> missing = validate_constants(user_comm)
    >>> for name, cols in missing.items():
    ...     if cols: print(f"{name}: {cols}")
    """
    declared = {
        "AUTHORED_EMOTION_COLS": AUTHORED_EMOTION_COLS,
        "AUTHORED_TOPIC_COLS":      AUTHORED_TOPIC_COLS,
        "AUTHORED_RS_COLS":      AUTHORED_RS_COLS,
        "AUTHORED_VT_COLS":      AUTHORED_VT_COLS,
        "AUTHORED_VC_COLS":      AUTHORED_VC_COLS,
        "RECEIVED_EMOTION_COLS": RECEIVED_EMOTION_COLS,
        "RECEIVED_TOPIC_COLS":      RECEIVED_TOPIC_COLS,
        "RECEIVED_RS_COLS":      RECEIVED_RS_COLS,
        "RECEIVED_VT_COLS":      RECEIVED_VT_COLS,
        "RECEIVED_VC_COLS":      RECEIVED_VC_COLS,
    }
    return {name: [c for c in cols if c not in df.columns]
            for name, cols in declared.items()}


# ── I/O ───────────────────────────────────────────────────────────────────────
def load_all(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load edges, user_communities, community_statistics from data_dir."""
    d = Path(data_dir)
    edges      = pd.read_parquet(d / "edges.parquet")
    user_comm  = pd.read_csv(d / "user_communities_leiden.csv")
    comm_stats = pd.read_csv(d / "community_statistics_leiden.csv")
    user_comm["cross_edges"] = user_comm["cross_edges"].fillna(0)
    return edges, user_comm, comm_stats


def build_enriched_edges(
    edges: pd.DataFrame,
    user_comm: pd.DataFrame,
) -> pd.DataFrame:
    """
    Left-join actor/community/centrality info onto both sides of the edge list.
    Keeps ALL edges; unlabeled sides remain NaN.
    """
    meta = user_comm[[
        "username", "actor_type", "community_id",
        "pagerank_score", "betweenness_score", "is_broker",
    ]].copy()

    enriched = (
        edges
        .merge(meta.rename(columns={c: f"src_{c}" for c in meta.columns if c != "username"})
                   .rename(columns={"username": "src"}),
               on="src", how="left")
        .merge(meta.rename(columns={c: f"dst_{c}" for c in meta.columns if c != "username"})
                   .rename(columns={"username": "dst"}),
               on="dst", how="left")
    )
    return enriched


# ── Transition matrix (always unweighted) ─────────────────────────────────────
def actor_transition_matrix(
    enriched: pd.DataFrame,
    normalize: bool = True,
) -> pd.DataFrame:
    """
    Build 7×7 actor-type transition matrix from enriched edge list.
    Uses UNWEIGHTED (binary) counts — each unique directed pair counts once.
    normalize=True → rows sum to 1 (outflow probabilities).
    """
    df = enriched.dropna(subset=["src_actor_type", "dst_actor_type"]).copy()
    # Binary: collapse repeated interactions between same user pair
    df = df.drop_duplicates(subset=["src", "dst"])

    mat = (
        df.groupby(["src_actor_type", "dst_actor_type"])
          .size()
          .unstack(fill_value=0)
          .reindex(index=ACTOR_TYPES, columns=ACTOR_TYPES, fill_value=0)
    )
    if normalize:
        row_sums = mat.sum(axis=1).replace(0, 1)
        mat = mat.div(row_sums, axis=0)
    return mat


# ── Chain enumeration (1-hop through 4-hop) ───────────────────────────────────
def enumerate_chains(
    mat_norm: pd.DataFrame,
    length: int,
    top_n: int = 20,
    min_prob: float = 0.005,
) -> pd.DataFrame:
    """
    Enumerate all actor-type chains of a given hop length using the
    normalised transition matrix.

    length=1 → direct (1-hop) transitions: A→B  (2 actors)
    length=2 → 2-hop chains: A→B→C            (3 actors)
    length=3 → 3-hop chains: A→B→C→D          (4 actors)
    length=4 → 4-hop chains: A→B→C→D→E        (5 actors)

    Joint probability = product of transition probabilities along the chain.
    """
    if length < 1:
        raise ValueError("length must be >= 1")

    rows = []
    for combo in itertools.product(ACTOR_TYPES, repeat=length + 1):
        prob = 1.0
        for i in range(length):
            prob *= mat_norm.loc[combo[i], combo[i + 1]]
            if prob < min_prob:
                break
        if prob >= min_prob:
            chain_str = " → ".join(combo)
            rows.append({"chain": chain_str, "chain_tuple": combo, "joint_prob": prob})

    df = (pd.DataFrame(rows)
            .sort_values("joint_prob", ascending=False)
            .head(top_n)
            .reset_index(drop=True))
    return df


# ── Community helpers ──────────────────────────────────────────────────────────
def community_actor_composition(user_comm_sub: pd.DataFrame) -> pd.DataFrame:
    """
    For each community_id in user_comm_sub, compute share of each actor type
    and the dominant actor type.
    """
    counts = (
        user_comm_sub
        .groupby(["community_id", "actor_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=ACTOR_TYPES, fill_value=0)
    )
    totals = counts.sum(axis=1).replace(0, 1)
    shares = counts.div(totals, axis=0)
    shares["dominant_actor"] = shares[ACTOR_TYPES].idxmax(axis=1)
    return shares


def community_full_profile(
    user_comm_sub: pd.DataFrame,
    comm_stats: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge community structural stats with actor composition shares
    and mean content features per community.
    """
    actor_shares = community_actor_composition(user_comm_sub).drop(columns=["dominant_actor"])

    # Mean content features per community
    content_cols = [c for c in user_comm_sub.columns
                    if c.startswith(("authored_", "received_", "visibility_ratio",
                                     "n_authored", "n_mentioned"))]
    content_mean = user_comm_sub.groupby("community_id")[content_cols].mean()

    profile = (
        comm_stats
        .merge(actor_shares.reset_index(), on="community_id", how="left")
        .merge(content_mean.reset_index(),  on="community_id", how="left")
    )
    return profile


def community_cohesion(meta_graph: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cohesion_ratio (internal / total weight) and
    out_diversity (entropy of outgoing community links).
    meta_graph columns: src_community, dst_community, weight.
    """
    rows = []
    for cid, grp in meta_graph.groupby("src_community_id"):
        total    = grp["weight"].sum()
        internal = grp.loc[grp["dst_community_id"] == cid, "weight"].sum()
        cohesion = internal / total if total > 0 else 0.0

        # Shannon entropy of outgoing link distribution
        out = grp.groupby("dst_community_id")["weight"].sum()
        p   = out / out.sum()
        entropy = float(-(p * np.log(p + 1e-12)).sum())

        rows.append({
            "community_id":  cid,
            "cohesion_ratio": cohesion,
            "out_diversity":  entropy,
        })
    return pd.DataFrame(rows)


def build_community_metagraph(enriched: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate edge weights between community pairs.
    Returns DataFrame with src_community, dst_community, weight.
    """
    df = enriched.dropna(subset=["src_community_id", "dst_community_id"]).copy()
    meta = (
        df.groupby(["src_community_id", "dst_community_id"])["weight"]
          .sum()
          .reset_index()
    )
    return meta


def get_top_brokers(
    user_comm: pd.DataFrame,
    community_id: int | None = None,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return top_n users by betweenness_score, optionally filtered by community."""
    df = user_comm[user_comm["is_broker"] == True].copy()
    if community_id is not None:
        df = df[df["community_id"] == community_id]
    return df.nlargest(top_n, "betweenness_score")


# ── Chain content profiling ────────────────────────────────────────────────────
def chain_hop_profiles(
    chain_tuple: tuple[str, ...],
    user_comm: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    """
    For each actor type in chain_tuple, compute the mean of feature_cols
    across all users of that actor type.
    Returns a DataFrame indexed by hop position label (e.g. 'hop0_ngo').
    """
    rows = []
    for pos, actor in enumerate(chain_tuple):
        mask = user_comm["actor_type"] == actor
        vals = user_comm.loc[mask, [c for c in feature_cols if c in user_comm.columns]].mean()
        vals.name = actor
        rows.append(vals)
    df = pd.DataFrame(rows)
    df.index = pd.Index(list(chain_tuple), name="hop_actor")
    return df


# ── Ego-network extraction ─────────────────────────────────────────────────────
def build_actor_graph(enriched: pd.DataFrame, edge_thresh: float = 0.0) -> nx.DiGraph:
    """
    Build a NetworkX DiGraph from enriched edges.
    Nodes carry actor_type attribute; edges carry weight.
    Only labeled edges (both sides) are included.
    edge_thresh: minimum edge weight to include (0 = all edges).
    """
    df = enriched.dropna(subset=["src_actor_type", "dst_actor_type"])
    if edge_thresh > 0:
        df = df[df["weight"] >= edge_thresh]

    G = nx.DiGraph()
    for _, row in df.iterrows():
        G.add_node(row["src"], actor_type=row["src_actor_type"],
                   community=row.get("src_community_id"),
                   pagerank=row.get("src_pagerank_score", 0.0))
        G.add_node(row["dst"], actor_type=row["dst_actor_type"],
                   community=row.get("dst_community_id"),
                   pagerank=row.get("dst_pagerank_score", 0.0))
        G.add_edge(row["src"], row["dst"], weight=int(row["weight"]))
    return G


def ego_network(
    G: nx.DiGraph,
    center_node: str,
    radius: int = 2,
    max_nodes: int = 150,
    seed: int = 42,
) -> nx.DiGraph:
    """
    Extract ego network around center_node up to `radius` hops.
    If the resulting graph exceeds max_nodes, sample by pagerank score.
    Returns a subgraph with the center node preserved.
    """
    ego_nodes = set(nx.ego_graph(G.to_undirected(), center_node, radius=radius).nodes())
    ego_nodes.add(center_node)

    if len(ego_nodes) > max_nodes:
        rng = np.random.default_rng(seed)
        # Always keep center; sample the rest weighted by pagerank
        others = list(ego_nodes - {center_node})
        pr = np.array([G.nodes[n].get("pagerank", 1e-9) for n in others], dtype=float)
        pr = pr / pr.sum()
        n_sample = min(max_nodes - 1, len(others))
        sampled = rng.choice(others, size=n_sample, replace=False, p=pr)
        ego_nodes = set(sampled) | {center_node}

    return G.subgraph(ego_nodes).copy()


def community_subgraph(
    enriched: pd.DataFrame,
    community_id: int | float,
    max_nodes: int = 200,
    by: str = "pagerank_score",
    seed: int = 42,
) -> nx.DiGraph:
    """
    Build a subgraph for a single community.
    Keeps only internal edges (both endpoints in community).
    Samples max_nodes by `by` column if community is larger.
    """
    members = enriched.loc[
        (enriched["src_community_id"] == community_id) &
        (enriched["dst_community_id"] == community_id)
    ]

    # Identify top nodes by centrality score
    src_rank = (members[["src", "src_pagerank_score"]]
                .rename(columns={"src": "user", "src_pagerank_score": "score"}))
    dst_rank = (members[["dst", "dst_pagerank_score"]]
                .rename(columns={"dst": "user", "dst_pagerank_score": "score"}))
    node_scores = (
        pd.concat([src_rank, dst_rank])
          .groupby("user")["score"].max()
          .nlargest(max_nodes)
    )
    top_nodes = set(node_scores.index)

    sub = members[
        members["src"].isin(top_nodes) & members["dst"].isin(top_nodes)
    ]

    G = nx.DiGraph()
    for _, row in sub.iterrows():
        G.add_node(row["src"], actor_type=row.get("src_actor_type", "unknown"),
                   pagerank=row.get("src_pagerank_score", 0.0),
                   is_broker=row.get("src_is_broker", False))
        G.add_node(row["dst"], actor_type=row.get("dst_actor_type", "unknown"),
                   pagerank=row.get("dst_pagerank_score", 0.0),
                   is_broker=row.get("dst_is_broker", False))
        G.add_edge(row["src"], row["dst"], weight=int(row["weight"]))
    return G