import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd


class ActorTypeDownstreamRobustness:
    """Robustness of actor-type-based downstream findings to label noise.

    Recomputes three analyses from the paper under five label conditions and
    checks whether each qualitative claim still holds.

    Analyses:
        A  Community typology (Appendix L): per-community actor shares are
           z-scored across the 21 main communities and averaged per community
           type. The community -> type assignment is kept fixed (it comes from
           K-means on six feature groups, not from actor labels alone).
        B  Network statistics (Appendix I): per-type mean degree and homophily.
        C  Brokers: broker ratio and standardized chi-square residual per
           actor type among the community-analysis users.

    Conditions:
        all          GraphSAGE predictions for all active users (paper baseline).
        conf_ge_X    GraphSAGE predictions with confidence >= X only.
        conf_lt_X    GraphSAGE predictions with confidence < X only.
        seed_llm     LLM-ensemble seed labels only (majority vote, Mixtral
                     tie-break); no GraphSAGE involved.
        noise_sim    Monte-Carlo relabeling: each user's predicted label is
                     replaced by a draw from P(human label | predicted label),
                     estimated on the human-annotated test users. The human set
                     is bootstrapped in every draw so the estimate's own
                     uncertainty is propagated.
        noise_sim_conf  As noise_sim, with separate matrices for users above
                     and below the confidence threshold.

    Definitions (B):
        Degree is the number of distinct neighbors in the full active-user
        graph, independent of which neighbors are labeled. Homophily of type t
        is the share of neighbor slots of t-users that are also t, counted
        only over edges whose two endpoints both carry a label in the given
        condition (i.e., the induced subgraph of the condition's users).
        Unweighted homophily is primary; edge-weighted is reported alongside.

    Args:
        edges_file: Parquet with unique undirected ``src``, ``dst``, ``weight``.
        predictions_file: CSV with ``username``, ``actor_type``, ``confidence``.
        consensus_file: CSV with ``username``, ``consensus_label``, ``mixtral_label``.
        hitl_file: CSV with ``username``, ``human_label``.
        communities_file: CSV with ``username``, ``community_id``, ``is_broker``
            for the community-analysis users (Neo4j export).
        community_types_file: CSV with ``community_id``, ``cluster`` for the
            main communities (cluster 1/2/3 = Type I/II/III).
        output_dir: Directory for result CSV/JSON files.
        conf_threshold: Confidence threshold for the confidence conditions.
        n_draws: Number of Monte-Carlo draws per noise condition.
        seed: Random seed.
    """

    TYPE_NAMES = {1: "Type I (NGO)", 2: "Type II (institutional)", 3: "Type III (citizen)"}

    def __init__(self,
                 edges_file,
                 predictions_file,
                 consensus_file,
                 hitl_file,
                 communities_file,
                 community_types_file,
                 output_dir,
                 conf_threshold=0.7,
                 n_draws=200,
                 seed=42):
        self._edges_file = edges_file
        self._predictions_file = predictions_file
        self._consensus_file = consensus_file
        self._hitl_file = hitl_file
        self._communities_file = communities_file
        self._community_types_file = community_types_file
        self._output_dir = Path(output_dir)
        self._conf_threshold = conf_threshold
        self._n_draws = n_draws
        self._rng = np.random.default_rng(seed)

        self._types = None
        self._pred = None         # int label per node (-1 = none)
        self._conf = None
        self._seed_label = None   # int LLM seed label per node (-1 = none)
        self._src = None
        self._dst = None
        self._weight = None
        self._degree = None
        self._hitl = None         # (pred_idx, human_idx) pairs
        self._hitl_node = None    # node index of each human-labeled user
        self._comm_pop = None     # node is in the community-analysis population
        self._is_broker = None
        self._comm_idx = None     # index of the node's main community (-1 = none)
        self._comm_ids = None
        self._comm_cluster = None  # cluster (1/2/3) per main community

    def _get_data(self) -> None:
        """Load all inputs and encode users and labels as integer arrays."""
        pred = pd.read_csv(self._predictions_file, dtype={"username": str})
        self._types = sorted(pred["actor_type"].unique())
        type2idx = {t: i for i, t in enumerate(self._types)}
        user2idx = {u: i for i, u in enumerate(pred["username"])}
        n = len(pred)
        logging.info(f"Users: {n}, actor types: {self._types}")

        self._pred = pred["actor_type"].map(type2idx).to_numpy()
        self._conf = pred["confidence"].to_numpy()

        edges = pd.read_parquet(self._edges_file)
        edges = edges[edges["src"] != edges["dst"]]
        src = edges["src"].astype(str).map(user2idx)
        dst = edges["dst"].astype(str).map(user2idx)
        keep = src.notna() & dst.notna()
        self._src = src[keep].astype(int).to_numpy()
        self._dst = dst[keep].astype(int).to_numpy()
        self._weight = edges.loc[keep, "weight"].to_numpy(dtype=float)
        self._degree = np.bincount(self._src, minlength=n) + np.bincount(self._dst, minlength=n)
        logging.info(f"Undirected edges between active users: {len(self._src)} (dropped {int((~keep).sum())})")

        cons = pd.read_csv(self._consensus_file, dtype={"username": str})
        seed = np.where(cons["consensus_label"] == "no_consensus", cons["mixtral_label"], cons["consensus_label"])
        self._seed_label = np.full(n, -1)
        idx = cons["username"].map(user2idx)
        lab = pd.Series(seed).map(type2idx)
        ok = idx.notna() & lab.notna()
        self._seed_label[idx[ok].astype(int)] = lab[ok].astype(int)
        logging.info(f"Seed users with an LLM label in the graph: {int((self._seed_label >= 0).sum())} "
                     f"(dropped {int((~ok).sum())} unmatched or out-of-taxonomy)")

        hitl = pd.read_csv(self._hitl_file, dtype={"username": str})
        h_idx = hitl["username"].map(user2idx)
        h_lab = hitl["human_label"].map(type2idx)
        ok = h_idx.notna() & h_lab.notna()
        self._hitl_node = h_idx[ok].astype(int).to_numpy()
        self._hitl = np.stack([self._pred[self._hitl_node], h_lab[ok].astype(int).to_numpy()], axis=1)
        logging.info(f"Human-labeled users used for the confusion matrix: {len(self._hitl)}")

        comm = pd.read_csv(self._communities_file, dtype={"username": str})
        c_idx = comm["username"].map(user2idx)
        ok = c_idx.notna()
        c_node = c_idx[ok].astype(int).to_numpy()
        self._comm_pop = np.zeros(n, dtype=bool)
        self._comm_pop[c_node] = True
        self._is_broker = np.zeros(n, dtype=bool)
        self._is_broker[c_node] = comm.loc[ok, "is_broker"].astype(bool).to_numpy()

        ctypes = pd.read_csv(self._community_types_file)
        self._comm_ids = ctypes["community_id"].to_numpy()
        self._comm_cluster = ctypes["cluster"].to_numpy()
        cid2idx = {c: i for i, c in enumerate(self._comm_ids)}
        self._comm_idx = np.full(n, -1)
        self._comm_idx[c_node] = comm.loc[ok, "community_id"].map(cid2idx).fillna(-1).astype(int).to_numpy()
        logging.info(f"Community-analysis users: {int(self._comm_pop.sum())} (unmatched {int((~ok).sum())}), "
                     f"in {len(self._comm_ids)} main communities: {int((self._comm_idx >= 0).sum())}, "
                     f"brokers: {int(self._is_broker.sum())}")

    def _network_stats(self, labels: np.ndarray) -> pd.DataFrame:
        """(B) Per-type degree and homophily for a label array (-1 = excluded)."""
        k = len(self._types)
        users = labels >= 0
        ls, ld = labels[self._src], labels[self._dst]
        both = (ls >= 0) & (ld >= 0)
        ls, ld, w = ls[both], ld[both], self._weight[both]
        same = ls == ld

        # Every undirected edge contributes one neighbor slot to each endpoint
        slots = np.bincount(ls, minlength=k) + np.bincount(ld, minlength=k)
        same_slots = 2 * np.bincount(ls[same], minlength=k)
        w_slots = np.bincount(ls, weights=w, minlength=k) + np.bincount(ld, weights=w, minlength=k)
        w_same = 2 * np.bincount(ls[same], weights=w[same], minlength=k)

        n_users = np.bincount(labels[users], minlength=k)
        deg_sum = np.bincount(labels[users], weights=self._degree[users], minlength=k)
        deg_median = [np.median(self._degree[labels == t]) if n_users[t] else np.nan for t in range(k)]

        with np.errstate(invalid="ignore", divide="ignore"):
            return pd.DataFrame({
                "actor_type": self._types,
                "n_users": n_users,
                "degree_mean": deg_sum / n_users,
                "degree_median": deg_median,
                "homophily": same_slots / slots,
                "homophily_weighted": w_same / w_slots,
                "n_neighbor_slots": slots,
            })

    def _community_zscores(self, labels: np.ndarray) -> pd.DataFrame:
        """(A) Actor-share z-scores per main community (rows) and actor type (cols).

        Shares are computed among the community's users that carry a label in
        the condition, then standardized per actor type across communities.
        """
        k, c = len(self._types), len(self._comm_ids)
        m = (labels >= 0) & (self._comm_idx >= 0)
        counts = np.bincount(self._comm_idx[m] * k + labels[m], minlength=c * k).reshape(c, k)
        shares = pd.DataFrame(counts / counts.sum(axis=1, keepdims=True), index=self._comm_ids, columns=self._types)
        return (shares - shares.mean()) / shares.std()

    def _type_zscores(self, z: pd.DataFrame) -> pd.DataFrame:
        """(A) Mean actor z-scores per community type."""
        return z.groupby(self._comm_cluster).mean().rename(index=self.TYPE_NAMES)

    def _broker_stats(self, labels: np.ndarray) -> pd.DataFrame:
        """(C) Broker ratio and standardized chi-square residual per actor type."""
        k = len(self._types)
        m = (labels >= 0) & self._comm_pop
        n = np.bincount(labels[m], minlength=k)
        b = np.bincount(labels[m & self._is_broker], minlength=k)
        expected = n * b.sum() / n.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            return pd.DataFrame({
                "actor_type": self._types,
                "n_users": n,
                "n_brokers": b,
                "broker_ratio": b / n,
                "std_residual": (b - expected) / np.sqrt(expected),
            })

    def _all_stats(self, labels: np.ndarray) -> dict:
        """All three analyses for one label array."""
        z = self._community_zscores(labels)
        return {"A_type": self._type_zscores(z), "A_comm": z,
                "B": self._network_stats(labels), "C": self._broker_stats(labels)}

    def _check_claims(self, st: dict, base_z: pd.DataFrame) -> dict:
        """Evaluate the paper's qualitative claims on one set of results.

        Boolean claims are True/False; the two community-level agreement
        measures against the baseline are floats.
        """
        b = st["B"].set_index("actor_type")
        c = st["C"].set_index("actor_type")
        t = st["A_type"]
        t1, t2, t3 = (t.loc[self.TYPE_NAMES[i]] for i in (1, 2, 3))
        z = st["A_comm"]
        return {
            # A: community typology descriptions
            "A_typeI_ngo_most_overrepresented": bool(t1.idxmax() == "ngo"),
            "A_typeI_politician_overrepresented": bool(t1["politician"] > 0),
            "A_typeII_org_and_sci_top2": bool(set(t2.nlargest(2).index) == {"organization", "scientist/academic"}),
            "A_typeIII_citizen_most_overrepresented": bool(t3.idxmax() == "citizen"),
            "A_typeIII_journalist_activist_overrepresented": bool(t3["journalist"] > 0 and t3["activist"] > 0),
            "A_typeIII_ngo_org_underrepresented": bool(t3["ngo"] < 0 and t3["organization"] < 0),
            "A_comm_top_actor_agreement": float((z.idxmax(axis=1) == base_z.idxmax(axis=1)).mean()),
            "A_comm_zscore_corr": float(np.corrcoef(z.to_numpy().ravel(), base_z.to_numpy().ravel())[0, 1]),
            # B: network statistics
            "B_politician_highest_degree": bool(b["degree_mean"].idxmax() == "politician"),
            "B_citizen_most_homophilic": bool(b["homophily"].idxmax() == "citizen"),
            "B_journalist_least_homophilic": bool(b["homophily"].idxmin() == "journalist"),
            # C: brokers
            "C_ngo_activist_politician_top3_broker_ratio":
                bool(set(c["broker_ratio"].nlargest(3).index) == {"ngo", "activist", "politician"}),
            "C_citizen_lowest_broker_ratio": bool(c["broker_ratio"].idxmin() == "citizen"),
        }

    @staticmethod
    def _summarize(frames: list, key_cols: list) -> pd.DataFrame:
        """Mean and 95% interval over Monte-Carlo draws of a list of frames."""
        d = pd.concat(frames)
        g = d.groupby(key_cols, sort=False)
        mean, lo, hi = g.mean(), g.quantile(0.025), g.quantile(0.975)
        out = mean.copy()
        for col in mean.columns:
            out[f"{col}_ci_low"] = lo[col]
            out[f"{col}_ci_high"] = hi[col]
        return out.reset_index()

    def _noise_draw(self, conf_aware: bool) -> np.ndarray:
        """One relabeling of all users from a bootstrapped P(human | predicted).

        With ``conf_aware`` the matrix is estimated separately for users above
        and below the confidence threshold, since errors concentrate in
        low-confidence predictions.
        """
        k = len(self._types)
        groups = [np.ones(len(self._pred), dtype=bool)]
        if conf_aware:
            high = self._conf >= self._conf_threshold
            groups = [high, ~high]
        out = np.empty(len(self._pred), dtype=int)
        for g in groups:
            hitl = self._hitl[g[self._hitl_node]]
            boot = hitl[self._rng.integers(0, len(hitl), len(hitl))]
            cm = np.zeros((k, k))
            np.add.at(cm, (boot[:, 0], boot[:, 1]), 1)
            # Smoothing so a predicted class missing from a resample stays defined
            cm += 1.0 / k
            cdf = np.cumsum(cm / cm.sum(axis=1, keepdims=True), axis=1)
            u = self._rng.random(int(g.sum()))
            out[g] = (u[:, None] > cdf[self._pred[g]]).sum(axis=1).clip(max=k - 1)
        return out

    @staticmethod
    def _long(df: pd.DataFrame, condition: str, index_name: str) -> pd.DataFrame:
        """Wide (rows x actor types) table to long format with a condition column."""
        out = df.rename_axis(index_name).reset_index().melt(id_vars=index_name, var_name="actor_type", value_name="z")
        out.insert(0, "condition", condition)
        return out

    def run(self) -> None:
        """Compute all conditions and write per-analysis tables and claim checks."""
        to = time.time()
        logging.info("Running ActorTypeDownstreamRobustness")
        self._get_data()
        self._output_dir.mkdir(parents=True, exist_ok=True)
        thr = self._conf_threshold

        conditions = {
            "all": self._pred,
            f"conf_ge_{thr}": np.where(self._conf >= thr, self._pred, -1),
            f"conf_lt_{thr}": np.where(self._conf < thr, self._pred, -1),
            "seed_llm": self._seed_label,
        }
        a_type, a_comm, b_tabs, c_tabs, claims = [], [], [], [], {}
        base_z = None
        for name, labels in conditions.items():
            st = self._all_stats(labels)
            if base_z is None:
                base_z = st["A_comm"]
            claims[name] = self._check_claims(st, base_z)
            a_type.append(self._long(st["A_type"], name, "community_type"))
            a_comm.append(self._long(st["A_comm"], name, "community_id"))
            b_tabs.append(st["B"].assign(condition=name))
            c_tabs.append(st["C"].assign(condition=name))
            logging.info(f"{name}: labeled users={int((labels >= 0).sum())}")

        for name, conf_aware in [("noise_sim", False), ("noise_sim_conf", True)]:
            logging.info(f"Start {name} with {self._n_draws} draws")
            draws = []
            for _ in range(self._n_draws):
                st = self._all_stats(self._noise_draw(conf_aware))
                st["claims"] = self._check_claims(st, base_z)
                draws.append(st)
            claims[name] = {c: float(np.mean([d["claims"][c] for d in draws])) for c in draws[0]["claims"]}
            at = self._summarize([d["A_type"].rename_axis("community_type") for d in draws], ["community_type"])
            a_type.append(self._long(at.set_index("community_type")[self._types], name, "community_type")
                          .merge(self._long(at.set_index("community_type")[[f"{t}_ci_low" for t in self._types]]
                                            .rename(columns=lambda x: x[:-7]), name, "community_type")
                                 .rename(columns={"z": "z_ci_low"}))
                          .merge(self._long(at.set_index("community_type")[[f"{t}_ci_high" for t in self._types]]
                                            .rename(columns=lambda x: x[:-8]), name, "community_type")
                                 .rename(columns={"z": "z_ci_high"})))
            b_tabs.append(self._summarize([d["B"] for d in draws], ["actor_type"]).assign(condition=name))
            c_tabs.append(self._summarize([d["C"] for d in draws], ["actor_type"]).assign(condition=name))

        def first(df):
            return df[["condition"] + [c for c in df.columns if c != "condition"]]

        a_type = pd.concat(a_type, ignore_index=True)
        b_tab = first(pd.concat(b_tabs, ignore_index=True))
        c_tab = first(pd.concat(c_tabs, ignore_index=True))
        a_type.to_csv(self._output_dir / "A_type_zscores_by_condition.csv", index=False)
        pd.concat(a_comm, ignore_index=True).to_csv(self._output_dir / "A_community_zscores_by_condition.csv", index=False)
        b_tab.to_csv(self._output_dir / "B_actor_stats_by_condition.csv", index=False)
        c_tab.to_csv(self._output_dir / "C_broker_by_condition.csv", index=False)
        claims_df = pd.DataFrame(claims)
        claims_df.to_csv(self._output_dir / "claims_by_condition.csv")
        with open(self._output_dir / "claims_by_condition.json", "w") as f:
            json.dump(claims, f, indent=2)

        pd.set_option("display.width", 250)
        print("\n=== A: mean actor z-score per community type ===")
        print(a_type.pivot_table(index=["community_type", "actor_type"], columns="condition", values="z",
                                 sort=False)[list(claims)].round(2).to_string())
        print("\n=== C: broker ratio per actor type ===")
        print(c_tab.pivot_table(index="actor_type", columns="condition", values="broker_ratio",
                                sort=False)[list(claims)].round(3).to_string())
        print("\n=== Claims (bool per condition; share of draws for noise) ===")
        print(claims_df.round(2).to_string())
        logging.info(f"Finish writing results to {self._output_dir} after {time.time() - to:.1f} seconds")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf_threshold", type=float, default=0.7)
    parser.add_argument("--n_draws", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    ActorTypeDownstreamRobustness(
        edges_file="./data/edges.parquet",
        predictions_file="./results/predictions_lr_0.005_seed42_best.csv",
        consensus_file="./data/labeled_users_consensus.csv",
        hitl_file="./data/labeled_users_hitl.csv",
        communities_file="./data/user_communities_all.csv",
        community_types_file="./data/community_types_id.csv",
        output_dir="./results/rebuttal",
        conf_threshold=args.conf_threshold,
        n_draws=args.n_draws,
        seed=args.seed,
    ).run()
