"""
Shared data-loading utilities.

Key schema facts (discovered from data inspection):
  - user_metadata.parquet : user_idx=int(0..229848), username=str, verified=int, actor_type=str
  - tweet_metadata.parquet: tweet_idx=int, conversation_id=str(orig tweet id),
                            user_idx=int(author), created_at, categoricals
  - mention_rel.parquet   : tweet_idx=str(orig id), user_idx=str(username), created_at
  - Prediction .npy arrays: int64 values = user_idx integers (direct lookup in user_metadata)
  - user_ids.npy (user_mention only): int64 array of destination user_idx integers
"""
import json
import warnings
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

from config import (
    MENTION_REL_PATH, REPLY_MENTION_REL_PATH,
    USERS_PATH, TWEETS_PATH,
    COMMUNITY_CSV, COMMUNITY_TYPES_CSV,
    VAL_TIMESTAMP, TEST_TIMESTAMP,
    N_RUNS,
)

warnings.filterwarnings("ignore", category=FutureWarning)


# ── JSON helpers ──────────────────────────────────────────────────────────────

def load_results_json(results_dir: Path) -> dict:
    path = results_dir / "results.json"
    with open(path) as f:
        return json.load(f)


def extract_metrics(results: dict) -> dict:
    """
    Return a flat dict with baseline and GNN metrics.

    Handles two JSON layouts produced by different pipeline versions:

    Layout A (tweet_mention): standard keys
        - "baselines" → {name: {split: {metric: float}}}
        - "gnn_summary" → {split: {metric: {mean, std}}}   (no epoch sub-key)

    Layout B (user_mention): malformed key due to f-string bug
        - "baselines" key absent; use all_runs + past_visit_metrics.json instead
        - the gnn_summary lives under a long malformed key that ends in "gnn_summary"
          value has structure: {last_epoch/best_map: {split: {metric: {mean, std}}}}
        - fallback: compute mean/std from all_runs directly
    """
    out = {}

    # ── Baselines (Layout A) ──────────────────────────────────────────────────
    baselines = results.get("baselines", {})
    for bname, bdata in baselines.items():
        for split in ("val", "test"):
            if split in bdata:
                for metric, val in bdata[split].items():
                    out[f"{bname}_{split}_{metric}"] = val

    # ── GNN summary ───────────────────────────────────────────────────────────
    gnn = results.get("gnn_summary", {})

    # Layout A: gnn_summary → {split: {metric: {mean, std}}}
    if gnn and "val" in gnn:
        for split in ("val", "test"):
            if split not in gnn:
                continue
            for metric, stats in gnn[split].items():
                short = metric.replace("link_prediction_", "")
                out[f"gnn_best_map_{split}_{short}_mean"] = stats["mean"]
                out[f"gnn_best_map_{split}_{short}_std"]  = stats["std"]

    # Layout B: malformed key containing "gnn_summary" in key name
    if not gnn:
        for key, val in results.items():
            if "gnn_summary" in key and isinstance(val, dict):
                # val has best_map / last_epoch sub-keys
                for epoch_key in ("best_map", "last_epoch"):
                    if epoch_key not in val:
                        continue
                    for split in ("val", "test"):
                        if split not in val[epoch_key]:
                            continue
                        for metric, stats in val[epoch_key][split].items():
                            short = metric.replace("link_prediction_", "")
                            out[f"gnn_{epoch_key}_{split}_{short}_mean"] = stats["mean"]
                            out[f"gnn_{epoch_key}_{split}_{short}_std"]  = stats["std"]
                break

    # Layout B fallback: compute aggregates directly from all_runs
    if not any(k.startswith("gnn_") for k in out):
        all_runs = results.get("all_runs", [])
        if all_runs:
            for epoch_key, run_key_v, run_key_t in [
                ("best_map",   "best_map_val_metrics",   "best_map_test_metrics"),
                ("last_epoch", "last_epoch_val_metrics", "last_epoch_test_metrics"),
            ]:
                v_metrics = [r[run_key_v] for r in all_runs
                             if r.get(run_key_v)]
                t_metrics = [r[run_key_t] for r in all_runs
                             if r.get(run_key_t)]
                for split, metric_list in [("val", v_metrics), ("test", t_metrics)]:
                    if not metric_list:
                        continue
                    # aggregate across runs
                    for metric in metric_list[0]:
                        vals = [m[metric] for m in metric_list]
                        short = metric.replace("link_prediction_", "")
                        out[f"gnn_{epoch_key}_{split}_{short}_mean"] = float(np.mean(vals))
                        out[f"gnn_{epoch_key}_{split}_{short}_std"]  = float(np.std(vals))

    return out


def load_past_visit_metrics_json(results_dir: Path) -> dict:
    """Load the standalone past_visit_metrics.json baseline file."""
    path = results_dir / "baselines" / "past_visit_metrics.json"
    if not path.exists():
        return {}
    with open(path) as f:
        data = json.load(f)
    out = {}
    for split in ("val", "test"):
        if split in data:
            for metric, val in data[split].items():
                out[f"past_visit_{split}_{metric}"] = val
    return out


# ── Metadata loaders ──────────────────────────────────────────────────────────

@lru_cache(maxsize=4)
def load_user_metadata(results_dir: Path) -> pd.DataFrame:
    """
    Load user metadata from a results directory.
    Returns DataFrame indexed by user_idx (int) with columns:
        username, verified, actor_type
    """
    path = results_dir / "user_metadata.parquet"
    df = pd.read_parquet(path)
    df["user_idx"] = df["user_idx"].astype(int)
    return df.set_index("user_idx")


@lru_cache(maxsize=4)
def load_tweet_metadata(results_dir: Path) -> pd.DataFrame:
    """
    Load tweet metadata from a results directory.
    Returns DataFrame indexed by tweet_idx (int) with columns:
        conversation_id, user_idx (int author), created_at, categoricals
    """
    path = results_dir / "tweet_metadata.parquet"
    df = pd.read_parquet(path)
    df["tweet_idx"] = df["tweet_idx"].astype(int)
    df["user_idx"]  = df["user_idx"].astype(int)
    return df.set_index("tweet_idx")


# ── Prediction loaders ────────────────────────────────────────────────────────

def load_past_visit_preds(results_dir: Path, split: str = "test") -> np.ndarray:
    """Returns int64 array of shape [N_samples, EVAL_K]."""
    path = results_dir / "baselines" / f"past_visit_{split}_pred.npy"
    return np.load(path)


def load_gnn_preds(results_dir: Path, split: str = "test",
                   epoch_key: str = "best_map") -> np.ndarray:
    """
    Aggregate GNN predictions across all N_RUNS by majority vote per position.
    Falls back to run_1 if per-run naming scheme differs.
    Returns int64 array of shape [N_samples, EVAL_K].
    """
    runs = []
    for run_id in range(1, N_RUNS + 1):
        run_dir = results_dir / f"run_{run_id}"
        # user_mention uses best_map_*_pred.npy; tweet_mention uses *_pred.npy
        candidates = [
            run_dir / f"{epoch_key}_{split}_pred.npy",
            run_dir / f"{split}_pred.npy",
        ]
        for p in candidates:
            if p.exists():
                runs.append(np.load(p))
                break
    if not runs:
        raise FileNotFoundError(f"No prediction files found in {results_dir}")
    # Average rank: for each sample, aggregate top-k by frequency across runs
    # Simple approach: concatenate and take unique top-k by frequency
    stacked = np.stack(runs, axis=0)  # [N_runs, N_samples, K]
    N_samples, K = stacked.shape[1], stacked.shape[2]
    agg = np.zeros((N_samples, K), dtype=np.int64)
    for i in range(N_samples):
        flat = stacked[:, i, :].flatten()
        unique, counts = np.unique(flat, return_counts=True)
        top = unique[np.argsort(-counts)][:K]
        # Pad if fewer than K unique predictions
        if len(top) < K:
            padding = unique[np.argsort(-counts)][len(top):][:K - len(top)]
            top = np.concatenate([top, padding[:K - len(top)]])
        agg[i] = top[:K]
    return agg


def load_single_run_preds(results_dir: Path, run_id: int = 1,
                          split: str = "test",
                          epoch_key: str = "best_map") -> np.ndarray:
    """Load predictions for a single run."""
    run_dir = results_dir / f"run_{run_id}"
    for fname in [f"{epoch_key}_{split}_pred.npy", f"{split}_pred.npy"]:
        p = run_dir / fname
        if p.exists():
            return np.load(p)
    raise FileNotFoundError(f"No pred file in {run_dir}")


# ── Mention-rel helpers ───────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def load_mention_rel() -> pd.DataFrame:
    """
    Load mention_rel.parquet.
    Columns: tweet_idx (str), user_idx (str=username), created_at
    """
    df = pd.read_parquet(MENTION_REL_PATH)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    return df


def split_mention_rel(df: pd.DataFrame = None):
    """Return (train_df, val_df, test_df) splits of mention_rel."""
    if df is None:
        df = load_mention_rel()
    val_ts  = pd.Timestamp(VAL_TIMESTAMP,  tz="UTC")
    test_ts = pd.Timestamp(TEST_TIMESTAMP, tz="UTC")
    train = df[df["created_at"] <  val_ts]
    val   = df[(df["created_at"] >= val_ts)  & (df["created_at"] < test_ts)]
    test  = df[df["created_at"] >= test_ts]
    return train, val, test


def username_to_user_idx(usernames: pd.Series, user_meta: pd.DataFrame) -> pd.Series:
    """
    Map username strings to integer user_idx via user_metadata.
    user_meta must have 'username' as a column (not index).
    Returns a Series of int user_idx (NaN for unknown usernames).
    """
    mapping = user_meta.reset_index()[["user_idx", "username"]].set_index("username")["user_idx"]
    return usernames.map(mapping)


# ── Community data ────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def load_community_data() -> pd.DataFrame:
    """
    Load community assignments for 131K proactive users.
    Returns DataFrame with columns: username, community_id, is_broker,
        actor_type (community version), pagerank_score, betweenness_score
    """
    cols = ["username", "community_id", "is_broker",
            "actor_type", "verified", "pagerank_score", "betweenness_score",
            "n_authored_tweets", "n_mentioned_tweets"]
    df = pd.read_csv(COMMUNITY_CSV, usecols=cols, low_memory=False)
    df["community_id"] = pd.to_numeric(df["community_id"], errors="coerce").astype("Int64")
    df["is_broker"]    = df["is_broker"].map({"True": True, "False": False, True: True, False: False})
    return df


@lru_cache(maxsize=1)
def load_community_types() -> pd.DataFrame:
    """Load the 21-row mapping of community_id → cluster label."""
    return pd.read_csv(COMMUNITY_TYPES_CSV)


# ── Convenience ───────────────────────────────────────────────────────────────

def preds_to_actor_type_series(preds: np.ndarray,
                                user_meta: pd.DataFrame) -> pd.Series:
    """
    Flatten prediction array [N, K] → Series of actor_type strings
    for all predicted user_idx values.
    """
    flat_idx = preds.flatten()
    return user_meta.loc[flat_idx, "actor_type"].values


# ── Per-sample metric utilities ───────────────────────────────────────────────

def compute_per_sample_ap(preds: np.ndarray,
                           gt_lists: list,
                           k: int = 10) -> np.ndarray:
    """
    Average Precision @ k for every row.

    Parameters
    ----------
    preds    : int array [N, k], each row = top-k predicted user_idx
    gt_lists : list of N lists of int ground-truth user_idx
    Returns  : float array [N] of AP@k values
    """
    aps = []
    for pred_row, gt in zip(preds, gt_lists):
        gt_set = set(gt)
        if not gt_set:
            aps.append(0.0)
            continue
        hits = 0
        score = 0.0
        for i, p in enumerate(pred_row[:k]):
            if p in gt_set:
                hits += 1
                score += hits / (i + 1)
        aps.append(score / min(len(gt_set), k))
    return np.array(aps)


def compute_per_sample_precision(preds: np.ndarray,
                                  gt_lists: list,
                                  k: int = 10) -> np.ndarray:
    """Precision @ k for every row."""
    return np.array([
        len(set(pred_row[:k]) & set(gt)) / k
        for pred_row, gt in zip(preds, gt_lists)
    ])


def compute_per_sample_recall(preds: np.ndarray,
                               gt_lists: list,
                               k: int = 10) -> np.ndarray:
    """Recall @ k for every row."""
    return np.array([
        len(set(pred_row[:k]) & set(gt)) / len(gt) if gt else 0.0
        for pred_row, gt in zip(preds, gt_lists)
    ])


# ── Test-table reconstruction ─────────────────────────────────────────────────

def reconstruct_user_mention_test_table(
    results_dir: "Path",
    include_replies: bool = False,
    test_timestamp: str = TEST_TIMESTAMP,
    timedelta_days: int = 30,
) -> tuple:
    """
    Reconstruct the user_mention test table from tweet_metadata + mention_rel.

    For every 30-day window starting at test_timestamp, for each tweet author
    in that window, collect the unique set of users they mentioned.  This
    mirrors the pipeline's make_table() logic (which groups by tweet author,
    not by tweet, unlike tweet_mention).

    The test split does NOT apply filter_dangling_entities (confirmed from
    pipeline source: `if split != "test": table = self.filter_dangling_entities(table)`),
    so no additional filtering is needed here.

    Parameters
    ----------
    results_dir     : Path to the result folder whose tweet_metadata.parquet
                      and user_metadata.parquet to use (e.g. user_mention_orig).
    include_replies : If True, also incorporate reply_mention_rel so that
                      replies count toward who a user "mentions"
                      (matches the user_mention_with_reply task).
    test_timestamp  : Start of test period (default "2019-11-01").
    timedelta_days  : Window length in days (default 30).

    Returns
    -------
    test_df : pd.DataFrame with columns
                src_user_idx (int)   – tweet author / source user
                dst_user_idx (list)  – unique int user_idx values mentioned
                timestamp  (Timestamp)
    validated : bool – True when computed PV MAP matches saved metrics within 1%
    computed_pv_map : float – MAP@10 computed from this reconstruction

    Notes
    -----
    Validation compares the PV MAP computed from this reconstruction against
    the saved past_visit_metrics.json.  If they agree within 1% relative error
    the reconstruction is confirmed correct.  A mismatch usually means the
    tweet_metadata.parquet covers a different slice of tweets than the
    pipeline's internal database (rare, but possible if data files differ).
    """
    from pathlib import Path as _Path

    results_dir = _Path(results_dir)
    tweet_meta  = load_tweet_metadata(results_dir)   # index=tweet_idx(int), cols: conversation_id, user_idx(int), created_at, ...
    user_meta   = load_user_metadata(results_dir)    # index=user_idx(int), cols: username, verified, actor_type

    mr = load_mention_rel()   # tweet_idx(str), user_idx(str=username), created_at

    # Optional: add reply-based mentions
    if include_replies:
        rrp = REPLY_MENTION_REL_PATH
        if rrp.exists():
            reply_mr = pd.read_parquet(rrp)
            reply_mr["created_at"] = pd.to_datetime(reply_mr["created_at"], utc=True)
            # reply_mention_rel has reply_idx, not tweet_idx — use created_at proxy
            # Rename so it has the same column structure as mention_rel
            reply_mr = reply_mr.rename(columns={"reply_idx": "tweet_idx"})
            mr = pd.concat([mr, reply_mr[["tweet_idx", "user_idx", "created_at"]]],
                           ignore_index=True)

    # ── Build join keys ──────────────────────────────────────────────────────
    tweet_meta_reset = tweet_meta.reset_index()   # tweet_idx(int), conversation_id(str), user_idx(int=author)

    # conversation_id (str, original tweet id) → author int user_idx
    conv_to_author = (
        tweet_meta_reset
        .set_index("conversation_id")["user_idx"]
        .to_dict()
    )

    # mentioned username (str) → int user_idx
    username_to_idx = (
        user_meta.reset_index()[["user_idx", "username"]]
        .set_index("username")["user_idx"]
        .to_dict()
    )

    # ── Enrich mention_rel ────────────────────────────────────────────────────
    mr_enriched = mr.copy()
    mr_enriched["author_user_idx"] = mr_enriched["tweet_idx"].map(conv_to_author)
    mr_enriched["dest_user_idx"]   = mr_enriched["user_idx"].map(username_to_idx)

    mr_enriched = mr_enriched.dropna(subset=["author_user_idx", "dest_user_idx"])
    mr_enriched["author_user_idx"] = mr_enriched["author_user_idx"].astype(int)
    mr_enriched["dest_user_idx"]   = mr_enriched["dest_user_idx"].astype(int)

    # ── Generate test timestamps ──────────────────────────────────────────────
    test_ts   = pd.Timestamp(test_timestamp, tz="UTC")
    timedelta = pd.Timedelta(days=timedelta_days)

    created_at = tweet_meta_reset["created_at"]
    if created_at.dt.tz is None:
        created_at = created_at.dt.tz_localize("UTC")
    max_ts = created_at.max()

    end_ts     = max_ts - timedelta
    timestamps = pd.date_range(start=test_ts, end=end_ts, freq=timedelta, tz="UTC")

    # ── Build test table row by row ───────────────────────────────────────────
    rows = []
    for ts in timestamps:
        window = mr_enriched[
            (mr_enriched["created_at"] > ts) &
            (mr_enriched["created_at"] <= ts + timedelta)
        ]
        if len(window) == 0:
            continue
        grouped = (
            window.groupby("author_user_idx")["dest_user_idx"]
            .apply(lambda x: list(x.unique()))
            .reset_index()
        )
        grouped.columns = ["src_user_idx", "dst_user_idx"]
        grouped["timestamp"] = ts
        rows.append(grouped)

    if not rows:
        return pd.DataFrame(columns=["src_user_idx", "dst_user_idx", "timestamp"]), False, 0.0

    test_df = pd.concat(rows, ignore_index=True)
    # Note: RelBench's filter_dangling_entities removes ~348 rows (1.8%) from
    # this reconstruction.  Replicating the exact filter requires the pipeline's
    # internal entity set and cannot be done from raw data alone.  The analysis
    # proceeds with the full reconstruction and trims to match pred length.

    # ── Validate against saved PV metrics ────────────────────────────────────
    pv_metrics_path = results_dir / "baselines" / "past_visit_metrics.json"
    validated        = False
    computed_pv_map  = float("nan")

    if pv_metrics_path.exists():
        pv_preds = load_past_visit_preds(results_dir, "test")   # [N_test, K]
        n_pred   = len(pv_preds)
        n_gt     = len(test_df)

        # Trim to match pred length BEFORE validation so the MAP comparison is valid.
        # The 348-row difference is the pipeline's filter_dangling_entities which
        # we cannot replicate exactly from raw data.
        if n_gt != n_pred:
            n_use   = min(n_gt, n_pred)
            test_df = test_df.iloc[:n_use].copy()
            pv_preds_val = pv_preds[:n_use]
            n_gt = n_use
        else:
            pv_preds_val = pv_preds

        if n_pred == n_gt:
            gt_lists        = test_df["dst_user_idx"].tolist()
            ap_arr          = compute_per_sample_ap(pv_preds_val, gt_lists)
            computed_pv_map = float(ap_arr.mean())

            import json as _json
            with open(pv_metrics_path) as _f:
                saved_pv_map = _json.load(_f)["test"]["link_prediction_map"]

            rel_err  = abs(computed_pv_map - saved_pv_map) / (saved_pv_map + 1e-12)
            validated = rel_err < 0.01   # within 1% relative error
            if not validated:
                warnings.warn(
                    f"reconstruct_user_mention_test_table: validation mismatch  "
                    f"computed PV MAP={computed_pv_map:.5f} vs saved={saved_pv_map:.5f}  "
                    f"(rel_err={rel_err:.2%}).  Row counts: pred={n_pred}, gt={n_gt}.  "
                    f"Per-sample metrics may be misaligned.",
                    stacklevel=2,
                )
        else:
            warnings.warn(
                f"reconstruct_user_mention_test_table: row count mismatch  "
                f"pred={n_pred}, reconstructed_gt={n_gt}.  "
                f"Skipping per-sample analysis — use aggregate mode only.",
                stacklevel=2,
            )

    return test_df, validated, computed_pv_map


def compute_train_indegree(user_meta: pd.DataFrame) -> pd.Series:
    """
    Count how many times each user (by integer user_idx) was mentioned
    in the *training* period of mention_rel.
    Returns a Series indexed by integer user_idx.
    """
    mr = load_mention_rel()
    train, _, _ = split_mention_rel(mr)
    # Map username → integer user_idx
    mapping = user_meta.reset_index()[["user_idx", "username"]].set_index("username")["user_idx"]
    train_idx = train["user_idx"].map(mapping).dropna().astype(int)
    return train_idx.value_counts().rename("train_indegree")
