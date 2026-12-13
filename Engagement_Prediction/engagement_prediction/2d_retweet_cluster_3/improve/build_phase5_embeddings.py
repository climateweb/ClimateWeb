"""
build_phase5_embeddings.py — Align existing embeddings to Phase 5 splits by ID.

Use case:
- You already have a large embeddings file (e.g. bertopic_run/intermediate/embeddings.npy)
- Embedding rows follow a source table order with `conversation_id`
- Phase 5 needs rows in splits_v2 order with `tweet_id`

This script maps `conversation_id -> tweet_id` and writes an aligned .npy for improve.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import SPLITS_V2_DIR


def normalize_id(series: pd.Series) -> pd.Series:
    as_str = series.astype("string").str.strip()
    as_num = pd.to_numeric(as_str, errors="coerce").astype("Int64")
    normalized = as_num.astype("string").fillna(as_str)
    return normalized


def load_target_ids(target_id_col: str) -> tuple[pd.DataFrame, dict]:
    train = pd.read_parquet(SPLITS_V2_DIR / "train.parquet", columns=[target_id_col])
    val = pd.read_parquet(SPLITS_V2_DIR / "val.parquet", columns=[target_id_col])
    test = pd.read_parquet(SPLITS_V2_DIR / "test.parquet", columns=[target_id_col])

    target = pd.concat([train, val, test], ignore_index=True)
    target = target.rename(columns={target_id_col: "id_raw"})
    target["id_norm"] = normalize_id(target["id_raw"])
    target["occ"] = target.groupby("id_norm", dropna=False).cumcount()
    target["target_row"] = np.arange(len(target), dtype=np.int64)

    stats = {
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "n_target": int(len(target)),
        "n_target_unique": int(target["id_norm"].nunique(dropna=False)),
    }
    return target[["id_norm", "occ", "target_row", "id_raw"]], stats


def load_source_ids(
    source_table: Path,
    source_id_col: str,
    n_embeddings: int,
    source_filter_col: str | None = None,
    source_filter_value: str | None = None,
) -> pd.DataFrame:
    usecols = [source_id_col]
    if source_filter_col:
        usecols.append(source_filter_col)

    source = pd.read_csv(source_table, usecols=usecols, dtype={source_id_col: "string"}, low_memory=False)

    if source_filter_col and source_filter_value is not None:
        source = source[source[source_filter_col].astype("string") == str(source_filter_value)]

    if len(source) != n_embeddings:
        raise RuntimeError(
            f"Source table rows ({len(source):,}) != embedding rows ({n_embeddings:,}). "
            "Please use the exact source table used to produce the embeddings."
        )

    source = source.rename(columns={source_id_col: "id_raw"})
    source["id_norm"] = normalize_id(source["id_raw"])
    source["occ"] = source.groupby("id_norm", dropna=False).cumcount()
    source["source_row"] = np.arange(len(source), dtype=np.int64)
    return source[["id_norm", "occ", "source_row", "id_raw"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-embeddings", required=True)
    parser.add_argument("--source-table", required=True)
    parser.add_argument("--source-id-col", default="conversation_id")
    parser.add_argument("--source-filter-col", default=None, help="Optional source table filter column, e.g. language")
    parser.add_argument("--source-filter-value", default=None, help="Optional source table filter value, e.g. en")
    parser.add_argument("--target-id-col", default="tweet_id")
    parser.add_argument("--output", default="outputs/embeddings/phase5_aligned_from_conversation.npy")
    parser.add_argument("--save-unmatched", action="store_true")
    parser.add_argument("--allow-many-to-one", action="store_true", help="For duplicate target IDs, reuse first source embedding")
    args = parser.parse_args()

    source_embeddings_path = Path(args.source_embeddings)
    source_table_path = Path(args.source_table)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not source_embeddings_path.exists():
        raise FileNotFoundError(f"source embeddings not found: {source_embeddings_path}")
    if not source_table_path.exists():
        raise FileNotFoundError(f"source table not found: {source_table_path}")

    embeddings = np.load(source_embeddings_path, mmap_mode="r")
    n_source, emb_dim = int(embeddings.shape[0]), int(embeddings.shape[1])
    print(f"source embeddings: {source_embeddings_path} shape={embeddings.shape}")

    target, target_stats = load_target_ids(args.target_id_col)
    print(
        f"target rows: {target_stats['n_target']:,} "
        f"(train={target_stats['n_train']:,}, val={target_stats['n_val']:,}, test={target_stats['n_test']:,})"
    )

    source = load_source_ids(
        source_table_path,
        args.source_id_col,
        n_source,
        source_filter_col=args.source_filter_col,
        source_filter_value=args.source_filter_value,
    )
    print(f"source rows: {len(source):,} from {source_table_path}")

    mapping = target.merge(
        source[["id_norm", "occ", "source_row"]],
        on=["id_norm", "occ"],
        how="left",
        validate="1:1",
    )

    if args.allow_many_to_one:
        fallback = source.drop_duplicates(subset=["id_norm"], keep="first")[["id_norm", "source_row"]]
        missing_mask = mapping["source_row"].isna()
        if missing_mask.any():
            fill = mapping.loc[missing_mask, ["id_norm"]].merge(
                fallback,
                on="id_norm",
                how="left",
            )
            mapping.loc[missing_mask, "source_row"] = fill["source_row"].values

    matched_mask = mapping["source_row"].notna().to_numpy()
    matched_count = int(matched_mask.sum())
    unmatched_count = int(len(mapping) - matched_count)

    aligned = np.zeros((len(mapping), emb_dim), dtype=np.float32)
    if matched_count > 0:
        src_idx = mapping.loc[matched_mask, "source_row"].astype(np.int64).to_numpy()
        tgt_idx = mapping.loc[matched_mask, "target_row"].astype(np.int64).to_numpy()
        aligned[tgt_idx] = np.asarray(embeddings[src_idx], dtype=np.float32)

    np.save(output_path, aligned)
    print(f"saved aligned embeddings: {output_path} shape={aligned.shape}")
    print(f"matched={matched_count:,} unmatched={unmatched_count:,} ({matched_count/len(mapping):.2%} matched)")

    meta = {
        "source_embeddings": str(source_embeddings_path),
        "source_table": str(source_table_path),
        "source_id_col": args.source_id_col,
        "target_id_col": args.target_id_col,
        "output": str(output_path),
        "shape": [int(aligned.shape[0]), int(aligned.shape[1])],
        "matched_rows": matched_count,
        "unmatched_rows": unmatched_count,
        "match_rate": matched_count / len(mapping),
        **target_stats,
    }

    meta_path = output_path.with_suffix(".json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"saved metadata: {meta_path}")

    if args.save_unmatched and unmatched_count > 0:
        unmatched_path = output_path.with_name(output_path.stem + "_unmatched_ids.csv")
        mapping.loc[~matched_mask, ["target_row", "id_raw", "id_norm", "occ"]].to_csv(unmatched_path, index=False)
        print(f"saved unmatched ids: {unmatched_path}")


if __name__ == "__main__":
    main()
