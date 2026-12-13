from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.neo4j_client import close_driver, get_driver
from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.utils import load_settings

DESTRUCTIVE_QUERIES = {"delete_by_weight", "delete_unused_edge"}


def load_queries(csv_path: Path) -> dict[str, str]:
    df = pd.read_csv(csv_path)
    if df.empty:
        return {}

    is_folder = df.get("isFolder")
    if is_folder is None:
        df = df[df["query"].notna()]
    else:
        df = df[~df["isFolder"].fillna(False).astype(bool)]
        df = df[df["query"].notna()]

    queries = {}
    for _, row in df.iterrows():
        name = str(row.get("name", "")).strip()
        query = str(row.get("query", "")).strip()
        if name and query:
            queries[name] = query
    return queries


def run_query(session, name: str, query: str, output_dir: Path) -> None:
    result = session.run(query)
    records = result.data()
    summary = result.consume()

    if records:
        df = pd.DataFrame(records)
        output_path = output_dir / f"{name}.csv"
        df.to_csv(output_path, index=False)
        print(f"{name}: wrote {output_path}")
    else:
        counters = summary.counters
        print(
            f"{name}: no rows returned | nodes_created={counters.nodes_created} "
            f"relationships_created={counters.relationships_created} "
            f"properties_set={counters.properties_set} "
            f"nodes_deleted={counters.nodes_deleted} "
            f"relationships_deleted={counters.relationships_deleted}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run saved Cypher queries from data/community_detection_cyphers.csv"
    )
    parser.add_argument(
        "--csv",
        default="data/community_detection_cyphers.csv",
        help="Path to CSV with saved queries",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available query names",
    )
    parser.add_argument(
        "--name",
        action="append",
        help="Query name to run (can be specified multiple times)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all queries (destructive queries require explicit confirmation)",
    )
    parser.add_argument(
        "--allow-destructive",
        action="store_true",
        help="Allow destructive queries",
    )
    parser.add_argument(
        "--confirm",
        default="",
        help="Type DELETE to confirm destructive queries",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/metrics",
        help="Where to write result CSVs for read queries",
    )

    args = parser.parse_args()
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise SystemExit(f"CSV not found: {csv_path}")

    queries = load_queries(csv_path)
    if not queries:
        raise SystemExit("No queries found in CSV")

    if args.list:
        print("Available queries:")
        for name in sorted(queries.keys()):
            suffix = " (destructive)" if name in DESTRUCTIVE_QUERIES else ""
            print(f"- {name}{suffix}")
        return

    if not args.name and not args.all:
        raise SystemExit("Provide --name or --all (or use --list)")

    if args.allow_destructive and args.confirm != "DELETE":
        raise SystemExit("Destructive queries require --confirm DELETE")

    selected_names = list(queries.keys()) if args.all else args.name
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    settings = load_settings()
    neo4j_settings = settings.get("neo4j", {})

    driver, config = get_driver()
    database = neo4j_settings.get("database") or config.database

    with driver.session(database=database) as session:
        for name in selected_names:
            if name not in queries:
                print(f"Skipping unknown query: {name}")
                continue
            if name in DESTRUCTIVE_QUERIES and not args.allow_destructive:
                print(f"Skipping destructive query without --allow-destructive: {name}")
                continue
            run_query(session, name, queries[name], output_dir)

    close_driver(driver)


if __name__ == "__main__":
    main()
