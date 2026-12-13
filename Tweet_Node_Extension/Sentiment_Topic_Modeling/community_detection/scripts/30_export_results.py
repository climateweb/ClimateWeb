from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.neo4j_client import close_driver, get_driver
from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.utils import load_settings


def export_property(session, node_label: str, property_name: str) -> pd.DataFrame:
    query = (
        f"MATCH (n:`{node_label}`) "
        f"WHERE n.{property_name} IS NOT NULL "
        f"RETURN id(n) AS node_id, n.{property_name} AS community"
    )
    records = session.run(query).data()
    return pd.DataFrame(records)


def main() -> None:
    settings = load_settings()
    neo4j_settings = settings.get("neo4j", {})
    gds_settings = settings.get("gds", {})

    driver, config = get_driver()
    database = neo4j_settings.get("database") or config.database
    node_label = gds_settings.get("node_label", "Node")
    community_property = gds_settings.get("community_property")

    output_dir = Path("outputs/communities")
    output_dir.mkdir(parents=True, exist_ok=True)

    with driver.session(database=database) as session:
        properties = (
            [community_property]
            if community_property
            else ["community_louvain", "community_leiden"]
        )
        for prop in properties:
            if not prop:
                continue
            df = export_property(session, node_label=node_label, property_name=prop)
            if df.empty:
                print(f"No data for {prop}, skipping")
                continue
            path = output_dir / f"{prop}.csv"
            df.to_csv(path, index=False)
            print(f"Wrote {path}")

    close_driver(driver)


if __name__ == "__main__":
    main()
