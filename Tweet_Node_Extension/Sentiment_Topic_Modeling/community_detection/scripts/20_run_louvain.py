from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.community import run_louvain
from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.neo4j_client import close_driver, get_driver
from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.utils import load_settings


def main() -> None:
    settings = load_settings()
    neo4j_settings = settings.get("neo4j", {})
    gds_settings = settings.get("gds", {})

    driver, config = get_driver()
    database = neo4j_settings.get("database") or config.database
    graph_name = gds_settings.get("graph_name", "community_graph")
    community_property = gds_settings.get("community_property", "community_louvain")
    relationship_weight_property = gds_settings.get("relationship_weight_property")

    result = run_louvain(
        driver,
        database=database,
        graph_name=graph_name,
        write_property=community_property,
        relationship_weight_property=relationship_weight_property,
    )

    print("Louvain complete")
    print(f"Community count: {result['community_count']}")
    print(f"Modularity: {result['modularity']}")

    close_driver(driver)


if __name__ == "__main__":
    main()
