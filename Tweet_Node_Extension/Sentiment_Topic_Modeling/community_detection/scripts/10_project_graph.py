from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.gds import project_graph
from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.neo4j_client import close_driver, get_driver
from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.utils import load_settings


def main() -> None:
    settings = load_settings()
    neo4j_settings = settings.get("neo4j", {})
    gds_settings = settings.get("gds", {})

    driver, config = get_driver()
    database = neo4j_settings.get("database") or config.database

    graph_name = gds_settings.get("graph_name", "community_graph")
    node_label = gds_settings.get("node_label", "Node")
    relationship_type = gds_settings.get("relationship_type", "LINKS")
    relationship_alias = gds_settings.get("relationship_alias")
    relationship_weight_property = gds_settings.get("relationship_weight_property")

    graph_name, node_count, rel_count = project_graph(
        driver,
        database=database,
        graph_name=graph_name,
        node_label=node_label,
        relationship_type=relationship_type,
        relationship_alias=relationship_alias,
        relationship_weight_property=relationship_weight_property,
        drop_existing=True,
    )

    print(f"Projected graph: {graph_name}")
    print(f"Nodes: {node_count}")
    print(f"Relationships: {rel_count}")

    close_driver(driver)


if __name__ == "__main__":
    main()
