from __future__ import annotations

from neo4j import Driver


def run_louvain(
    driver: Driver,
    *,
    database: str,
    graph_name: str,
    write_property: str = "community_louvain",
    relationship_weight_property: str | None = None,
):
    config = {"writeProperty": write_property}
    if relationship_weight_property:
        config["relationshipWeightProperty"] = relationship_weight_property

    with driver.session(database=database) as session:
        result = session.run(
            "CALL gds.louvain.write($graph_name, $config) "
            "YIELD communityCount, modularity",
            graph_name=graph_name,
            config=config,
        ).single()

    return {
        "community_count": result["communityCount"],
        "modularity": result["modularity"],
    }


def run_leiden(
    driver: Driver,
    *,
    database: str,
    graph_name: str,
    write_property: str = "community_leiden",
    gamma: float = 1.0,
    relationship_weight_property: str | None = None,
):
    config = {
        "writeProperty": write_property,
        "gamma": gamma,
    }
    if relationship_weight_property:
        config["relationshipWeightProperty"] = relationship_weight_property

    with driver.session(database=database) as session:
        result = session.run(
            "CALL gds.leiden.write($graph_name, $config) "
            "YIELD communityCount, modularity",
            graph_name=graph_name,
            config=config,
        ).single()

    return {
        "community_count": result["communityCount"],
        "modularity": result["modularity"],
    }
