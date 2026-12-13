from __future__ import annotations

from typing import Optional, Tuple

from neo4j import Driver


def get_versions(driver: Driver, database: str) -> Tuple[str, str]:
    with driver.session(database=database) as session:
        db_result = session.run("CALL dbms.components() YIELD name, versions RETURN name, versions").single()
        db_name = db_result["name"] if db_result else "unknown"
        db_version = db_result["versions"][0] if db_result and db_result["versions"] else "unknown"

        # Try to get GDS version - handle if GDS is not installed or has different syntax
        try:
            # Try newer GDS syntax first
            gds_result = session.run("RETURN gds.version() AS version").single()
            gds_version = gds_result["version"] if gds_result else "not installed"
        except Exception:
            try:
                # Try older GDS syntax
                gds_result = session.run("CALL gds.version()").single()
                # The result might have different field names
                gds_version = gds_result.get("gdsVersion") or gds_result.get("version") or "unknown"
            except Exception:
                gds_version = "not installed"

    return f"{db_name} {db_version}", gds_version



def project_graph(
    driver: Driver,
    *,
    database: str,
    graph_name: str,
    node_label: str,
    relationship_type: str,
    relationship_alias: Optional[str] = None,
    relationship_weight_property: Optional[str] = None,
    drop_existing: bool = True,
):
    rel_config = {"orientation": "UNDIRECTED"}
    if relationship_weight_property:
        rel_config["properties"] = relationship_weight_property

    rel_name = relationship_alias or relationship_type
    relationship_projection = {
        rel_name: {
            "type": relationship_type,
            **rel_config,
        }
    }

    with driver.session(database=database) as session:
        exists = session.run(
            "CALL gds.graph.exists($graph_name) YIELD exists RETURN exists",
            graph_name=graph_name,
        ).single()["exists"]
        if exists and drop_existing:
            # Yield only graphName to avoid deprecated schema output warnings.
            session.run(
                "CALL gds.graph.drop($graph_name) YIELD graphName RETURN graphName",
                graph_name=graph_name,
            )

        result = session.run(
            "CALL gds.graph.project($graph_name, $node_label, $relationship_projection) "
            "YIELD graphName, nodeCount, relationshipCount",
            graph_name=graph_name,
            node_label=node_label,
            relationship_projection=relationship_projection,
        ).single()

    return result["graphName"], result["nodeCount"], result["relationshipCount"]
