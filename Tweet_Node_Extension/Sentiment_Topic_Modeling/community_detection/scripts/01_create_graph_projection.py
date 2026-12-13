"""
Create GDS graph projection for user mention network.
Handles existing graphs by dropping them first.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.neo4j_client import close_driver, get_driver
from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.utils import load_settings


def check_and_drop_graph(driver, database: str, graph_name: str) -> None:
    """Check if graph exists and drop it if it does."""
    check_query = """
    CALL gds.graph.exists($graphName) YIELD exists
    RETURN exists
    """
    
    with driver.session(database=database) as session:
        result = session.run(check_query, graphName=graph_name)
        exists = result.single()['exists']
        
        if exists:
            print(f"Graph '{graph_name}' already exists. Dropping it...")
            drop_query = f"CALL gds.graph.drop('{graph_name}')"
            drop_result = session.run(drop_query)
            print(f"Graph dropped: {drop_result.single()}")
        else:
            print(f"Graph '{graph_name}' does not exist yet.")


def create_graph_projection(driver, database: str, graph_name: str) -> dict:
    """Create a GDS graph projection for the user mention network."""
    create_query = f"""
    CALL gds.graph.project(
      '{graph_name}',
      'User',
      {{
        MENTIONS_USER: {{
          type: 'INTERACTS',
          orientation: 'UNDIRECTED',
          properties: 'weight'
        }}
      }}
    )
    """
    
    with driver.session(database=database) as session:
        result = session.run(create_query)
        record = result.single()
        
        print(f"\n✓ Graph projection '{graph_name}' created successfully!")
        print(f"  Node count: {record.get('nodeCount', 'N/A'):,}")
        print(f"  Relationship count: {record.get('relationshipCount', 'N/A'):,}")
        
        return dict(record)


def list_graphs(driver, database: str) -> None:
    """List all GDS graph projections."""
    list_query = "CALL gds.graph.list() YIELD graphName, nodeCount, relationshipCount"
    
    print("\n📊 All GDS Graph Projections:")
    print("-" * 60)
    
    with driver.session(database=database) as session:
        result = session.run(list_query)
        for record in result:
            print(f"  {record['graphName']}:")
            print(f"    Nodes: {record['nodeCount']:,}")
            print(f"    Relationships: {record['relationshipCount']:,}")
            print()


def main() -> None:
    """Main execution function."""
    settings = load_settings()
    neo4j_settings = settings.get("neo4j", {})
    
    driver, config = get_driver()
    database = neo4j_settings.get("database") or config.database
    
    print(f"Connected to database: {database}\n")
    
    graph_name = "user-mention-graph"
    
    try:
        # Check and drop existing graph
        check_and_drop_graph(driver, database, graph_name)
        
        # Create new graph projection
        create_graph_projection(driver, database, graph_name)
        
        # List all graphs
        list_graphs(driver, database)
        
    finally:
        close_driver(driver)
        print("Connection closed.")


if __name__ == "__main__":
    main()
