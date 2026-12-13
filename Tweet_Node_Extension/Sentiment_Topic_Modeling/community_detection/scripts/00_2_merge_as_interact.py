import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.neo4j_client import close_driver, get_driver
from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.utils import load_settings

# ============================================================================
# Cypher Queries for Building INTERACTS Relationships
# ============================================================================

# Query 1: Merge INTERACTS from tweet mentions
QUERY_TWEET_MENTION = """
CALL apoc.periodic.iterate(
    "
    MATCH (u1:User)-[:tweeted]->(:Tweet)-[:mentions]->(u2:User)
    WHERE u1 <> u2
    RETURN u1, u2
    ",
    "
    MERGE (u1)-[r:INTERACTS]->(u2)
    SET r.weight = coalesce(r.weight,0) + 1
    ",
    {batchSize:1000, parallel:false}
)
"""

# Query 2: Merge INTERACTS from reply mentions
QUERY_MENTION_REPLY_MENTION = """
CALL apoc.periodic.iterate(
    "
    MATCH (u1:User)<-[:mentions]-(r:Reply)-[:mentions]->(u2:User)
    WHERE u1 <> u2
    RETURN u1, u2
    ",
    "
    MERGE (u1)-[r:INTERACTS]->(u2)
    SET r.weight = coalesce(r.weight,0) + 1
    ",
    {batchSize:1000, parallel:false}
)
"""

# Query 3: Merge INTERACTS from tweet mention chains
QUERY_MENTION_TWEET_MENTION = """
CALL apoc.periodic.iterate(
    "
    MATCH (u1:User)<-[:mentions]-(t:Tweet)-[:mentions]->(u2:User)
    WHERE u1 <> u2
    RETURN u1, u2
    ",
    "
    MERGE (u1)-[r:INTERACTS]->(u2)
    SET r.weight = coalesce(r.weight,0) + 1
    ",
    {batchSize:1000, parallel:false}
)
"""

# Query 4: Merge INTERACTS from reply mentions to tweets
QUERY_MENTION_IN_RESPONSE_TO_TWEET = """
CALL apoc.periodic.iterate(
    "
    MATCH (u1:User)<-[:mentions]-(r:Reply)-[:in_response_to]->(t:Tweet)<-[:tweeted]-(u2:User)
    WHERE u1 <> u2
    RETURN u1, u2
    ",
    "
    MERGE (u1)-[r:INTERACTS]->(u2)
    SET r.weight = coalesce(r.weight,0) + 1
    ",
    {batchSize:1000, parallel:false}
)
"""

# Query 5: Merge INTERACTS from reply mentions to mentions
QUERY_MENTION_IN_RESPONSE_TO_MENTION = """
CALL apoc.periodic.iterate(
    "
    MATCH (u1:User)<-[:mentions]-(r:Reply)-[:in_response_to]->(:Tweet)-[:mentions]->(u2:User)
    WHERE u1 <> u2
    RETURN u1, u2
    ",
    "
    MERGE (u1)-[r:INTERACTS]->(u2)
    SET r.weight = coalesce(r.weight,0) + 1
    ",
    {batchSize:1000, parallel:false}
)
"""

# Query 6: Delete INTERACTS edges connected to inactive users
QUERY_DELETE_EDGE_INACTIVE_USER = """
CALL apoc.periodic.iterate(
    "
    MATCH (u1:User)-[r:INTERACTS]-(u2:User)
    WHERE u1.actor_type = 'inactive'
       OR u2.actor_type = 'inactive'
    RETURN r
    ",
    "
    DELETE r
    ",
    {batchSize: 500, parallel: false}
)
"""

# Query 7: Delete inactive user nodes
QUERY_DELETE_INACTIVE_USER = """
CALL apoc.periodic.iterate(
    "
    MATCH (u:User)
    WHERE u.actor_type = 'inactive'
    RETURN u
    ",
    "
    DETACH DELETE u
    ",
    {batchSize: 500, parallel: false}
)
"""

# Queries execution order
QUERIES = [
    {'name': 'tweet-mention', 'query': QUERY_TWEET_MENTION},
    {'name': 'mention-reply-mention', 'query': QUERY_MENTION_REPLY_MENTION},
    {'name': 'mention-tweet-mention', 'query': QUERY_MENTION_TWEET_MENTION},
    {'name': 'mention-in-response-to-tweet', 'query': QUERY_MENTION_IN_RESPONSE_TO_TWEET},
    {'name': 'mention-in-response-to-mention', 'query': QUERY_MENTION_IN_RESPONSE_TO_MENTION},
    {'name': 'delete-edge-to-inactive-user', 'query': QUERY_DELETE_EDGE_INACTIVE_USER},
    {'name': 'delete-inactive-user', 'query': QUERY_DELETE_INACTIVE_USER},
]


def execute_query(driver, database: str, query_name: str, query_text: str) -> bool:
    """Execute a single Cypher query."""
    try:
        print(f"--- {query_name} ---")
        records = driver.execute_query(
            query_text,
            database_=database,
        )
        print(f"✓ {query_name} completed successfully")
        return True
    except Exception as e:
        print(f"✗ Error executing {query_name}: {e}")
        return False


def main() -> None:
    """Main function to orchestrate query execution."""
    # Load settings
    settings = load_settings()
    neo4j_settings = settings.get("neo4j", {})
    
    # Get driver and config
    driver, config = get_driver()
    database = neo4j_settings.get("database") or config.database
    
    try:
        # Execute each query in sequence
        successful = 0
        failed = 0
        
        print(f"Connecting to Neo4j at {config.uri}...")
        print(f"Executing {len(QUERIES)} queries...\n")
        
        for query_info in QUERIES:
            success = execute_query(driver, database, query_info['name'], query_info['query'])
            if success:
                successful += 1
            else:
                failed += 1
        
        # Summary
        print(f"\n{'='*50}")
        print(f"Execution Summary:")
        print(f"  Total queries: {len(QUERIES)}")
        print(f"  Successful: {successful}")
        print(f"  Failed: {failed}")
        print(f"{'='*50}")
        
        if failed > 0:
            sys.exit(1)
    
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    finally:
        close_driver(driver)


if __name__ == "__main__":
    main()
