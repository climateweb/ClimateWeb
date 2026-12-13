import pandas as pd
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.neo4j_client import close_driver, get_driver
from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.utils import load_settings

from neo4j import GraphDatabase

NEO4J_UPDATE_BATCH_SIZE = 1000

def read_parquet_files(asset_dir):
    """Read the two parquet files and extract relevant identifiers."""
    print(f"Reading parquet files from {asset_dir}...")
    
    users_df = pd.read_parquet(os.path.join(asset_dir, "users_proactive.parquet"))
    tweets_df = pd.read_parquet(os.path.join(asset_dir, "tweets_proactive.parquet"))
    
    # Extract identifiers
    proactive_usernames = set(users_df["username"].values)
    proactive_conversation_ids = set(tweets_df["tweet_id"].values)
    
    print(f"Found {len(proactive_usernames)} unique users in users_proactive.parquet")
    print(f"Found {len(proactive_conversation_ids)} unique tweets in tweets_proactive.parquet")
    
    return proactive_usernames, proactive_conversation_ids


def delete_users_not_in_list(driver, proactive_usernames, database: str) -> int:
    """Delete User nodes not in the proactive list using APOC for efficiency."""
    try:
        query = """
        MATCH (u:User)
        WHERE NOT u.username_lower IN $usernames_to_keep
        WITH u
        CALL apoc.nodes.delete(u, 1000) YIELD value
        RETURN COUNT(*) as deleted_count
        """
        result = driver.execute_query(
            query,
            usernames_to_keep=list(proactive_usernames),
            database_=database,
        )
        records = result.records
        if records:
            deleted_count = records[0]["deleted_count"]
        else:
            deleted_count = 0
        print(f"Total deleted: {deleted_count} User nodes (using APOC)")
        return deleted_count
    except Exception as e:
        if "apoc" in str(e).lower():
            print("APOC not available, falling back to standard DETACH DELETE...")
            return delete_users_fallback(driver, proactive_usernames, database)
        raise


def delete_users_fallback(driver, proactive_usernames, database: str) -> int:
    """Fallback deletion method if APOC is not available."""
    try:
        # Get users to delete
        query_get = """
        MATCH (u:User)
        WHERE NOT u.username_lower IN $usernames_to_keep
        RETURN u.username_lower as username_lower
        """
        result = driver.execute_query(
            query_get,
            usernames_to_keep=list(proactive_usernames),
            database_=database,
        )
        users_to_delete = [record["username_lower"] for record in result.records]
        
        if not users_to_delete:
            print("No users to delete.")
            return 0
        
        deleted_count = 0
        for i in range(0, len(users_to_delete), NEO4J_UPDATE_BATCH_SIZE):
            batch = users_to_delete[i:i + NEO4J_UPDATE_BATCH_SIZE]
            delete_query = """
            MATCH (u:User)
            WHERE u.username_lower IN $usernames
            DETACH DELETE u
            """
            driver.execute_query(
                delete_query,
                usernames=batch,
                database_=database,
            )
            deleted_count += len(batch)
            print(f"Deleted {deleted_count}/{len(users_to_delete)} users...")
        
        print(f"Total deleted: {deleted_count} User nodes")
        return deleted_count
    except Exception as e:
        print(f"Error in fallback deletion: {e}")
        raise


def delete_tweets_not_in_list(driver, proactive_conversation_ids, database: str) -> int:
    """Delete Tweet nodes not in the proactive list using APOC for efficiency."""
    try:
        query = """
        MATCH (t:Tweet)
        WHERE NOT t.conversation_id IN $conversation_ids_to_keep
        WITH t
        CALL apoc.nodes.delete(t, 1000) YIELD value
        RETURN COUNT(*) as deleted_count
        """
        result = driver.execute_query(
            query,
            conversation_ids_to_keep=list(proactive_conversation_ids),
            database_=database,
        )
        records = result.records
        if records:
            deleted_count = records[0]["deleted_count"]
        else:
            deleted_count = 0
        print(f"Total deleted: {deleted_count} Tweet nodes (using APOC)")
        return deleted_count
    except Exception as e:
        if "apoc" in str(e).lower():
            print("APOC not available, falling back to standard DETACH DELETE...")
            return delete_tweets_fallback(driver, proactive_conversation_ids, database)
        raise


def delete_tweets_fallback(driver, proactive_conversation_ids, database: str) -> int:
    """Fallback deletion method if APOC is not available."""
    try:
        # Get tweets to delete
        query_get = """
        MATCH (t:Tweet)
        WHERE NOT t.conversation_id IN $conversation_ids_to_keep
        RETURN t.conversation_id as conversation_id
        """
        result = driver.execute_query(
            query_get,
            conversation_ids_to_keep=list(proactive_conversation_ids),
            database_=database,
        )
        tweets_to_delete = [record["conversation_id"] for record in result.records]
        
        if not tweets_to_delete:
            print("No tweets to delete.")
            return 0
        
        deleted_count = 0
        for i in range(0, len(tweets_to_delete), NEO4J_UPDATE_BATCH_SIZE):
            batch = tweets_to_delete[i:i + NEO4J_UPDATE_BATCH_SIZE]
            delete_query = """
            MATCH (t:Tweet)
            WHERE t.conversation_id IN $conversation_ids
            DETACH DELETE t
            """
            driver.execute_query(
                delete_query,
                conversation_ids=batch,
                database_=database,
            )
            deleted_count += len(batch)
            print(f"Deleted {deleted_count}/{len(tweets_to_delete)} tweets...")
        
        print(f"Total deleted: {deleted_count} Tweet nodes")
        return deleted_count
    except Exception as e:
        print(f"Error in fallback deletion: {e}")
        raise


def main() -> None:
    """Main execution function."""
    settings = load_settings()
    neo4j_settings = settings.get("neo4j", {})
    
    driver, config = get_driver()
    database = neo4j_settings.get("database") or config.database
    
    print(f"Connected to database: {database}\n")
    
    # Get asset directory
    script_dir = Path(__file__).parent
    asset_dir = script_dir.parent / "asset"
    
    if not asset_dir.exists():
        print(f"Error: Asset directory not found at {asset_dir}")
        sys.exit(1)
    
    # Read parquet files
    proactive_usernames, proactive_conversation_ids = read_parquet_files(asset_dir)
    
    try:
        # Delete users not in the list
        print("\n--- Deleting users not in proactive list ---")
        delete_users_not_in_list(driver, proactive_usernames, database)
        
        # Delete tweets not in the list
        print("\n--- Deleting tweets not in proactive list ---")
        delete_tweets_not_in_list(driver, proactive_conversation_ids, database)
        
        print("\n✓ Filtering complete!")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        close_driver(driver)


if __name__ == "__main__":
    main()
