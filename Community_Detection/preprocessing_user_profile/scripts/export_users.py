"""
Export users with actor_type predictions and relationship counts

IMPORTANT: This script calculates n_tweeted_rel and n_received_rel which are used
in build_profiles.py for the activity metrics. These counts represent the TOTAL
number of relationships (before deduplication in export_tweets.py):
- n_tweeted_rel: count of (u)-[:tweeted]->(t) relationships
- n_received_rel: count of (t)-[:mentions]->(u) + (r)-[:mentions]->(u) relationships

These differ from n_authored_tweets/n_received_tweets which count UNIQUE content pieces
after deduplication.

*Run locally due to large data size
"""

from neo4j import GraphDatabase
import pandas as pd
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv() # Load the .env file

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

OUTPUT_DIR = Path("data")

class UserExporter:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
    
    def close(self):
        self.driver.close()
    
    def export_users(self):
        """Export active users with basic info and relationship counts"""
        query = """
        MATCH (u:User)
        WHERE u.actor_type IS NOT NULL
        
        // Count authored relationships (u-[tweeted]->t)
        OPTIONAL MATCH (u)-[:tweeted]->(t:Tweet)
        WITH u, count(t) as n_tweeted_rel
        
        // Count received relationships (t-[mentions]->u and r-[mentions]->u)
        OPTIONAL MATCH (tweet:Tweet)-[:mentions]->(u)
        WITH u, n_tweeted_rel, count(tweet) as n_mentions_tweet_rel
        
        OPTIONAL MATCH (reply:Reply)-[:mentions]->(u)
        WITH u, n_tweeted_rel, n_mentions_tweet_rel, count(reply) as n_mentions_replied_rel
        
        RETURN 
            u.username_lower as username,
            u.actor_type as actor_type,
            u.verified as verified,
            n_tweeted_rel,
            n_mentions_tweet_rel,
            n_mentions_replied_rel

        ORDER BY u.username_lower
        """
        
        with self.driver.session() as session:
            result = session.run(query)
            records = [dict(record) for record in result]
        
        df = pd.DataFrame(records)
        
        # Validation checks
        print("\n" + "="*80)
        print("USER EXPORT STATISTICS")
        print("="*80)
        print(f"Total users: {len(df):,}")
        print(f"\nRelationship counts:")
        print(f"  n_tweeted_rel: min={df['n_tweeted_rel'].min()}, max={df['n_tweeted_rel'].max():,}, mean={df['n_tweeted_rel'].mean():.1f}")
        print(f"  n_mentions_tweet_rel: min={df['n_mentions_tweet_rel'].min()}, max={df['n_mentions_tweet_rel'].max():,}, mean={df['n_mentions_tweet_rel'].mean():.1f}")
        print(f"  n_mentions_replied_rel: min={df['n_mentions_replied_rel'].min()}, max={df['n_mentions_replied_rel'].max():,}, mean={df['n_mentions_replied_rel'].mean():.1f}")
        
        print(f"\nUsers by activity type:")
        print(f"  Both authored & received (mentions and mentions_replied): {((df['n_tweeted_rel']>0) & (df['n_mentions_tweet_rel']+df['n_mentions_replied_rel']>0)).sum():,}")
        print(f"  Only authored: {((df['n_tweeted_rel']>0) & (df['n_mentions_tweet_rel']+df['n_mentions_replied_rel']==0)).sum():,}")
        print(f"  Only mentioned by tweet: {((df['n_tweeted_rel']==0) & (df['n_mentions_tweet_rel']>0)).sum():,}")
        print(f"  Only replied by reply(to tweet): {((df['n_tweeted_rel']==0) & (df['n_mentions_replied_rel']>0)).sum():,}")
        print(f"  Neither (should be 0): {((df['n_tweeted_rel']==0) & (df['n_mentions_tweet_rel']+df['n_mentions_replied_rel']==0)).sum():,}")
        
        output_path = OUTPUT_DIR / "users.parquet"
        df.to_parquet(output_path, index=False, compression='snappy')
        
        print(f"\n✓ Exported {len(df):,} users to {output_path}")
        return df

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    exporter = UserExporter(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    try:
        exporter.export_users()
    finally:
        exporter.close()