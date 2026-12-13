"""
Export tweets with ALL necessary info for user profiling

UPDATED VERSION with:
- All emotion attributes (anger, anticipation, disgust, fear, joy, love, optimism, pessimism, sadness, surprise, trust)
- link_type attribute (tweeted, mentions, mentions_replied_to)
- theme attribute
- conversation_id as primary id for all tweet nodes

DESIGN DECISION - mentions_replied_to:
We use (u:User)<-[:mentions]-(r:Reply)-[:in_response_to]->(t:Tweet) to get the ORIGINAL
tweet content rather than the reply itself. This means:
- Users mentioned in replies get the original tweet's content/engagement for profiling
- If mentioned in multiple replies to same tweet → deduplication keeps one
- The TRUE count of reply mentions is preserved in n_received_rel (from export_users.py)
- This maximizes users we can profile with meaningful content features

DEDUPLICATION STRATEGY (Two-Stage):
1. Stage 1: Deduplicate by [tweet_id, link_type] to ensure one row per tweet-linktype pair
2. Stage 2: Deduplicate by [username, tweet_id] with priority: tweeted > mentions > mentions_replied_to
   - Handles cases where a user both authored AND was mentioned in the same tweet
   - Priority ensures we keep the most meaningful relationship for profiling

*Run locally due to large data size
"""

from neo4j import GraphDatabase
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import os
from dotenv import load_dotenv

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

OUTPUT_DIR = Path("data")
BATCH_SIZE = 100_000

class TweetExporter:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        print(f"✓ Connected to Neo4j")
    
    def close(self):
        self.driver.close()
    
    def get_query(self, mode):
        """Returns the specific query for a single relationship type"""
        
        # Define queries based on what fields each node type actually has
        if mode == 'tweeted':
            # Tweet nodes have all fields
            return """
            MATCH (u:User)-[:tweeted]->(t:Tweet)
            WHERE u.actor_type IS NOT NULL
              AND t.conversation_id IS NOT NULL
            
            RETURN DISTINCT
                t.conversation_id as tweet_id,
                u.username_lower as username,
                toString(t.created_at) as created_at,
                
                t.like_count as like_count,
                t.retweet_count as retweet_count,
                t.reply_count as reply_count,
                t.quote_count as quote_count,
                
                t.sentiment as sentiment,
                
                t.anger as anger,
                t.anticipation as anticipation,
                t.disgust as disgust,
                t.fear as fear,
                t.joy as joy,
                t.love as love,
                t.optimism as optimism,
                t.pessimism as pessimism,
                t.sadness as sadness,
                t.surprise as surprise,
                t.trust as trust,
                t.dominant_emotion as dominant_emotion,
                
                t.topic as topic,
                t.theme as theme,
                t.rhetorical_style as rhetorical_style,
                
                t.label_type as label_type,
                t.label_consequences as label_consequences,
                
                'tweeted' as link_type
                
            ORDER BY tweet_id, username
            SKIP $skip LIMIT $limit
            """
            
        elif mode == 'mentions':
            # Tweet nodes have all fields
            return """
            MATCH (t:Tweet)-[:mentions]->(u:User)
            WHERE u.actor_type IS NOT NULL
              AND t.conversation_id IS NOT NULL
            
            RETURN DISTINCT
                t.conversation_id as tweet_id,
                u.username_lower as username,
                toString(t.created_at) as created_at,
                t.like_count as like_count,
                t.retweet_count as retweet_count,
                t.reply_count as reply_count,
                t.quote_count as quote_count,
                
                t.sentiment as sentiment,
                
                t.anger as anger,
                t.anticipation as anticipation,
                t.disgust as disgust,
                t.fear as fear,
                t.joy as joy,
                t.love as love,
                t.optimism as optimism,
                t.pessimism as pessimism,
                t.sadness as sadness,
                t.surprise as surprise,
                t.trust as trust,
                t.dominant_emotion as dominant_emotion,
                
                t.topic as topic,
                t.theme as theme,
                t.rhetorical_style as rhetorical_style,
                
                t.label_type as label_type,
                t.label_consequences as label_consequences,
                
                'mentions' as link_type
                
            ORDER BY tweet_id, username
            SKIP $skip LIMIT $limit
            """
            
        elif mode == 'mentions_replied_to':
            # Follow reply back to original tweet to get content/engagement data
            # This means if a user is mentioned in multiple replies to the same tweet,
            # deduplication will keep only one (but n_received_rel in export_users.py
            # already captured the true count of reply mentions)
            return """
            MATCH (u:User)<-[:mentions]-(r:Reply)-[:in_response_to]->(t:Tweet)
            WHERE u.actor_type IS NOT NULL
              AND t.conversation_id IS NOT NULL
            
            RETURN DISTINCT
                t.conversation_id as tweet_id,
                u.username_lower as username,
                toString(t.created_at) as created_at,
                t.like_count as like_count,
                t.retweet_count as retweet_count,
                t.reply_count as reply_count,
                t.quote_count as quote_count,
                
                t.sentiment as sentiment,
                
                t.anger as anger,
                t.anticipation as anticipation,
                t.disgust as disgust,
                t.fear as fear,
                t.joy as joy,
                t.love as love,
                t.optimism as optimism,
                t.pessimism as pessimism,
                t.sadness as sadness,
                t.surprise as surprise,
                t.trust as trust,
                t.dominant_emotion as dominant_emotion,
                
                t.topic as topic,
                t.theme as theme,
                t.rhetorical_style as rhetorical_style,
                
                t.label_type as label_type,
                t.label_consequences as label_consequences,
                
                'mentions_replied_to' as link_type
                
            ORDER BY tweet_id, username
            SKIP $skip LIMIT $limit
            """

    def export_all_types(self):
        all_dfs = []
        modes = ['tweeted', 'mentions', 'mentions_replied_to']
        
        # 1. Calculate Totals
        print("Calculating totals...")
        totals = {}
        total_rows = 0
        
        with self.driver.session() as session:
            # Count Tweeted
            q1 = "MATCH (u:User)-[:tweeted]->(t:Tweet) WHERE u.actor_type IS NOT NULL AND t.conversation_id IS NOT NULL RETURN count(DISTINCT t.conversation_id + u.username_lower) as c"
            totals['tweeted'] = session.run(q1).single()['c']
            
            # Count Mentions
            q2 = "MATCH (t:Tweet)-[:mentions]->(u:User) WHERE u.actor_type IS NOT NULL AND t.conversation_id IS NOT NULL RETURN count(DISTINCT t.conversation_id + u.username_lower) as c"
            totals['mentions'] = session.run(q2).single()['c']
            
            # Count Reply Mentions (via original tweet)
            q3 = "MATCH (u:User)<-[:mentions]-(r:Reply)-[:in_response_to]->(t:Tweet) WHERE u.actor_type IS NOT NULL AND t.conversation_id IS NOT NULL RETURN count(DISTINCT t.conversation_id + u.username_lower) as c"
            totals['mentions_replied_to'] = session.run(q3).single()['c']
            
        total_rows = sum(totals.values())
        print(f"Total unique records to export: {total_rows:,}")
        for mode, count in totals.items():
            print(f"  {mode}: {count:,}")
        
        # 2. Run the 3 exports sequentially
        with tqdm(total=total_rows, desc="Exporting") as pbar:
            
            for mode in modes:
                offset = 0
                query = self.get_query(mode)
                
                while True:
                    with self.driver.session() as session:
                        result = session.run(query, skip=offset, limit=BATCH_SIZE)
                        rows = [dict(record) for record in result]
                    
                    if not rows:
                        break
                    
                    df_batch = pd.DataFrame(rows)
                    all_dfs.append(df_batch)
                    
                    count = len(rows)
                    offset += count
                    pbar.update(count)
                    
                    # If we got less than requested, this mode is done
                    if count < BATCH_SIZE:
                        break

        # 3. Combine and Apply Two-Stage Deduplication
        print("\nCombining all batches...")
        df_combined = pd.concat(all_dfs, ignore_index=True)
        print(f"  Combined: {len(df_combined):,} rows")
        
        # Stage 1: Deduplicate by [tweet_id, link_type]
        print("\nStage 1: Deduplicating by [tweet_id, link_type]...")
        before_stage1 = len(df_combined)
        df_combined = df_combined.drop_duplicates(subset=['tweet_id', 'link_type'])
        after_stage1 = len(df_combined)
        print(f"  Removed {before_stage1 - after_stage1:,} duplicates")
        print(f"  Remaining: {after_stage1:,} rows")
        
        # Stage 2: Deduplicate by [username, tweet_id] with priority
        print("\nStage 2: Deduplicating by [username, tweet_id] with priority...")
        # Assign priority: tweeted=1, mentions=2, mentions_replied_to=3
        priority_map = {'tweeted': 1, 'mentions': 2, 'mentions_replied_to': 3}
        df_combined['priority'] = df_combined['link_type'].map(priority_map)
        
        # Sort by priority (lower is better), then drop duplicates keeping first
        df_combined = df_combined.sort_values('priority')
        before_stage2 = len(df_combined)
        df_final = df_combined.drop_duplicates(subset=['username', 'tweet_id'], keep='first')
        df_final = df_final.drop(columns=['priority'])
        after_stage2 = len(df_final)
        print(f"  Removed {before_stage2 - after_stage2:,} duplicates")
        print(f"  Final: {after_stage2:,} rows")
        
        # Distribution stats
        print("\nLink Type Distribution (after deduplication):")
        link_type_counts = df_final['link_type'].value_counts()
        print(link_type_counts)
        
        # Check for users with multiple link types (should be expected)
        users_multiple_types = df_final.groupby('username')['link_type'].nunique()
        users_with_multiple = (users_multiple_types > 1).sum()
        print(f"\nUsers with multiple link types: {users_with_multiple:,}")
        
        output_path = OUTPUT_DIR / "tweets.parquet"
        df_final.to_parquet(output_path, index=False, compression='snappy')
        
        print(f"\n✓ Exported {len(df_final):,} records")
        print(f"✓ File: {output_path}")
        
        return df_final

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    exporter = TweetExporter(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    try:
        exporter.export_all_types()
    finally:
        exporter.close()