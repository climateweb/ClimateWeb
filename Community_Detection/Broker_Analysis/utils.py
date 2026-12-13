import pandas as pd
import csv
from neo4j import GraphDatabase

from constant import *

def load_user_community(file_path=USER_COMMUNITY_CSV_FILE):
  user_community = pd.read_csv(file_path)
  return user_community

def merge_broker_types_from_neo4j(user_community):
  """
  Read broker type data from Neo4j and merge it into the DataFrame.
  Matching is performed using username_lower.
  
  Parameters:
  -----------
  user_community : DataFrame
    User community DataFrame, which must contain a 'username' column
  
  Returns:
  --------
  DataFrame with dom_broker_comm and dom_broker_actor columns added.
  """
  if not NEO4J_URI or not NEO4J_USER or not NEO4J_PASS:
    print("Warning: Missing Neo4j credentials. Skipping broker type merge.")
    return user_community
  
  # Create username_lower for matching if not exists
  if "username_lower" not in user_community.columns:
    user_community["username_lower"] = user_community["username"].str.lower()
  
  # Query Neo4j for broker types
  query = """
  MATCH (u:User {isBroker:true})
  RETURN 
    toLower(u.username_lower) AS username_lower,
    u.dom_broker_comm AS dom_broker_comm,
    u.dom_broker_actor AS dom_broker_actor,
    u.broker_total_comm AS broker_total_comm,
    u.broker_total_actor AS broker_total_actor
  """
  
  driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
  
  try:
    with driver.session(database=NEO4J_DATABASE) if NEO4J_DATABASE else driver.session() as session:
      result = session.run(query)
      records = [record.data() for record in result]
      
      if not records:
        print("Warning: No broker types found in Neo4j.")
        return user_community
      
      # Convert to DataFrame
      broker_types_df = pd.DataFrame(records)
      
      print(f"Loaded {len(broker_types_df)} broker types from Neo4j")
      
      # Merge on username_lower
      merged = user_community.merge(
        broker_types_df,
        on="username_lower",
        how="left"
      )
      
      # Report merge statistics
      matched = merged["dom_broker_comm"].notna().sum()
      total_brokers = (user_community["is_broker"] == True).sum()
      print(f"Matched {matched}/{total_brokers} brokers with Neo4j types")
      
      return merged
      
  finally:
    driver.close()

def get_top_n_brokers(brokers, top_percent=0.01):
  count = len(brokers)
  brokers["betweenness_score"] = pd.to_numeric(brokers["betweenness_score"], errors="coerce")
  brokers["cross_edges"] = pd.to_numeric(brokers["cross_edges"], errors="coerce").fillna(0)

  # Get top 10% by each metric
  top_betweenness_brokers = brokers.nlargest(int(count * 0.1), "betweenness_score")
  top_cross_edge_brokers = brokers.nlargest(int(count * 0.1), "cross_edges")

  # Find intersection by username
  intersection_usernames = set(top_betweenness_brokers["username"]) & set(top_cross_edge_brokers["username"])
  intersection_brokers = brokers[brokers["username"].isin(intersection_usernames)].copy()

  # Sort by both metrics and take top 1%
  top_n = max(1, int(count * top_percent))
  top_brokers = intersection_brokers.sort_values(
    by=["betweenness_score", "cross_edges"],
    ascending=[False, False],
  ).head(top_n)

  return top_brokers

def analyze_broker_list(broker_list, label=""):
  """
  Comprehensive broker analysis covering 6 dimensions:
  1. Network Structure - pagerank, betweenness, cross_edges
  2. Identity Type - actor roles and verifications
  3. Activity Intensity - tweet count, visibility, engagement
  4. Emotion/Sentiment - emotion profiles, sentiment trends
  5. Topic Signature - authored/received topic distributions
  6. Spread Influence - likes, retweets, replies effectiveness
  
  Parameters:
  -----------
  broker_list : DataFrame
    Broker dataframe to analyze
  label : str
    Label for the analysis output
  """
  print(f"\n{'='*80}")
  print(f"Broker Analysis: {label}")
  print(f"{'='*80}")
  
  broker_list_copy = broker_list.copy()
  
  # ========== 1. NETWORK STRUCTURE ==========
  print(f"\n[1] NETWORK STRUCTURE")
  if "pagerank_score" in broker_list_copy.columns:
    print(f"PageRank - avg={broker_list_copy['pagerank_score'].mean():.4f}, max={broker_list_copy['pagerank_score'].max():.4f}")
  if "betweenness_score" in broker_list_copy.columns:
    print(f"Betweenness - avg={broker_list_copy['betweenness_score'].mean():.4f}, max={broker_list_copy['betweenness_score'].max():.4f}")
  if "cross_edges" in broker_list_copy.columns:
    print(f"Cross-edges - avg={broker_list_copy['cross_edges'].mean():.2f}, max={broker_list_copy['cross_edges'].max():.2f}")
  print(f"Total count: {len(broker_list_copy)}")
  
  # ========== 2. IDENTITY TYPE ==========
  print(f"\n[2] IDENTITY TYPE")
  if "actor_type" in broker_list_copy.columns:
    print(f"\nActor Type Distribution:")
    actor_dist = broker_list_copy["actor_type"].value_counts()
    print(actor_dist.to_string())
  
  # Verify status
  if "verified" in broker_list_copy.columns:
    verified_count = (broker_list_copy["verified"] == True).sum()
    print(f"\nVerified accounts: {verified_count}/{len(broker_list_copy)} ({verified_count/len(broker_list_copy)*100:.1f}%)")
  
  # Role types
  role_cols = [col for col in broker_list_copy.columns if col.startswith("actor_")]
  if role_cols:
    print(f"\nRole Distribution:")
    for col in role_cols:
      count = (broker_list_copy[col] == True).sum()
      if count > 0:
        print(f"  {col}: {count}")
  
  # ========== 3. ACTIVITY INTENSITY ==========
  print(f"\n[3] ACTIVITY INTENSITY")
  if "n_authored_tweets" in broker_list_copy.columns:
    print(f"Authored tweets - avg={broker_list_copy['n_authored_tweets'].mean():.1f}, max={broker_list_copy['n_authored_tweets'].max():.0f}")
  if "n_mentions_replied_tweets" in broker_list_copy.columns:
    print(f"Mentions replied - avg={broker_list_copy['n_mentions_replied_tweets'].mean():.1f}")
  if "visibility_ratio" in broker_list_copy.columns:
    print(f"Visibility ratio - avg={broker_list_copy['visibility_ratio'].mean():.4f}")
  
  # Calculate engagement effectiveness
  if "received_avg_likes" in broker_list_copy.columns and "n_authored_tweets" in broker_list_copy.columns:
    broker_list_copy["engagement_ratio"] = broker_list_copy["received_avg_likes"] / (broker_list_copy["n_authored_tweets"] + 1)
    print(f"Engagement ratio - avg={broker_list_copy['engagement_ratio'].mean():.4f}")
  
  # ========== 4. EMOTION & SENTIMENT ==========
  print(f"\n[4] EMOTION & SENTIMENT")
  
  # Sentiment
  if "authored_sentiment_avg" in broker_list_copy.columns:
    print(f"Authored sentiment - avg={broker_list_copy['authored_sentiment_avg'].mean():.4f}")
  if "received_sentiment_avg" in broker_list_copy.columns:
    print(f"Received sentiment - avg={broker_list_copy['received_sentiment_avg'].mean():.4f}")
  
  # Sentiment entropy
  if "authored_sentiment_std" in broker_list_copy.columns:
    print(f"Sentiment consistency (std) - avg={broker_list_copy['authored_sentiment_std'].mean():.4f}")
  
  # Top 5 emotions in authored content
  emotion_cols = [col for col in broker_list_copy.columns if "emotion_" in col.lower() and "authored" in col.lower()]
  if emotion_cols:
    print(f"\nTop 5 Authored Emotions:")
    top_emotions = broker_list_copy[emotion_cols].mean().nlargest(5)
    for emotion, score in top_emotions.items():
      print(f"  {emotion}: {score:.4f}")
  
  # Emotion entropy (sentiment diversity)
  if "authored_emotion_entropy" in broker_list_copy.columns:
    print(f"Emotion entropy (diversity) - avg={broker_list_copy['authored_emotion_entropy'].mean():.4f}")
  
  # ========== 5. TOPIC SIGNATURE ==========
  print(f"\n[5] TOPIC SIGNATURE")
  
  # Authored topics
  authored_topic_cols = [col for col in broker_list_copy.columns if "topic_" in col.lower() and "authored" in col.lower()]
  if authored_topic_cols:
    print(f"\nTop 5 Authored Topics:")
    top_authored_topics = broker_list_copy[authored_topic_cols].mean().nlargest(5)
    for topic, score in top_authored_topics.items():
      clean_name = topic.replace("authored_topic_", "").replace("_", " ").title()
      print(f"  {clean_name}: {score:.4f}")
  
  # Received topics
  received_topic_cols = [col for col in broker_list_copy.columns if "topic_" in col.lower() and "received" in col.lower()]
  if received_topic_cols:
    print(f"\nTop 5 Received Topics:")
    top_received_topics = broker_list_copy[received_topic_cols].mean().nlargest(5)
    for topic, score in top_received_topics.items():
      clean_name = topic.replace("received_topic_", "").replace("_", " ").title()
      print(f"  {clean_name}: {score:.4f}")
  
  # Topic entropy
  if "authored_topic_entropy" in broker_list_copy.columns:
    print(f"Topic entropy (diversity) - avg={broker_list_copy['authored_topic_entropy'].mean():.4f}")
  
  # ========== 6. SPREAD INFLUENCE ==========
  print(f"\n[6] SPREAD INFLUENCE")
  
  if "received_total_likes" in broker_list_copy.columns:
    print(f"Total received likes - sum={broker_list_copy['received_total_likes'].sum():.0f}, avg={broker_list_copy['received_total_likes'].mean():.1f}")
  if "received_total_retweets" in broker_list_copy.columns:
    print(f"Total received retweets - sum={broker_list_copy['received_total_retweets'].sum():.0f}, avg={broker_list_copy['received_total_retweets'].mean():.1f}")
  if "received_total_replies" in broker_list_copy.columns:
    print(f"Total received replies - sum={broker_list_copy['received_total_replies'].sum():.0f}, avg={broker_list_copy['received_total_replies'].mean():.1f}")
  
  # Retweet efficiency (retweets per tweet)
  if "received_total_retweets" in broker_list_copy.columns and "n_mentioned_tweets" in broker_list_copy.columns:
    broker_list_copy["retweet_efficiency"] = broker_list_copy["received_total_retweets"] / (broker_list_copy["n_mentioned_tweets"] + 1)
    print(f"Retweet efficiency - avg={broker_list_copy['retweet_efficiency'].mean():.4f}")
  
  # ========== SUMMARY: TOP 10 BY COMBINED METRICS ==========
  print(f"\n{'='*80}")
  print(f"[TOP 10] Combined by betweenness_score + cross_edges")
  print(f"{'='*80}")
  display_cols = ["username", "actor_type", "betweenness_score", "cross_edges", "engagement_ratio", "visibility_ratio"]
  available_cols = [col for col in display_cols if col in broker_list_copy.columns]
  print(broker_list_copy[available_cols].head(10).to_string())