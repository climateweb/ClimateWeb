import pandas as pd
from neo4j import GraphDatabase

from constant import *

users = pd.read_parquet(USERS_PROACTIVE_FILE)
users = users.drop(columns=["description"])
tweets = pd.read_parquet(TWEETS_PROACTIVE_FILE)
tweets = tweets.drop(columns=["link_type"])
tweets = tweets.drop(columns=["quote_count"])
tweets["engagement_count"] = tweets["like_count"] + tweets["retweet_count"] + tweets["reply_count"]
tweets["reply_to_like_ratio"] = tweets["reply_count"] / (tweets["like_count"] + 1)

# Build user_type from activity relation counts
users["n_tweeted_rel"] = pd.to_numeric(users["n_tweeted_rel"], errors="coerce").fillna(0)
users["n_mentions_tweet_rel"] = pd.to_numeric(users["n_mentions_tweet_rel"], errors="coerce").fillna(0)
users["n_mentions_replied_rel"] = pd.to_numeric(users["n_mentions_replied_rel"], errors="coerce").fillna(0)

has_authored = users["n_tweeted_rel"] > 0
has_received = (users["n_mentions_tweet_rel"] > 0) | (users["n_mentions_replied_rel"] > 0)

users.loc[has_authored & has_received, "user_type"] = "Conversational Core"
users.loc[has_authored & ~has_received, "user_type"] = "Broadcaster"
users.loc[~has_authored & has_received, "user_type"] = "Audience"
users.drop(columns=["n_tweeted_rel", "n_mentions_tweet_rel", "n_mentions_replied_rel"], inplace=True)

joined = tweets.merge(users, on="username", how="left", suffixes=("_tweet", "_user"))

# Query entity-related fields from Tweet nodes and join by tweet_id.
entity_query = """
MATCH (t:Tweet)
RETURN
	t.conversation_id AS tweet_id,
	t.ordinal AS ner_ordinal,
	t.quantity AS ner_quantity,
	t.percent AS ner_percent,
	t.money AS ner_money,
	t.cardinal AS ner_cardinal,
	t.date AS ner_date,
	t.time AS ner_time,
	t.event AS ner_event,
	t.fac AS ner_fac,
	t.gpe AS ner_gpe,
	t.norp AS ner_norp,
	t.loc AS ner_loc,
	t.language AS ner_language,
	t.law AS ner_law,
	t.org AS ner_org,
	t.person AS ner_person,
	t.product AS ner_product,
	t.work_of_art AS ner_work_of_art
"""

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
with driver.session(database=NEO4J_DATABASE) if NEO4J_DATABASE else driver.session() as session:
		entity_records = [record.data() for record in session.run(entity_query)]
driver.close()

entity_df = pd.DataFrame(entity_records)
joined["tweet_id"] = joined["tweet_id"].astype(str)
entity_df["tweet_id"] = entity_df["tweet_id"].astype(str)
joined = joined.merge(entity_df, on="tweet_id", how="left")

# Compute total NER count across all entity fields for each tweet.
ner_cols = [
	"ner_ordinal", "ner_quantity", "ner_percent", "ner_money", "ner_cardinal", "ner_date", "ner_time", "ner_event",
	"ner_fac", "ner_gpe", "ner_norp", "ner_loc", "ner_language", "ner_law", "ner_org", "ner_person", "ner_product", "ner_work_of_art",
]

def count_ner_value(value):
	if pd.isna(value):
		return 0
	if isinstance(value, str):
		return 1 if value.strip() != "" else 0
	return 1

joined["ner_count"] = joined[ner_cols].apply(
	lambda row: sum(count_ner_value(row[col]) for col in ner_cols), axis=1
)

joined.to_parquet(TWEETS_OUTPUT_FILE, index=False)

print(f"done: {len(joined)} rows -> {TWEETS_OUTPUT_FILE}")
