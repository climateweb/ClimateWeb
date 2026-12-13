from neo4j import GraphDatabase
import pandas as pd
import csv

from Write_Neo4j.utils import * 
from Write_Neo4j.constant import *

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))

# df = pd.DataFrame()
# for file, label in TWEET_LABEL_RELATION_MAPPING:
#   df = format_csv(
#     pk="conversation_id",
#     input=file,
#     label=label,
#     df=df
#   )
# df.to_csv(TWEET_EXT_INPUT_FILE, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')

# for file, label in USER_LABEL_RELATION_MAPPING:
#   df = format_csv(
#     pk="username_lower",
#     input=file,
#     label=label,
#     df=df
#   )
# df.to_csv(USER_EXT_INPUT_FILE, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')

# update_tweet_res = update_node_by_batch(
#   driver=driver,
#   pk="conversation_id",
#   relation="Tweet",
#   properties=[
#     "topic","theme",
#     "sentiment",
#     "anger","anticipation","disgust","fear","joy",
#     "love","optimism","pessimism","sadness","surprise",
#     "trust","dominant_emotion",
#     "rhetorical_style",
#     "ordinal","quantity","percent","money","cardinal",
#     "date","time","event","fac","gpe",
#     "norp","loc","language","law","org",
#     "person","product","work_of_art"
#   ],
#   csv_file=TWEET_EXT_INPUT_FILE,
# )
# print(update_tweet_res)

update_user_res = update_node_by_batch(
  driver=driver,
  pk="username_lower",
  relation="User",
  properties=[
    "actor_type",
  ],
  csv_file=USER_EXT_INPUT_FILE,
)
print(update_user_res)

update_inactive_user_res = update_inactive_user(driver=driver)
print(update_inactive_user_res)