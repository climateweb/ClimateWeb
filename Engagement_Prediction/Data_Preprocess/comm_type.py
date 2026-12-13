import pandas as pd
from neo4j import GraphDatabase

from constant import *

pre_comm_type = pd.read_parquet(TWEETS_OUTPUT_FILE)
comm_id_map = pd.read_csv(COMM_ID_MAP_FILE, usecols=["username", "community_id"])
comm_type_id_map = pd.read_csv(COMM_TYPE_ID_MAP_FILE)
joined = pre_comm_type.merge(comm_id_map, on="username", how="left")
joined = joined.merge(comm_type_id_map, on="community_id", how="left")

joined.to_parquet(TWEETS_WITH_COMM_TYPE_FILE, index=False)
cluster_1 = joined[joined["cluster"] == 1]
cluster_2 = joined[joined["cluster"] == 2]
cluster_3 = joined[joined["cluster"] == 3]

cluster_1.to_parquet(OUTPUT_CLUSTER_1_FILE, index=False)
cluster_2.to_parquet(OUTPUT_CLUSTER_2_FILE, index=False)
cluster_3.to_parquet(OUTPUT_CLUSTER_3_FILE, index=False)