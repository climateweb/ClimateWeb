"""
Export Twitter/X interaction data as a weighted, undirected edge list for GNN training.

The module reads user–tweet and reply relationships from CSV files,
derives five edge types that capture different interaction patterns
(mentions, co-mentions, reply-to-tweet, etc.),
and exports the aggregated edge list as both CSV and Parquet.
"""

import logging
import pandas as pd
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

_DATA_DIR = Path("./data")
_CSV_PATHS: dict[str, Path] = {
    "user_document": _DATA_DIR / "active_user_document.csv",
    "tweet_reply": _DATA_DIR / "tweet_reply_relation_clean.csv",
}


class ExportForGnn:
    """Build a weighted, undirected edge list from Twitter interaction data.

    The pipeline loads user-document and tweet-reply CSVs, extracts five
    directed edge types between users, combines and deduplicates them into
    undirected edges with summed weights, and writes the result to disk.

    Parameters
    ----------
    output_file_name : str
        Base name (without extension) for the output CSV and Parquet files.
    """
    def __init__(self, output_file_name):
        self._output_file_name = output_file_name

        self._user_tweet = None  # username_lower, tweet_id
        self._tweet_mention = None # username_lower, tweet_id
        self._reply_mention = None # username_lower, tweet_id
        self._reply_tweet = None  # tweet_id, reply_id

        self._edges_all = []

    def _load_data(self):
        logging.info("Start loading data")
        _user_doc = pd.read_csv(
            _CSV_PATHS["user_document"],
            usecols=["username_lower", "type", "tweet_id"],
            dtype={"username_lower": "string", "type": "string", "tweet_id": "string"},
            # nrows=1000
        )
        logging.info(f"User Document count: {len(_user_doc)}")

        self._reply_tweet = pd.read_csv(
            _CSV_PATHS["tweet_reply"],
            usecols=["reply_id", "tweet_id"],
            dtype={"reply_id": "string", "tweet_id": "string"},
            # nrows=1000
        )
        logging.info(f"Tweet reply count: {len(self._reply_tweet)}")

        self._user_tweet = _user_doc[_user_doc['type'] == 'tweet'][
            ['username_lower', 'tweet_id']]
        logging.info(f"User Tweet count: {len(self._user_tweet)}")

        self._tweet_mention = _user_doc[_user_doc['type'] == 'tweet_mention'][
            ['username_lower', 'tweet_id']]
        logging.info(f"Tweet mention count: {len(self._tweet_mention)}")

        self._reply_mention = _user_doc[_user_doc['type'] == 'reply_mention'][
            ['username_lower', 'tweet_id']]
        self._reply_mention.rename(columns={'tweet_id': 'reply_id'}, inplace=True)
        logging.info(f"Reply mention count: {len(self._reply_mention)}")


    def _get_edges(self):
        """Derive five edge types from the loaded interaction data.

        Edge types
        ----------
        e1 – tweet_mention
            (u1)-[:TWEETED]->(Tweet)-[:MENTIONS]->(u2)
        e2 – reply_mentions_pair
            (u1)<-[:MENTIONS]-(Reply)-[:MENTIONS]->(u2)
            Pairwise edges between all users co-mentioned in the same reply.
        e3 – tweet_mentions_pair
            (u1)<-[:MENTIONS]-(Tweet)-[:MENTIONS]->(u2)
            Pairwise edges between all users co-mentioned in the same tweet.
        e4 – reply_mentions_response_tweet
            (u1)<-[:MENTIONS]-(Reply)-[:IN_RESPONSE_TO]->(Tweet)<-[:TWEETED]-(u2)
        e5 – reply_response_tweet_mentions
            (u1)<-[:MENTIONS]-(Reply)-[:IN_RESPONSE_TO]->(Tweet)-[:MENTIONS]->(u2)
        """
        logging.info("Start getting edges")
        # =========================
        # Edge Type 1:
        # (u1)-[:TWEETED]->(Tweet)-[:MENTIONS]->(u2)
        # =========================
        logging.info("Start processing e1: (u1)-[:TWEETED]->(Tweet)-[:MENTIONS]->(u2)")
        e1 = (
            self._user_tweet.rename(columns={'username_lower': 'u1'})
            .merge(self._tweet_mention.rename(columns={'username_lower': 'u2'}), on='tweet_id')
        )
        e1 = e1[['u1', 'u2']].copy()
        e1['type'] = 'tweet_mention'
        self._edges_all.append(e1)
        logging.info(f"Extracted e1 count: {len(e1)}")

        # =========================
        # Edge Type 2:
        # (u1)<-[:MENTIONS]-(Reply)-[:MENTIONS]->(u2)
        # =========================
        logging.info("Start processing e2: (u1)<-[:MENTIONS]-(Reply)-[:MENTIONS]->(u2)")
        # replies that mention multiple users: pairwise all mentioned users
        r_mentions = self._reply_mention.groupby('reply_id')['username_lower'].apply(list).reset_index()
        pairs = []
        for _, row in r_mentions.iterrows():
            mentions = row['username_lower']
            for i in range(len(mentions)):
                for j in range(i + 1, len(mentions)):
                    pairs.append((mentions[i], mentions[j], 'reply_mentions_pair'))
        e2 = pd.DataFrame(pairs, columns=['u1', 'u2', 'type'])
        self._edges_all.append(e2)
        logging.info(f"Extracted e2 count: {len(e2)}")

        # =========================
        # Edge Type 3:
        # (u1)<-[:MENTIONS]-(Tweet)-[:MENTIONS]->(u2)
        # =========================
        logging.info("Start processing e3: (u1)<-[:MENTIONS]-(Tweet)-[:MENTIONS]->(u2)")
        t_mentions = self._tweet_mention.groupby('tweet_id')['username_lower'].apply(list).reset_index()
        pairs = []
        for _, row in t_mentions.iterrows():
            mentions = row['username_lower']
            for i in range(len(mentions)):
                for j in range(i + 1, len(mentions)):
                    pairs.append((mentions[i], mentions[j], 'tweet_mentions_pair'))
        e3 = pd.DataFrame(pairs, columns=['u1', 'u2', 'type'])
        self._edges_all.append(e3)
        logging.info(f"Extracted e3 count: {len(e3)}")

        # =========================
        # Edge Type 4:
        # (u1)<-[:MENTIONS]-(Reply)-[:IN_RESPONSE_TO]->(Tweet)<-[:TWEETED]-(u2)
        # =========================
        # Rename columns before merge to avoid confusion
        logging.info("Start processing e4: (u1)<-[:MENTIONS]-(Reply)-[:IN_RESPONSE_TO]->(Tweet)<-[:TWEETED]-(u2)")
        reply_mention_renamed_e4 = self._reply_mention.rename(columns={'username_lower': 'u1'})
        user_tweet_renamed = self._user_tweet.rename(columns={'username_lower': 'u2'})

        # Step-by-step merge
        e4 = (
            self._reply_tweet
            .merge(reply_mention_renamed_e4, on='reply_id', how='inner')  # adds u1
            .merge(user_tweet_renamed, on='tweet_id', how='inner')  # adds u2
        )

        # Select and annotate
        e4 = e4[['u1', 'u2']].copy()
        e4['type'] = 'reply_mentions_response_tweet'
        self._edges_all.append(e4)
        logging.info(f"Extracted e4 count: {len(e4)}")

        # =========================
        # Edge Type 5:
        # (u1)<-[:MENTIONS]-(Reply)-[:IN_RESPONSE_TO]->(Tweet)-[:MENTIONS]->(u2)
        # =========================
        logging.info("Start processing e5: (u1)<-[:MENTIONS]-(Reply)-[:IN_RESPONSE_TO]->(Tweet)-[:MENTIONS]->(u2)")
        # Rename columns before merge to avoid confusion
        reply_mention_renamed_e5 = self._reply_mention.rename(columns={'username_lower': 'u1'})
        tweet_mention_renamed = self._tweet_mention.rename(columns={'username_lower': 'u2'})

        # Step-by-step merge
        e5 = (
            self._reply_tweet
            .merge(reply_mention_renamed_e5, on='reply_id', how='inner')  # add u1 from reply mentions
            .merge(tweet_mention_renamed, on='tweet_id', how='inner')  # add u2 from tweet mentions
        )

        # Select the user pairs and annotate the edge type
        e5 = e5[['u1', 'u2']].copy()
        e5['type'] = 'reply_response_tweet_mentions'
        self._edges_all.append(e5)
        logging.info(f"Extracted e5 count: {len(e5)}")

    def _combine_edges(self) -> pd.DataFrame:
        """Concatenate all edge types, drop self-loops and NaNs, and add unit weights."""
        logging.info("Start combining edges")
        edges = pd.concat(self._edges_all, ignore_index=True)
        edges.dropna(subset=['u1', 'u2'], inplace=True)
        edges = edges[edges['u1'] != edges['u2']]
        edges['weight'] = 1
        logging.info(f"Combined edges count: {len(edges)}")
        return edges

    def _aggregate_edges(self, edges: pd.DataFrame) -> pd.DataFrame:
        """Collapse directed edges into undirected pairs with summed weights."""
        logging.info("Start aggregating edges")
        edges[['node1', 'node2']] = edges.apply(lambda r: sorted([r['u1'], r['u2']]), axis=1, result_type='expand')
        edges_undirected = edges.groupby(['node1', 'node2']).agg({'weight': 'sum'}).reset_index()
        edges_undirected.rename(columns={'node1': 'src', 'node2': 'dst'}, inplace=True)
        logging.info(f"Aggregated edges count: {len(edges_undirected)}")
        return edges_undirected

    def _export_edges(self, edges_undirected: pd.DataFrame):
        """Write the aggregated edge list to CSV and Parquet files."""
        logging.info(f"Start exporting edges to file: {self._output_file_name}")
        edges_undirected.to_csv(f"{self._output_file_name}.csv", index=False)
        edges_undirected.to_parquet(f"{self._output_file_name}.parquet", index=False)
        logging.info(f"Finished exporting edges to file: {self._output_file_name}")

    def run(self):
        """Execute the full pipeline: load → extract edges → combine → aggregate → export."""
        self._load_data()
        self._get_edges()
        edges = self._combine_edges()
        df = self._aggregate_edges(edges)
        self._export_edges(df)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    efg = ExportForGnn(output_file_name="edges")
    efg.run()