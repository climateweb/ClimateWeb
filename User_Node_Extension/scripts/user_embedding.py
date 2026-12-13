"""User Embedding Pipeline.

Generates a 384-dimensional embedding vector for each user by encoding their
tweets (and optionally their profile description) using the all-MiniLM-L6-v2
sentence transformer model. Tweets are selected up to a per-user cap, weighted
by engagement score, and combined with the user's description via adaptive
blending. The output is one vector per user, saved as both CSV and Parquet.

Input:  ./data/active_user_document.csv
Output: <file_name>.csv and <file_name>.parquet
"""

import logging
import pandas as pd
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import torch
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

_DATA_DIR = Path("./data")

_CSV_PATHS: dict[str, Path] = {
    "user_document": _DATA_DIR / "active_user_document.csv",
}

class RunEmbedding:
    """Builds per-user embedding vectors from tweet and profile data.

    For each user the pipeline:
        1. Selects up to ``MAX_TWEETS_PER_USER`` tweets ranked by engagement
         score, respecting per-type caps defined in ``MIN_CAPS``/``MAX_CAPS``.
        2. Encodes selected tweets with a sentence transformer and computes a
         score-weighted sum to produce a tweet vector.
        3. Optionally blends in the user's profile description with an adaptive
         weight that increases when fewer tweets are available.

    Attributes:
        MAX_TWEETS_PER_USER: Hard cap on tweets selected per user (default 100).
        EMBEDDING_MODEL: HuggingFace model identifier for the sentence transformer.
        EMBED_BATCH_SIZE: Batch size passed to ``SentenceTransformer.encode``.
        MIN_CAPS: Minimum tweet counts per type (reference thresholds).
        MAX_CAPS: Maximum tweet counts per type enforced during selection.
    """

    MAX_TWEETS_PER_USER = 100
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    EMBED_BATCH_SIZE = 64

    MIN_CAPS = {"tweet": 20, "tweet_mention": 5, "reply_mention": 0}
    MAX_CAPS = {"tweet": 70, "tweet_mention": 60, "reply_mention": 50}

    def __init__(self, output_file_name: str):
        self._output_file_name = _DATA_DIR / output_file_name
        self._input_file_name = _CSV_PATHS["user_document"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(RunEmbedding.EMBEDDING_MODEL, device=self.device)
        logging.info(f"Using device: {self.device}")

    def _select_top_tweets(self, df):
        """Select top tweets for a user based on engagement score."""
        if df.empty:
            return pd.DataFrame()

        # Sort tweets by score (higher engagement first)
        df = df.sort_values("score", ascending=False)

        selected = []
        counts = {t: 0 for t in RunEmbedding.MIN_CAPS.keys()}

        # Iterate through tweets, respecting caps and max total per user
        for _, row in df.iterrows():
            if len(selected) >= RunEmbedding.MAX_TWEETS_PER_USER:
                break
            t = row["type"]
            if t not in counts:
                continue
            if counts[t] >= RunEmbedding.MAX_CAPS[t]:
                continue
            selected.append(row.to_dict())
            counts[t] += 1

        return pd.DataFrame(selected)

    def _embed_user(self, user_id, df):
        """Compute a single 384-dim user embedding vector."""
        sel_df = self._select_top_tweets(df)

        if len(sel_df) == 0:
            return user_id, np.zeros(384), 0

        # Prepare tweet texts and weights
        texts = sel_df["text_clean"].tolist()
        weights = sel_df["score"].values
        if weights.sum() == 0:
            weights = np.ones(len(weights)) / len(weights)
        else:
            weights = weights / weights.sum()

        # --- Encode tweets ---
        embeddings = self.model.encode(
            texts,
            batch_size=RunEmbedding.EMBED_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        tweet_vec = np.sum(embeddings * weights[:, None], axis=0)

        # --- Add user description if available ---
        desc_series = df["description_clean"].dropna()
        if not desc_series.empty:
            desc_text = str(desc_series.iloc[0]).strip()
            desc_emb = self.model.encode(
                [desc_text],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False
            )[0]

            # Adaptive weighting: fewer tweets → more weight on description
            num_tweets = max(1, len(sel_df))
            desc_weight = min(0.5, 0.1 + (30 / (num_tweets + 30)))  # between 0.1–0.5
            tweet_weight = 1 - desc_weight

            user_vec = (tweet_vec * tweet_weight) + (desc_emb * desc_weight)
            return user_id, user_vec, len(sel_df)

        return user_id, tweet_vec, len(sel_df)

    def run(self):
        """Execute the full embedding pipeline.

        Loads the preprocessed tweet CSV, groups rows by user, computes an
        embedding for each user, and writes the results to both CSV and
        Parquet files.

        Raises:
            Logs an error and returns early if required columns are missing
            from the input file.
        """
        logging.info(f"Loading preprocessed data from {self._input_file_name}")
        df = pd.read_csv(self._input_file_name)

        # Validate required columns
        required_cols = ["username_lower", "text_clean", "score", "type"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            logging.error(f"Missing columns in parquet file: {missing}")
            return

        logging.info(f"Grouping by user ID")
        user_groups = list(df.groupby("username_lower"))
        logging.info(f"Total users to embed: {len(user_groups)}")

        user_ids_list, vectors_list, counts_list = [], [], []

        for user_id, sub_df in tqdm(user_groups, desc="Embedding users"):
            uid, vec, count = self._embed_user(user_id, sub_df)
            user_ids_list.append(uid)
            vectors_list.append(vec)
            counts_list.append(count)

        logging.info("All users embedded. Preparing final dataframe...")

        emb_df = pd.DataFrame(vectors_list, columns=[f"dim_{i}" for i in range(384)])
        emb_df.insert(0, "username_lower", user_ids_list)
        emb_df["tweet_count"] = counts_list

        logging.info(f"Saving embeddings to CSV: {self._output_file_name}.csv")
        emb_df.to_csv(f"{self._output_file_name}.csv", index=False)

        logging.info(f"Saving embeddings to Parquet: {self._output_file_name}.parquet")
        emb_df.to_parquet(f"{self._output_file_name}.parquet", index=False)

        logging.info("User embeddings saved successfully!")

if __name__ == "__main__":
    reb = RunEmbedding(output_file_name="user_embedding_with_description")
    reb.run()
