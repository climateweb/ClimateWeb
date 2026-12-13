"""
User Document Preprocessing Pipeline
=====================================

Loads, cleans, deduplicates, and scores Twitter/X user-document data for
downstream analysis.  The pipeline ingests six CSV files (users, tweets,
replies, and their relational mappings), filters to English content,
computes a weighted engagement-plus-recency score for every document, and
exports the subset of *active* users (those meeting a minimum activity
threshold) to CSV and Parquet.

Constants
---------
ALPHA_ENG : float
    Weight for the normalised engagement component of the score (default 0.6).
BETA_REC : float
    Weight for the normalised recency component of the score (default 0.4).
MIN_ACTIVITY_COUNT : int
    Minimum number of combined tweets + mentions + reply-mentions a user
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths to source data — change once here if the layout moves
# ---------------------------------------------------------------------------
_DATA_DIR = Path("./data")

_CSV_PATHS: dict[str, Path] = {
    "users": _DATA_DIR / "author_attributes_final.csv",
    "user_tweet_relation": _DATA_DIR / "author_mapping_final.csv",
    "tweet_mentions": _DATA_DIR / "formatted_mentions_final.csv",
    "tweets": _DATA_DIR / "tweet_attributes_final.csv",
    "replies": _DATA_DIR / "replies_final.csv",
    "reply_mentions": _DATA_DIR / "reply_user_relation.csv",
}


# ============================================================================
# Helper functions (stateless, easily testable)
# ============================================================================

def parse_verified_flag(value: object) -> bool | float:
    """Convert heterogeneous *verified* strings to a Python boolean.

    Parameters
    ----------
    value : object
        Raw cell value — may be "True", "verified", "False",
        NaN, or any other string variant.

    Returns
    -------
    bool | float
        True, False, or np.nan when the value is missing or
        unrecognisable.
    """
    if pd.isna(value):
        return np.nan
    normalised = str(value).strip().lower()
    if normalised in {"true", "verified"}:
        return True
    if normalised == "false":
        return False
    return np.nan


def clean_text(text: object) -> str:
    """Strip URLs, @-mentions, and excess whitespace from a text string.

    Parameters
    ----------
    text : object
        Raw tweet or description text.  Non-string values are coerced to
        an empty string.

    Returns
    -------
    str
        Cleaned text ready for tokenization or embedding.
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\.\S+", "", text)   # URLs
    text = re.sub(r"@\w+", "", text)                # @mentions
    text = re.sub(r"\s+", " ", text).strip()         # whitespace
    return text


def filter_english(df: pd.DataFrame) -> pd.DataFrame:
    """Return only rows whose ``language`` column equals ``'en'``.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe that must contain a language column.

    Returns
    -------
    pd.DataFrame
        Filtered copy of the input.
    """
    return df.loc[df["language"] == "en"].copy()


def deduplicate(
    df: pd.DataFrame,
    subset: str | list[str],
    sort_by: str | list[str] | None = None,
    ascending: bool | list[bool] = True,
    label: str = "DataFrame",
) -> pd.DataFrame:
    """Drop duplicate rows, keeping the first occurrence after an optional sort.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    subset : str or list[str]
        Column(s) that define uniqueness.
    sort_by : str, list[str], or None
        Column(s) to sort by *before* deduplication.  ``None`` skips sorting.
    ascending : bool or list[bool]
        Sort order(s), passed through to :meth:`DataFrame.sort_values`.
    label : str
        Human-readable name used in log messages.

    Returns
    -------
    pd.DataFrame
        Deduplicated DataFrame.
    """
    dupes_before = df.duplicated(subset=subset).sum()
    logger.info("%s — duplicates before removal: %d", label, dupes_before)

    if sort_by is not None:
        df = df.sort_values(by=sort_by, ascending=ascending)

    df = df.drop_duplicates(subset=subset, keep="first")

    dupes_after = df.duplicated(subset=subset).sum()
    logger.info("%s — duplicates after removal:  %d", label, dupes_after)
    return df


# ============================================================================
# Main pipeline class
# ============================================================================

class UserDocumentPipeline:
    """End-to-end preprocessing pipeline for user-document data.

    Parameters
    ----------
    output_name : str
        Base file name (without extension) for exported CSV / Parquet files.
    is_text_cleaned : bool, default False
        When ``True``, an additional ``text_clean`` / ``description_clean``
        column is generated with URLs, mentions, and extra whitespace
        stripped out.

    Attributes
    ----------
    users : pd.DataFrame | None
        Raw user records loaded from CSV (populated after :meth:`run`).
    tweets : pd.DataFrame | None
        Raw tweet records loaded from CSV.
    replies : pd.DataFrame | None
        Raw reply records loaded from CSV.
    """

    # Scoring weights
    ALPHA_ENG: ClassVar[float] = 0.6
    BETA_REC: ClassVar[float] = 0.4

    # Users with fewer combined documents are dropped
    MIN_ACTIVITY_COUNT: ClassVar[int] = 4

    def __init__(self, output_name: str, is_text_cleaned: bool, is_active_user: bool) -> None:
        self._output_name = output_name
        self._is_text_cleaned = is_text_cleaned
        self._is_active_user = is_active_user

        # Raw data (populated by _load_csv_files)
        self.users: pd.DataFrame | None = None
        self.tweets: pd.DataFrame | None = None
        self.replies: pd.DataFrame | None = None
        self.user_tweet_relation: pd.DataFrame | None = None
        self.tweet_mentions: pd.DataFrame | None = None
        self.reply_mentions: pd.DataFrame | None = None

        # Processed data (populated during the pipeline steps)
        self._users_clean: pd.DataFrame | None = None
        self._tweets_clean: pd.DataFrame | None = None
        self._replies_clean: pd.DataFrame | None = None
        self._user_tweet_rel_clean: pd.DataFrame | None = None
        self._tweet_mentions_clean: pd.DataFrame | None = None
        self._reply_mentions_clean: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # 1. Loading
    # ------------------------------------------------------------------

    def _load_csv_files(self) -> None:
        """Read the six source CSV files into raw DataFrames."""
        logger.info("Loading CSV files from %s", _DATA_DIR)

        self.users = pd.read_csv(
            _CSV_PATHS["users"],
            usecols=["username", "verified", "description"],
            dtype={"username": "string", "verified": "string", "description": "string"},
        )
        logger.info("Users loaded:              %d rows", len(self.users))

        self.user_tweet_relation = pd.read_csv(
            _CSV_PATHS["user_tweet_relation"],
            usecols=["tweet_id", "author_username"],
            dtype={"tweet_id": "string", "author_username": "string"},
        )
        logger.info("User-tweet relations loaded: %d rows", len(self.user_tweet_relation))

        self.tweet_mentions = pd.read_csv(
            _CSV_PATHS["tweet_mentions"],
            usecols=["conversation_id", "mention"],
            dtype={"conversation_id": "string", "mention": "string"},
        )
        logger.info("Tweet mentions loaded:     %d rows", len(self.tweet_mentions))

        self.tweets = pd.read_csv(
            _CSV_PATHS["tweets"],
            usecols=[
                "conversation_id", "created_at", "text", "like_count",
                "retweet_count", "quote_count", "reply_count", "language",
            ],
            dtype={
                "conversation_id": "string", "text": "string",
                "language": "string", "like_count": "Int64",
                "retweet_count": "Int64", "quote_count": "Int64",
                "reply_count": "Int64",
            },
            parse_dates=["created_at"],
        )
        logger.info("Tweets loaded:             %d rows", len(self.tweets))

        self.replies = pd.read_csv(
            _CSV_PATHS["replies"],
            usecols=["reply_id", "created_at", "reply_text", "language"],
            dtype={"reply_id": "string", "reply_text": "string", "language": "string"},
            parse_dates=["created_at"],
        )
        logger.info("Replies loaded:            %d rows", len(self.replies))

        self.reply_mentions = pd.read_csv(
            _CSV_PATHS["reply_mentions"],
            usecols=["reply_id", "mention_username"],
            dtype={"reply_id": "string", "mention_username": "string"},
        )
        logger.info("Reply mentions loaded:     %d rows", len(self.reply_mentions))

    # ------------------------------------------------------------------
    # 2. Normalisation helpers
    # ------------------------------------------------------------------

    def _add_lowercase_usernames(self) -> None:
        """Create a ``username_lower`` column on every table that carries a
        username, enabling case-insensitive joins throughout the pipeline."""
        logger.info("Adding lowercase username columns")
        self.users["username_lower"] = self.users["username"].str.lower()
        self.user_tweet_relation["username_lower"] = (
            self.user_tweet_relation["author_username"].str.lower()
        )
        self.tweet_mentions["username_lower"] = self.tweet_mentions["mention"].str.lower()
        self.reply_mentions["username_lower"] = (
            self.reply_mentions["mention_username"].str.lower()
        )

    # ------------------------------------------------------------------
    # 3. Per-entity cleaning & deduplication
    # ------------------------------------------------------------------

    def _process_users(self) -> None:
        """Clean the *verified* flag, deduplicate users, and optionally
        clean description text."""
        logger.info("Processing users")

        # Normalise the verified column to boolean
        self.users["verified"] = (
            self.users["verified"].apply(parse_verified_flag).astype("boolean")
        )

        # When duplicates exist, prefer verified users (True > False > NaN)
        self.users["_verified_sort"] = (
            self.users["verified"].map({True: 2, False: 1}).fillna(0)
        )
        self._users_clean = deduplicate(
            self.users,
            subset="username_lower",
            sort_by="_verified_sort",
            ascending=False,
            label="Users",
        )

        if self._is_text_cleaned:
            self._users_clean["description_clean"] = (
                self._users_clean["description"].apply(clean_text)
            )

    def _process_tweets(self) -> None:
        """Filter tweets to English and optionally clean the text body."""
        logger.info("Processing tweets")
        self._tweets_clean = filter_english(self.tweets)
        if self._is_text_cleaned:
            self._tweets_clean["text_clean"] = (
                self._tweets_clean["text"].apply(clean_text)
            )

    def _process_replies(self) -> None:
        """Deduplicate and filter replies, then stub engagement columns
        (reply-level engagement metrics are unavailable in the source data)."""
        logger.info("Processing replies")
        replies_deduped = deduplicate(
            self.replies,
            subset="reply_id",
            sort_by=["reply_id", "created_at"],
            ascending=[True, False],
            label="Replies",
        )
        replies_eng = filter_english(replies_deduped)

        if self._is_text_cleaned:
            replies_eng["text_clean"] = replies_eng["reply_text"].apply(clean_text)

        # Replies lack per-row engagement counters; default to zero
        for col in ("like_count", "retweet_count", "quote_count", "reply_count"):
            replies_eng[col] = 0

        self._replies_clean = replies_eng

    def _process_user_tweet_relation(self) -> None:
        """Deduplicate the user-tweet mapping."""
        logger.info("Processing user-tweet relations")
        self._user_tweet_rel_clean = deduplicate(
            self.user_tweet_relation,
            subset="tweet_id",
            label="User-tweet relations",
        )

    def _process_tweet_mentions(self) -> None:
        """Deduplicate tweet mentions (one mention per user per conversation)."""
        logger.info("Processing tweet mentions")
        self._tweet_mentions_clean = deduplicate(
            self.tweet_mentions,
            subset=["conversation_id", "username_lower"],
            label="Tweet mentions",
        )

    def _process_reply_mentions(self) -> None:
        """Deduplicate reply mentions (one mention per user per reply)."""
        logger.info("Processing reply mentions")
        self._reply_mentions_clean = deduplicate(
            self.reply_mentions,
            subset=["reply_id", "username_lower"],
            label="Reply mentions",
        )

    # ------------------------------------------------------------------
    # 4. Join & assemble the unified document table
    # ------------------------------------------------------------------

    def _build_tweet_documents(self) -> pd.DataFrame:
        """Join tweets with their authors and user metadata."""
        logger.info("Building tweet documents")
        return (
            self._tweets_clean
            .merge(self._user_tweet_rel_clean, left_on="conversation_id",
                   right_on="tweet_id", how="inner")
            .merge(self._users_clean, on="username_lower", how="left")
            .assign(type="tweet")
        )

    def _build_tweet_mention_documents(self) -> pd.DataFrame:
        """Join tweet mentions with tweet attributes and user metadata."""
        logger.info("Building tweet-mention documents")
        return (
            self._tweet_mentions_clean
            .merge(self._tweets_clean, on="conversation_id", how="inner")
            .merge(self._users_clean, on="username_lower", how="inner")
            .assign(type="tweet_mention")
            .rename(columns={"conversation_id": "tweet_id"})
        )

    def _build_reply_mention_documents(self) -> pd.DataFrame:
        """Join reply mentions with reply attributes and user metadata."""
        logger.info("Building reply-mention documents")
        return (
            self._reply_mentions_clean
            .merge(self._replies_clean, on="reply_id", how="inner")
            .merge(self._users_clean, on="username_lower", how="inner")
            .assign(type="reply_mention")
            .rename(columns={"reply_text": "text", "reply_id": "tweet_id"})
        )

    def _concatenate_documents(
        self,
        tweets_df: pd.DataFrame,
        tweet_mentions_df: pd.DataFrame,
        reply_mentions_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Stack the three document types into a single DataFrame, keeping
        only the columns needed for scoring and export."""
        logger.info("Concatenating document DataFrames")

        text_col = "text_clean" if self._is_text_cleaned else "text"
        desc_col = "description_clean" if self._is_text_cleaned else "description"

        keep_cols = [
            "username_lower", "verified", desc_col, text_col, "type",
            "tweet_id", "created_at", "like_count", "retweet_count",
            "quote_count", "reply_count",
        ]

        combined = pd.concat(
            [df[keep_cols] for df in (tweets_df, tweet_mentions_df, reply_mentions_df)],
            ignore_index=True,
        )
        logger.info("Combined document count: %d", len(combined))
        return combined

    # ------------------------------------------------------------------
    # 5. Scoring
    # ------------------------------------------------------------------

    def _compute_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add a composite *score* column that blends engagement and recency.

        The score is defined as::

            score = ALPHA_ENG * normalised_engagement
                  + BETA_REC  * normalised_recency

        where:
        * engagement = sum of like, retweet, quote, and reply counts
          (floored at 1), then log-transformed and min-max scaled to [0, 1].
        * recency = seconds since the earliest document, linearly scaled
          to [0, 1] so the newest document scores 1.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain ``like_count``, ``retweet_count``, ``quote_count``,
            ``reply_count``, and ``created_at`` columns.

        Returns
        -------
        pd.DataFrame
            Input DataFrame with an added ``score`` column (intermediate
            normalisation columns are dropped).
        """
        # --- Engagement component ---
        df["engagement"] = (
                df["like_count"] + df["retweet_count"]
                + df["quote_count"] + df["reply_count"]
        )
        df["engagement"] = df["engagement"].clip(lower=1)

        eng_norm = np.log1p(df["engagement"])
        max_eng = eng_norm.max() or 1.0
        eng_norm /= max_eng

        # --- Recency component ---
        delta_seconds = (df["created_at"] - df["created_at"].min()).dt.total_seconds()
        range_seconds = delta_seconds.max() or 1.0
        rec_norm = delta_seconds / range_seconds

        # --- Weighted combination ---
        df["score"] = self.ALPHA_ENG * eng_norm + self.BETA_REC * rec_norm
        return df

    # ------------------------------------------------------------------
    # 6. Filtering & export
    # ------------------------------------------------------------------

    def _filter_active_users(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep only users whose total document count meets
        :pyattr:`MIN_ACTIVITY_COUNT`, then sort chronologically per user.

        Parameters
        ----------
        df : pd.DataFrame
            Combined document table.

        Returns
        -------
        pd.DataFrame
            Subset of rows belonging to active users, sorted by
            ``(username_lower, created_at)``.
        """
        logger.info("Filtering to active users (min count = %d)", self.MIN_ACTIVITY_COUNT)

        counts = (
            df.groupby(["username_lower", "type"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
            .rename(columns={
                "tweet": "tweet_count",
                "tweet_mention": "tweet_mentions_count",
                "reply_mention": "reply_mentions_count",
            })
        )
        counts["count_sum"] = (
            counts["tweet_count"]
            + counts["tweet_mentions_count"]
            + counts["reply_mentions_count"]
        )

        df_with_counts = df.merge(
            counts[["username_lower", "count_sum"]],
            on="username_lower",
            how="inner",
        )
        df_active = (
            df_with_counts[df_with_counts["count_sum"] >= self.MIN_ACTIVITY_COUNT]
            .reset_index(drop=True)
        )

        logger.info("Rows after activity filter: %d", len(df_active))
        return (
            df_active
            .sort_values(["username_lower", "created_at"])
            .reset_index(drop=True)
        )

    def _export(self, df: pd.DataFrame) -> None:
        """Write the final DataFrame to both CSV and Parquet.

        Output file names are derived from :pyattr:`_output_name`.
        """
        csv_path = f"{self._output_name}.csv"
        parquet_path = f"{self._output_name}.parquet"

        df.to_csv(csv_path, index=False)
        df.to_parquet(parquet_path, index=False)
        logger.info("Exported %d rows → %s, %s", len(df), csv_path, parquet_path)

    # ------------------------------------------------------------------
    # 7. Orchestration
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Execute the full preprocessing pipeline end-to-end.

        Steps:
        1. Load the six source CSV files.
        2. Create lowercase username columns for case-insensitive joins.
        3. Clean and deduplicate each entity table independently.
        4. Join tables into three document types (tweet / tweet-mention /
           reply-mention) and concatenate them.
        5. Compute the engagement + recency score.
        6. Filter to active users and export.
        """
        # 1. Load
        self._load_csv_files()

        # 2. Normalise
        self._add_lowercase_usernames()

        # 3. Clean & deduplicate
        self._process_users()
        self._process_tweets()
        self._process_replies()
        self._process_user_tweet_relation()
        self._process_tweet_mentions()
        self._process_reply_mentions()

        # 4. Join & assemble
        tweets_df = self._build_tweet_documents()
        tweet_mentions_df = self._build_tweet_mention_documents()
        reply_mentions_df = self._build_reply_mention_documents()
        final_df = self._concatenate_documents(
            tweets_df, tweet_mentions_df, reply_mentions_df,
        )

        # 5. Score
        final_df = self._compute_score(final_df)

        # 6. Filter & export
        if self._is_active_user:
            active_df = self._filter_active_users(final_df)
            self._export(active_df)
        self._export(final_df)


# ============================================================================
# CLI entry point
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    )
    pipeline = UserDocumentPipeline(
        output_name="active_user_document_full_text",
        is_text_cleaned=False,
        is_active_user=True,
    )
    pipeline.run()