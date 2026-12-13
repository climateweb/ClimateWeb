# Preprocessed Schema

## User (Dimension Table)

* We only use users who have at least tweeted or mentioned in a tweet once.
* File name: `users.parquet`

**PK:** `user_idx` · **FK:** none · **time_col:** none

| Column                  | Dtype           | Preprocessing                                                             |
|-------------------------|-----------------|---------------------------------------------------------------------------|
| `user_idx`              | string          | Identical to column `username`. Check there is no duplicates.             |
| `username`              | string          | No change needed. For later reference purpose. **not a feature**          |
| `verified`              | int 0/1         | Cast from object, fill nulls with 0                                       |
| `actor_type`            | categorical str | No change needed, fully populated                                         |
| `description_embedding` | float[384]      | Encode raw `description` with SentenceTransformer; null for ~63% of users |
| `missing_description`   | int 0/1         | Flag for null descriptions (for learnable mask strategy)                  |

---

## Tweet (Fact Table)

* File name: `tweets.parquet`
**PK:** `tweet_idx` · **FK:** `user_idx` → User · **time_col:** `created_at`

| Column                 | Dtype              | Preprocessing                                                            |
|------------------------|--------------------|--------------------------------------------------------------------------|
| `tweet_idx`            | string             | No change needed. Check there is no duplicates.                          |
| `conversation_id`      | string             | Identical to `tweet_idx`. For later reference purpose. **not a feature** |
| `user_idx`             | string             | Identical to original `username`                                         |
| `created_at`           | pd.Timestamp (UTC) | Parse from string; used as time_col only, **not a feature**              |
| `text_embedding`       | float[384]         | Encode raw `text` with SentenceTransformer                               |
| `like_count`           | float              | Fill nulls with 0.0                                                      |
| `retweet_count`        | float              | Fill nulls with 0.0                                                      |
| `quote_count`          | float              | Fill nulls with 0.0                                                      |
| ~~`reply_count`~~      | —                  | **Excluded** (label leakage for reply count task)                        |
| `sentiment`            | categorical str    | Fill nulls with "unknown"                                                |
| `dominant_emotion`     | categorical str    | Fill nulls with "unknown", so even it's false we can still use it        |
| `topic`                | categorical str    | Fill nulls with "unknown"                                                |
| `theme`                | categorical str    | Fill nulls with "unknown"                                                |
| `rhetorical_style`     | categorical str    | Fill nulls with "unknown"                                                |
| `label_type`           | categorical str    | Fill nulls with "unknown"                                                |
| `label_consequences`   | categorical str    | Fill nulls with "unknown"                                                |
| `emotion_anger`        | int 0/1            | Cast from bool                                                           |
| `emotion_anticipation` | int 0/1            | Cast from bool                                                           |
| `emotion_disgust`      | int 0/1            | Cast from bool                                                           |
| `emotion_fear`         | int 0/1            | Cast from bool                                                           |
| `emotion_joy`          | int 0/1            | Cast from bool                                                           |
| `emotion_love`         | int 0/1            | Cast from bool                                                           |
| `emotion_optimism`     | int 0/1            | Cast from bool                                                           |
| `emotion_pessimism`    | int 0/1            | Cast from bool                                                           |
| `emotion_sadness`      | int 0/1            | Cast from bool                                                           |
| `emotion_surprise`     | int 0/1            | Cast from bool                                                           |
| `emotion_trust`        | int 0/1            | Cast from bool                                                           |

---
## Reply (Fact Table for Regression Task)

* File name: `replies.parquet`
**PK:** `reply_idx` · **FK:** `tweet_idx` → Tweet · **time_col:** `created_at`

Extracted from Neo4j: `MATCH (r:Reply)-[:IN_RESPONSE_TO]->(t:Tweet)`

| Column       | Dtype              | Preprocessing                                                            |
|--------------|--------------------|--------------------------------------------------------------------------|
| `reply_idx`  | string             | No change needed. Check there is no duplicates.                          |
| `reply_id`   | string             | Identical to `reply_idx`. For later reference purpose. **not a feature** |
| `tweet_idx`  | string             | No change needed.                                                        |
| `created_at` | pd.Timestamp (UTC) | Parse from Neo4j DateTime; used as time_col only, **not a feature**      |

---

## mention_rel (bridge table for Link Prediction Task)

* File name: `mention_rel.parquet`
**PK:** `tweet_idx` · **FK:** `user_idx` → User · **time_col:** `created_at`

| Column       | Dtype              | Preprocessing                                                    |
|--------------|--------------------|------------------------------------------------------------------|
| `tweet_idx`  | str FK → Tweet     | From `link_type == "mentions"` rows, mapped via `tweetid_to_idx` |
| `user_idx`   | str FK → User      | Map mentioned `username`                                         |
| `created_at` | pd.Timestamp (UTC) | Copied from tweet's `created_at`                                 |

---
## Temporal Splits
* Train: 70%
* Val: 15%
* Test: 15%
* `val_timestamp`: Need to discuss!
* `test_timestamp`: Need to discuss!

---
## Last Check
* There is no missing values
* Randomly selected some users/tweets from the preprocessed tables and double check with the data in neo4j database.