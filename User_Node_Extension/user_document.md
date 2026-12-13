# User Document Schema

This document describes the structure of the final *long-format* dataset that combines:
- original tweets by users
- tweets that mention users
- replies that mention users

The table is designed to support flexible analysis in Python (Pandas), SQL, or BI tools.

---

## 1. Final Table: `user_document`

| Column           | Type       | Description                                                                                                                                                                                                 |
|------------------|------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `username`       | string     | The user associated with the row (tweet author or mentioned user).                                                                                                                                          |
| `username_lower` | string     | Lowercase version of the username (used for merging and deduplication).                                                                                                                                     |
| `verified`       | boolean    | Whether `username` is verified on Twitter. Values include: `True`, `False`, `NaN`.                                                                                                                          |
| `description`    | string     | User profile description.                                                                                                                                                                                   |
| `text`           | string     | Full text of the tweet or reply.                                                                                                                                                                            |
| `type`           | category   | Type of user interaction: <br>• `tweet` – user authored the tweet <br>• `tweet_mention` – user was mentioned in a tweet <br>• `reply_mention` – user was mentioned in a reply tweet                          |
| `tweet_id`       | string/int | Unique tweet or reply ID (`conversation_id` for tweets, `reply_id` for replies).                                                                                                                            |
| `created_at`     | datetime   | Timestamp of tweet or reply creation.                                                                                                                                                                       |
| `language`       | string     | Language code of the tweet (e.g. `en`, `de`, `fr`).                                                                                                                                                        |

---

## 2. Source Tables and How They Map

| File | Key Columns Used                                    | Purpose |
|------|-----------------------------------------------------|---------|
| `author_attributes_final.csv` | `username`, `verified`, `description`               | Provides user info. |
| `author_mapping_final.csv` | `tweet_id`, `username`                              | Maps tweets to authors. |
| `tweet_attributes_final.csv` | `conversation_id`, `text`, `created_at`, `language` | Base tweet metadata. |
| `formatted_mentions_final.csv` | `conversation_id`, `mention`                        | Users mentioned in tweets. |
| `replies_final.csv` | `reply_id`, `reply_text`, `created_at`, `language`  | Metadata for replies. |
| `reply_user_relation.csv` | `reply_id`, `mention_username`                      | Users mentioned in replies. |

---

## 3. How Each Row Type Is Constructed

### 3.1 `tweet`
> A user authored a tweet.

Data sources:
* `tweet_attributes_final.csv`
* `author_mapping_final.csv`
* `author_attributes_final.csv` (to attach user info)

### 3.2 `tweet_mention`
> A user was mentioned in someone else’s tweet.

Data sources:
* `tweet_attributes_final.csv`
* `formatted_mentions_final.csv`
* `author_attributes_final.csv` (to attach info for *mentioned* users)

### 3.3 `reply_mention`
> A user was mentioned in a reply tweet.

Data sources:
* `replies_final.csv`
* `reply_user_relation.csv`
* `author_attributes_final.csv`

---

# Data Splitting Overview

This section explains how the finalized dataframe (`final_df`) is split into two datasets based on user interaction volume.

---

## 4. Interaction Counts per User

A grouped summary dataframe `counts` is created with:

| username | tweet_count | tweet_mentions_count | reply_mentions_count | count_sum |
|----------|-------------|----------------------|----------------------|-----------|

Where:
`count_sum = tweet_count + tweet_mentions_count + reply_mentions_count`


Example:

| username | tweet_count | tweet_mentions_count | reply_mentions_count | count_sum |
|----------|-------------|----------------------|----------------------|-----------|
| userA    | 5           | 2                    | 1                    | 8         |
| userB    | 1           | 0                    | 1                    | 2         |

`count_sum` is then merged back into `final_df`.

---

## 5. Splitting Rule

Users are divided into two groups based on total activity:

| Group              | Condition | Meaning |
|--------------------|-----------|---------|
| **inactive users** | `count_sum < 4` | Fewer than 4 total interactions |
| **active users**   | `count_sum >= 4` | 4 or more interactions |

---

# Exported Files

| File                             | Format | Row Counts | Size    |
|----------------------------------|--------|------------|---------|
| `user_document.csv`              | CSV | 9,548,950  | 3.31 GB |
| `user_document.parquet`          | Parquet | 9,548,950  | 1.25 GB |
| `active_user_document.csv`       | CSV | 8,589,706  | 3.07 GB |
| `active_user_document.parquet`   | Parquet | 8,589,706  | 1.07 GB |
| `inactive_user_document.csv`     | CSV | 959,244    | 0.28 GB |
| `inactive_user_document.parquet` | Parquet | 959,244  | 0.17 GB |

