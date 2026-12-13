# User Profile

for community analysis

## Quick start
1. Python & virtual env

Ensure Python 3.10+ is installed. Create and activate a virtual environment. (for mac/Linux)
```bash
python3 -m venv .venv_tp
source .venv_tp/bin/activate
pip install --upgrade pip
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Configure environment
Copy .env to .env.local (or edit directly) and provide your Neo4j credentials plus the LLM API key.
```bash
NEO4J_URI=neo4j://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=xxx
LLM_API_KEY=sk-xxx
others=xxx
```

4. Run the pipeline

Execute the orchestrated scripts in scripts/ to process each stage, and declare necessary arg.

## Directory
```bash
.
├── scripts/
│   ├── export_users.py            # all users (~910k)
│   ├── export_tweets.py           # tweets with authored/received users and linktype (deduplicated) (~2.4 million)
│   └── build_profiles.py          # Main pipeline
├── src/features/
│   ├── __init__.py
│   ├── content_features.py        # Sentiment, emotion, topic, rhetorical
│   ├── visual_features.py         # Image types and consequences
│   ├── engagement_features.py     # Likes, retweets, replies
│   └── utils.py                   # Entropy, safe_divide, etc.
├── notebooks/
│   ├── explore_raw.ipynb           # Preprocessing of tweets/users.parquet
│   └── init_validate_profile.ipynb
├── data/
│   ├── users.parquet               # Raw (Exported from Neo4j DB, ~901k users)
│   ├── tweets.parquet              # Raw (Exported from Neo4j DB, ~2.4 million users)
│   ├── users_proactive.parquet               # Input (~131k users)
│   └── tweets_proactive.parquet       # Input (~2.1 million tweets)
└── results/
    └── user_profile_proactive.parquet # remaining ~131k proactive users whos actor_type != active and have connected at least one clean tweets
```

## User profile schema

### Key Design Decisions

1. **Authored vs Received Separation**: Maintains semantic distinction between what users say (authored) vs how they're perceived (received)
2. **Prefix Convention**: All features clearly marked with `authored_` or `received_` prefix

### Profile types

#### **`user_profile_proactive.parquet`**

**Size**: 185 columns, ~15-20 MB for 212k users

**Structure**:
```
Identity (10 columns):
├── username                   # lowered
├── actor_type 
├── actor_* (7)                # One-hot coding for 7 actor types
└── verified                   # bool

Activity (7 columns):
├── n_authored_tweets          # Count of unique tweets authored user->[tweeted]-tweet, semantically be equal to n_tweeted_rel
├── n_mentions_tweets          # Count of unique tweets mentioned in user<-[mentions]-tweet
├── n_mentions_replied_tweets  # Count of unique tweets connected by user<-[mentions]-reply-[in_response_to]->tweet
├── n_tweeted_rel              # Count of interaction: user->[tweeted]-tweet; out-degree in fact and calculated in DB
├── n_mentions_tweet_rel       # Count of interaction: user<-[mentions]-tweet; in-degree
├── n_mentions_replied_rel     # Count of interaction: user<-[mentions]-reply-[in_response_to]->tweet; in-degree
└── visibility_ratio           # (n_mentions_tweet_rel + n_mentions_replied_rel) / (n_tweeted_rel + 1)

Authored Content (84 columns):
├── Sentiment (2)              
│   ├── authored_sentiment_avg      # Overall emotional tone, it distinguishes optimistic communities from pessimistic ones.
│   └── authored_sentiment_std      # Consistency of tone reflecting emotional stability
│
├── Emotion (11 emotions_prob + 1 entropy)
│   ├── authored_emotion_*_prob     # Fequency of such emotion occured in all authored tweets
│   └── authored_emotion_entropy    # Shannon entropy to measure the diversity of such feature H = -Σ p(topic_i) * log(p(topic_i))
│
├── Rhetorical Style (4 styles + 1 entropy)
│   ├── authored_rs_*_prob
│   └── authored_rs_entropy
│
├── Topic (36 topics + 1 entropy)
│   ├── authored_topic_*_prob
│   └── authored_topic_entropy
│
├── Visual Type (8 types + 1 entropy)
│   ├── authored_vt_*_prob
│   └── authored_vt_entropy
│
├── Visual Consequences (12 consequences + 1 entropy)
│   ├── authored_vc_*_prob
│   └── authored_vc_entropy
│
└── Engagement (6)
    ├── authored_avg_likes/retweets/replies
    └── authored_total_likes/retweets/replies

Received Content 
(84 columns, same logic to Authored Content but focus on mentioned/mentioned_replied tweets):
├── received_sentiment_avg
├── received_sentiment_std
├── received_emotion_*_prob (11)
├── received_emotion_entropy
├── received_rs_*_prob (4)
├── received_rs_entropy
├── received_topic_*_prob (36)
├── received_topic_entropy
├── received_vt_*_prob (8)
├── received_vt_entropy
├── received_vc_*_prob (12)
├── received_vc_entropy
└── received_avg/total_likes/retweets/replies (6)
```
