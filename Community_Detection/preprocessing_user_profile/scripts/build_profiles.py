"""
Build user profiles with flexible sampling and link_type awareness

Updates:
- Distinguishes between authored tweets (link_type='tweeted') and received mentions (link_type='mentions' or 'mentions_replied_to')
- Separate feature aggregation for content user creates vs content about user
- Aactivity metrics distinguishing unique tweets from relationship counts:
- Handles Reply mentions gracefully (they lack content fields, result in NaN)
- Focus on active contents, users_proactive.parquet and tweets_proactive.parquet
- Aggregates tweet-level features to user-level profiles
- Distinct profiles for authored content features and received content features (e.g., received_sentiment_avg)

Usage:
    python build_profiles.py --sample 1000   # Build 1k sample for testing
    python build_profiles.py                 # Build all active users (~131k Proactive users)

Output:
- user_profile_proactive.parquet: Complete profile with all received metrics (~180 features, ~131k users)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import argparse
import time
from tqdm import tqdm

# Import feature extraction modules
import sys
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from features.content_features import extract_sentiment_features, extract_emotion_features, extract_topic_features, extract_rhetorical_features
from features.visual_features import extract_visual_features
from features.engagement_features import extract_engagement_features
from features.utils import calculate_entropy, safe_divide

def load_data(data_dir: Path, sample_users: int = None, seed: int = 42):
    """
    Load user and tweet data, optionally sampling for testing.
    
    Args:
        data_dir: Path to data directory
        sample_users: Number of users to sample (None = all users)
        seed: Random seed for sampling
    
    Returns:
        Tuple of (df_users, df_tweets)
    """
    users_path = data_dir / 'users_proactive.parquet'
    tweets_path = data_dir / 'tweets_proactive.parquet'
    
    df_users = pd.read_parquet(users_path)
    df_tweets = pd.read_parquet(tweets_path)
    
    print(f"Loaded {len(df_users):,} users")
    print(f"Loaded {len(df_tweets):,} tweets")
    
    # Check if users.parquet has relationship counts
    if 'n_tweeted_rel' in df_users.columns and 'n_mentions_tweet_rel' in df_users.columns and 'n_mentions_replied_rel' in df_users.columns:
        print(f"✓ Relationship counts found in users.parquet")
    else:
        print("⚠️  Warning: n_tweeted_rel, n_mentions_tweet_rel, and n_mentions_replied_rel not found in users.parquet")
        print("   These should be calculated in export_users.py")
    
    if sample_users:
        print(f"\n⚠️  Sampling {sample_users:,} users for testing (seed={seed})")
        sampled_usernames = df_users['username'].sample(n=sample_users, random_state=seed)
        df_users = df_users[df_users['username'].isin(sampled_usernames)]
        df_tweets = df_tweets[df_tweets['username'].isin(sampled_usernames)]
        print(f"Sampled to {len(df_users):,} users, {len(df_tweets):,} tweets")
    
    return df_users, df_tweets


def calculate_activity_features(user_tweets: pd.DataFrame, user_info: dict) -> dict:
    """
    Calculate activity metrics distinguishing unique tweets from relationship counts.
    
    Args:
        user_tweets: All tweets for this user
        user_info: User metadata including pre-calculated relationship counts
    
    Returns:
        Dictionary with activity features
    """
    features = {}
    
    # Count unique tweets (from deduplicated tweet data)
    authored_tweets = user_tweets[user_tweets['link_type'] == 'tweeted']
    n_authored_tweets = authored_tweets['tweet_id'].nunique() if not authored_tweets.empty else 0
    
    mentions_tweets = user_tweets[user_tweets['link_type'] == 'mentions']
    mentions_replied_tweets = user_tweets[user_tweets['link_type'] == 'mentions_replied_to']
    
    n_mentioned_tweets = mentions_tweets['tweet_id'].nunique() if not mentions_tweets.empty else 0
    n_replied_tweets = mentions_replied_tweets['tweet_id'].nunique() if not mentions_replied_tweets.empty else 0
    
    # Get relationship counts from user_info (pre-calculated in export_users.py)
    # These were calculated BEFORE deduplication, so they reflect true interaction counts
    n_tweeted_rel = user_info.get('n_tweeted_rel', n_authored_tweets)  # Fallback to tweet count
    n_mentions_tweet_rel = user_info.get('n_mentions_tweet_rel', 0)
    n_mentions_replied_rel = user_info.get('n_mentions_replied_rel', 0)
    
    # Visibility ratio (smoothed by +1 to authored_rel)
    n_received_rel = n_mentions_tweet_rel + n_mentions_replied_rel
    visibility_ratio = safe_divide(n_received_rel, n_tweeted_rel + 1)
    
    features['n_authored_tweets'] = int(n_authored_tweets)
    features['n_mentioned_tweets'] = int(n_mentioned_tweets)
    features['n_mentions_replied_tweets'] = int(n_replied_tweets)
    
    features['n_tweeted_rel'] = int(n_tweeted_rel)
    features['n_mentions_tweet_rel'] = int(n_mentions_tweet_rel)
    features['n_mentions_replied_rel'] = int(n_mentions_replied_rel)
    features['visibility_ratio'] = visibility_ratio
    
    return features


def extract_content_features_block(tweets_df: pd.DataFrame, prefix: str) -> dict:
    """
    Extract all content features for a given tweet set (authored or received).
    
    Args:
        tweets_df: DataFrame of tweets
        prefix: Prefix for feature names ('authored' or 'received')
    
    Returns:
        Dictionary with all content features for this block
    """
    features = {}
    
    if tweets_df.empty:
        # Return minimal null values to keep schema consistent
        features[f'{prefix}_sentiment_avg'] = 0.0
        features[f'{prefix}_sentiment_std'] = 0.0
        features[f'{prefix}_emotion_entropy'] = 0.0
        features[f'{prefix}_rs_entropy'] = 0.0
        features[f'{prefix}_topic_entropy'] = 0.0
        features[f'{prefix}_vt_entropy'] = 0.0
        features[f'{prefix}_vc_entropy'] = 0.0
        return features
    
    # 1. Sentiment
    sent_features = extract_sentiment_features(tweets_df)
    features[f'{prefix}_sentiment_avg'] = sent_features.get('avg_sentiment', 0.0)
    features[f'{prefix}_sentiment_std'] = sent_features.get('sentiment_std', 0.0)
    
    # 2. Emotions (probabilities + entropy)
    emotion_features = extract_emotion_features(tweets_df)
    for key, value in emotion_features.items():
        if 'prob' in key or 'entropy' in key:
            features[f'{prefix}_{key}'] = value
    
    # 3. Rhetorical Style (probabilities + entropy)
    rhetorical_features = extract_rhetorical_features(tweets_df)
    for key, value in rhetorical_features.items():
        if 'prob' in key or 'entropy' in key:
            features[f'{prefix}_{key}'] = value
    
    # 4. Topics (35 individual topics + entropy)
    topic_features = extract_topic_features(tweets_df)
    for key, value in topic_features.items():
        if 'prob' in key or 'entropy' in key:
            features[f'{prefix}_{key}'] = value
    
    # 5. Visual Type (probabilities + entropy)
    visual_features = extract_visual_features(tweets_df)
    for key, value in visual_features.items():
        if 'prob' in key or 'entropy' in key:
            features[f'{prefix}_{key}'] = value
    
    # 6. Engagement metrics
    engagement_features = extract_engagement_features(tweets_df)
    for metric in ['avg_likes', 'avg_retweets', 'avg_replies', 'total_likes', 'total_retweets', 'total_replies']:
        features[f'{prefix}_{metric}'] = engagement_features.get(metric, 0.0)
    
    return features


def build_user_profile(username: str, user_tweets: pd.DataFrame, user_info: dict) -> dict:
    """
    Build complete user profile with all features.
    
    Args:
        username: User's username
        user_tweets: All tweets involving this user
        user_info: User metadata from users.parquet
    
    Returns:
        Dictionary with ~180 features
    """
    profile = {'username': username}
    
    # --- 1. Identity & Actor Type ---
    actor_type = user_info.get('actor_type', 'unknown')
    profile['actor_type'] = actor_type
    profile['verified'] = user_info.get('verified', False)
    
    # One-hot encoding for 7 actor types
    actor_cats = ['activist', 'citizen', 'journalist', 'ngo', 'organization', 'politician', 'scientist/academic']
    for cat in actor_cats:
        profile[f'actor_{cat}'] = 1 if str(actor_type).lower() == cat else 0
    
    # --- 2. Activity Metrics ---
    activity_features = calculate_activity_features(user_tweets, user_info)
    profile.update(activity_features)
    
    # --- 3. Authored Content Features ---
    authored_tweets = user_tweets[user_tweets['link_type'] == 'tweeted'] if not user_tweets.empty else pd.DataFrame()
    authored_features = extract_content_features_block(authored_tweets, 'authored')
    profile.update(authored_features)
    
    # --- 4. Received Content Features ---
    received_tweets = user_tweets[user_tweets['link_type'].isin(['mentions', 'mentions_replied_to'])] if not user_tweets.empty else pd.DataFrame()
    received_features = extract_content_features_block(received_tweets, 'received')
    profile.update(received_features)

    # --- 5. Handle any remaining null values ---
    for key, value in profile.items():
        if key == 'verified':
            if pd.isna(value):
                profile[key] = False
        elif isinstance(value, (int, float)) and pd.isna(value):
            profile[key] = 0.0
    
    return profile


def main():
    parser = argparse.ArgumentParser(description='Build user profiles from tweets')
    parser.add_argument('--sample', type=int, default=None, help='Sample N users for testing')
    parser.add_argument('--data-dir', type=str, default='data', help='Data directory')
    parser.add_argument('--output-dir', type=str, default='results', help='Output directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for sampling')
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Load data
    start_time = time.time()
    df_users, df_tweets = load_data(data_dir, sample_users=args.sample, seed=args.seed)
    
    print("\n" + "="*80)
    print("BUILDING USER PROFILES")
    print("="*80)
    
    # Create user info lookup (includes pre-calculated relationship counts)
    user_cols = ['actor_type', 'verified']
    if 'n_tweeted_rel' in df_users.columns and 'n_mentions_tweet_rel' in df_users.columns and 'n_mentions_replied_rel' in df_users.columns:
        user_cols.extend(['n_tweeted_rel', 'n_mentions_tweet_rel', 'n_mentions_replied_rel'])
        print("✓ Including pre-calculated relationship counts from users.parquet")
    else:
        print("⚠️  Warning: Relationship counts not found, will use fallback calculation")
    
    user_info_dict = df_users.set_index('username')[user_cols].to_dict('index')
    
    # Group tweets by user
    tweets_by_user = df_tweets.groupby('username')
    
    # Build profiles
    profiles = []
    
    for username, user_tweets in tqdm(tweets_by_user, desc="Processing users"):
        user_info = user_info_dict.get(username, {'actor_type': 'unknown', 'verified': False})
        
        # Build full profile with all features
        profile = build_user_profile(username, user_tweets, user_info)
        profiles.append(profile)
    
    # Convert to DataFrame
    df_profiles = pd.DataFrame(profiles)
    
    print(f"\n✓ Built {len(df_profiles):,} user profiles")
    print(f"  Total features: {len(df_profiles.columns)}")
    print(f"  Time: {time.time() - start_time:.1f}s")
    
    # Show feature count breakdown
    print(f"\n📊 Feature Breakdown:")
    print(f"  Identity: 10 (username, actor_type, verified, 7 one-hot)")
    print(f"  Activity: 7 (authored/mentioned/replied tweets + relationship counts + visibility)")
    
    # Count authored features
    authored_cols = [c for c in df_profiles.columns if c.startswith('authored_')]
    print(f"  Authored Content: {len(authored_cols)} features")
    
    # Count received features
    received_cols = [c for c in df_profiles.columns if c.startswith('received_')]
    print(f"  Received Content: {len(received_cols)} features")
    
    print(f"  TOTAL: {len(df_profiles.columns)} features")
    
    # Save profile
    print("\n" + "="*80)
    print("SAVING PROFILE")
    print("="*80)
    
    output_path = output_dir / 'user_profile_proactive.parquet'
    df_profiles.to_parquet(output_path, index=False, compression='snappy')
    
    print(f"✓ Saved profile: {output_path}")
    print(f"  Rows: {len(df_profiles):,}")
    print(f"  Columns: {len(df_profiles.columns)}")
    print(f"  Size: {output_path.stat().st_size / 1024**2:.1f} MB")
    
    # Show sample of topic columns to verify 35 topics
    topic_cols = [c for c in df_profiles.columns if 'topic_' in c and '_prob' in c]
    print(f"\n📋 Sample Topic Features ({len(topic_cols)} total):")
    for col in sorted(topic_cols)[:10]:  # Show first 10
        print(f"  - {col}")
    if len(topic_cols) > 10:
        print(f"  ... and {len(topic_cols) - 10} more")


if __name__ == '__main__':
    main()