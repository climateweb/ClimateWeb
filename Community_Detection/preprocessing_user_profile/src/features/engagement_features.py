"""
Engagement feature aggregation: received engagement metrics

ENHANCED VERSION with:
- Link type awareness for distinguishing authored vs received engagement
- Separate analysis of engagement on user's content vs engagement on mentions
"""

import pandas as pd
import numpy as np
from typing import Dict
from .utils import safe_divide


def extract_engagement_features(tweets: pd.DataFrame) -> Dict[str, float]:
    """
    Extract engagement features from tweets.
    
    Calculates both aggregate (avg, total) and behavioral (engagement_ratio) metrics.
    
    Args:
        tweets: DataFrame with like_count, retweet_count, reply_count columns
    
    Returns:
        Dictionary with engagement metrics
    """
    features = {}
    
    n_total = len(tweets)
    
    if n_total == 0:
        # No tweets, set defaults
        features.update({
            'avg_likes': 0.0,
            'avg_retweets': 0.0,
            'avg_replies': 0.0,
            'total_likes': 0,
            'total_retweets': 0,
            'total_replies': 0,
            'engagement_ratio': 0.0,
        })
        return features
    
    # Calculate averages
    features['avg_likes'] = float(tweets['like_count'].mean()) if 'like_count' in tweets.columns else 0.0
    features['avg_retweets'] = float(tweets['retweet_count'].mean()) if 'retweet_count' in tweets.columns else 0.0
    features['avg_replies'] = float(tweets['reply_count'].mean()) if 'reply_count' in tweets.columns else 0.0
    
    # Calculate totals
    features['total_likes'] = int(tweets['like_count'].sum()) if 'like_count' in tweets.columns else 0
    features['total_retweets'] = int(tweets['retweet_count'].sum()) if 'retweet_count' in tweets.columns else 0
    features['total_replies'] = int(tweets['reply_count'].sum()) if 'reply_count' in tweets.columns else 0
    
    # Engagement ratio calculation
    # This requires link_type to distinguish between original tweets and replies
    if 'link_type' in tweets.columns:
        # Count original tweets (tweeted)
        n_original = (tweets['link_type'] == 'tweeted').sum()
        
        # Count replies sent (mentions_replied_to)
        n_replies_sent = (tweets['link_type'] == 'mentions_replied_to').sum()
        
        # Engagement ratio = replies / (original tweets + replies)
        # High ratio (>0.5) = Conversationalist
        # Low ratio (<0.2) = Broadcaster
        engagement_ratio = safe_divide(n_replies_sent, n_original + n_replies_sent)
        features['engagement_ratio'] = engagement_ratio
        
        # Sanity checks
        features['n_original_tweets'] = int(n_original)
        features['n_replies_sent'] = int(n_replies_sent)
    else:
        features['engagement_ratio'] = 0.0
        features['n_original_tweets'] = 0
        features['n_replies_sent'] = 0
    
    return features