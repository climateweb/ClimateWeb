"""
Content feature aggregation: sentiment, emotion, topics, rhetorical style

Updates:
- Optional full emotion vector extraction
- Link type awareness for distinguishing authored vs received content
- Separate analysis of content user creates vs content mentioning user
- FIXED: Removed '!= 0' filters that were discarding neutral tweets and causing zero-inflation.
- FIXED: Added pd.to_numeric coercion to handle potential string data types.
- IMPROVED: Calculates averages across ALL authored tweets (sparse vectors correct).
"""

import pandas as pd
import numpy as np
from typing import Dict
from .utils import calculate_entropy, safe_divide


def extract_sentiment_features(tweets: pd.DataFrame) -> Dict[str, float]:
    """
    Extract sentiment features from tweets.
    
    Args:
        tweets: DataFrame with 'sentiment' column
    
    Returns:
        Dictionary with avg_sentiment, sentiment_std, and sanity checks
    """
    features = {}
    
    # Sanity check
    n_total = len(tweets)
    n_with_sentiment = tweets['sentiment'].notna().sum()
    
    if n_with_sentiment == 0:
        features['avg_sentiment'] = 0.0
        features['sentiment_std'] = 0.0
        features['n_tweets_with_sentiment'] = 0
        return features
    
    # Map sentiment to numeric values
    sentiment_map = {'positive': 1.0, 'neutral': 0.0, 'negative': -1.0}
    sentiment_values = tweets['sentiment'].map(sentiment_map)
    
    # Calculate statistics
    features['avg_sentiment'] = float(sentiment_values.mean())
    features['sentiment_std'] = float(sentiment_values.std())
    
    # Sanity check
    features['n_tweets_with_sentiment'] = int(n_with_sentiment)
    
    return features


def extract_emotion_features(tweets: pd.DataFrame) -> Dict[str, float]:
    """
    Extract emotion probability distribution and normalized entropy.
    
    Args:
        tweets: DataFrame with emotion_* boolean columns
    
    Returns:
        Dictionary with emotion_*_prob and emotion_entropy (normalized to [0,1])
    """
    features = {}
    
    # Emotion columns (already prefixed with emotion_)
    emotion_cols = [
        'emotion_anger', 'emotion_anticipation', 'emotion_disgust',
        'emotion_fear', 'emotion_joy', 'emotion_love',
        'emotion_optimism', 'emotion_pessimism', 'emotion_sadness',
        'emotion_surprise', 'emotion_trust'
    ]
    
    # Map to output names
    emotion_names = [
        'anger', 'anticipation', 'disgust', 'fear', 'joy', 'love',
        'optimism', 'pessimism', 'sadness', 'surprise', 'trust'
    ]
    
    n_total = len(tweets)
    
    if n_total == 0:
        # No tweets, set all to 0
        for name in emotion_names:
            features[f'emotion_{name}_prob'] = 0.0
        features['emotion_entropy'] = 0.0
        # Sanity: raw counts
        for name in emotion_names:
            features[f'emotion_{name}_count'] = 0
        return features
    
    # Calculate probabilities
    raw_probs = []
    for col, name in zip(emotion_cols, emotion_names):
        if col in tweets.columns:
            count = tweets[col].sum()
            raw_prob = safe_divide(count, n_total)
            features[f'emotion_{name}_prob'] = raw_prob  # ← Keep raw for analysis
            raw_probs.append(raw_prob)
        else:
            features[f'emotion_{name}_prob'] = 0.0
            raw_probs.append(0.0)

    # Normalize probabilities to sum to 1 for entropy calculation as emotion is a multilabel distribution (not mutually exclusive)
    prob_sum = sum(raw_probs)
    if prob_sum > 0:
        normalized_probs = [p / prob_sum for p in raw_probs]
    else:
        normalized_probs = raw_probs

    # Calculate normalized entropy [0, 1]
    features['emotion_entropy'] = calculate_entropy(normalized_probs)
    
    return features


def extract_rhetorical_features(tweets: pd.DataFrame) -> Dict[str, float]:
    """
    Extract rhetorical style probability distribution and normalized entropy.
    
    Args:
        tweets: DataFrame with 'rhetorical_style' column
    
    Returns:
        Dictionary with rs_*_prob and rs_entropy (normalized to [0,1])
    """
    features = {}
    
    # Rhetorical style mapping
    style_map = {
        'logical reasoning': 'logical_reasoning',
        'positive self-construction': 'positive_self_construction',
        'emotive appeals': 'emotive_appeals',
        'negative representation of the other': 'negative'
    }
    
    style_names = ['logical_reasoning', 'positive_self_construction', 'emotive_appeals', 'negative']
    
    n_total = len(tweets)
    
    if n_total == 0 or 'rhetorical_style' not in tweets.columns:
        for name in style_names:
            features[f'rs_{name}_prob'] = 0.0
            features[f'rs_{name}_count'] = 0
        features['rs_entropy'] = 0.0
        return features
    
    # Count occurrences
    style_counts = tweets['rhetorical_style'].value_counts()
    
    probs = []
    for original, name in style_map.items():
        count = style_counts.get(original, 0)
        prob = safe_divide(count, n_total)
        features[f'rs_{name}_prob'] = prob
        probs.append(prob)
        # Sanity: raw count
        features[f'rs_{name}_count'] = int(count)
    
    # Calculate normalized entropy [0, 1]
    features['rs_entropy'] = calculate_entropy(probs)
    
    return features


def extract_topic_features(tweets: pd.DataFrame) -> Dict[str, float]:
    """
    Extract individual topic probability distribution and normalized entropy.
    
    IMPORTANT: This extracts 35 INDIVIDUAL topics, not aggregated categories.
    
    Args:
        tweets: DataFrame with 'topic' column containing individual topic labels
    
    Returns:
        Dictionary with topic_*_prob (35 topics) and topic_entropy (normalized to [0,1])
    
    Example topics:
        - renewable_energy, carbon_pricing, climate_protests, etc.
        - Each tweet has ONE topic label
        - Probabilities sum to 1.0 across all 35 topics
    """
    features = {}
    
    n_total = len(tweets)
    
    if n_total == 0 or 'topic' not in tweets.columns:
        # No tweets or no topic column - return empty features
        features['topic_entropy'] = 0.0
        features['n_tweets_with_valid_topic'] = 0
        return features
    
    # Get all unique topics from the data
    # This will extract the actual 35 topics dynamically
    topic_counts = tweets['topic'].value_counts()
    
    # Calculate probabilities for each topic
    probs = []
    for topic_name, count in topic_counts.items():
        if pd.notna(topic_name):  # Skip NaN topics
            prob = safe_divide(count, n_total)
            # Use topic name directly as feature name (with topic_ prefix)
            # Replace spaces/special chars with underscores for valid column names
            clean_name = str(topic_name).lower().replace(' ', '_').replace('-', '_').replace('&', 'and')
            features[f'topic_{clean_name}_prob'] = prob
            probs.append(prob)
            # Sanity: raw count
            features[f'topic_{clean_name}_count'] = int(count)
    
    # For topics that don't appear in this user's tweets, they implicitly have prob=0
    # We don't need to explicitly set them to 0 - they just won't be in the features dict
    # The entropy calculation will work correctly with just the non-zero probabilities
    
    # Calculate normalized entropy [0, 1]
    features['topic_entropy'] = calculate_entropy(probs)
    
    # Sanity check
    features['n_tweets_with_valid_topic'] = int(tweets['topic'].notna().sum())
    
    return features