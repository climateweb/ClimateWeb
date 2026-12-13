"""
Feature extraction package for user profiling.

Provides modular feature extractors for:
- Content: sentiment, emotion, topic, rhetorical style
- Visual: image types and consequences
- Engagement: likes, retweets, replies, behavioral metrics
- Utils: entropy, safe division, normalization
"""

from .content_features import (
    extract_sentiment_features,
    extract_emotion_features,
    extract_topic_features,
    extract_rhetorical_features
)

from .visual_features import (
    extract_visual_features,
    extract_visual_type_features,
    extract_visual_consequence_features
)

from .engagement_features import extract_engagement_features

from .utils import (
    calculate_entropy,
    safe_divide,
    normalize_probabilities,
    calculate_profile_completeness
)

__all__ = [
    # Content features
    'extract_sentiment_features',
    'extract_emotion_features',
    'extract_topic_features',
    'extract_rhetorical_features',
    # Visual features
    'extract_visual_features',
    'extract_visual_type_features',
    'extract_visual_consequence_features',
    # Engagement features
    'extract_engagement_features',
    # Utilities
    'calculate_entropy',
    'safe_divide',
    'normalize_probabilities',
    'calculate_profile_completeness',
]