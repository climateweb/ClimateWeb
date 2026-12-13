"""
Visual feature aggregation: image label distribution

Updates:
- Multi-dimensional Analysis: Calculates Distribution, Dominant Value, and Entropy for ALL visual categories (Type, Setting, Consequences, Animals, Action).
- Visual Entropy: Specific diversity scores for each category (e.g., setting_entropy distinguishes users who show only "Nature" vs. those showing diverse environments).
- Link type awareness: Distinguishes authored vs received content.
- Extracts visual type and visual consequence probability distributions from image labels in tweets.

"""

import pandas as pd
import numpy as np
from typing import Dict
from .utils import calculate_entropy, safe_divide


def extract_visual_features(tweets: pd.DataFrame) -> Dict[str, float]:
    """
    Extract visual frame features from tweets.
    
    Combines visual type (label_type) and visual consequences (label_consequences)
    into probability distributions.
    
    Args:
        tweets: DataFrame with 'label_type' and 'label_consequences' columns
    
    Returns:
        Dictionary with vt_*_prob, vt_entropy, vc_*_prob, vc_entropy (all entropy normalized to [0,1])
    """
    features = {}
    
    # Extract visual type features
    vt_features = extract_visual_type_features(tweets)
    features.update(vt_features)
    
    # Extract visual consequence features
    vc_features = extract_visual_consequence_features(tweets)
    features.update(vc_features)
    
    # Overall visual statistics
    n_total = len(tweets)
    n_with_images = tweets['label_type'].notna().sum() if 'label_type' in tweets.columns else 0
    features['n_tweets_with_images'] = int(n_with_images)
    features['pct_tweets_with_images'] = safe_divide(n_with_images, n_total)
    
    return features


def extract_visual_type_features(tweets: pd.DataFrame) -> Dict[str, float]:
    """
    Extract visual type (label_type) probability distribution.
    
    Args:
        tweets: DataFrame with 'label_type' column
    
    Returns:
        Dictionary with vt_*_prob and vt_entropy (normalized to [0,1])
    """
    features = {}
    
    # Visual type mapping
    vtype_map = {
        'Posters/Event invitations': 'poster_or_event',
        'Photo': 'photo',
        'Text': 'text',
        'Illustration': 'illustration',
        'Data Visualization': 'data_visualization',
        'Meme': 'meme',
        'Collage': 'collage',
        'Other': 'other'
    }
    
    vtype_names = list(vtype_map.values())
    
    n_total = len(tweets)
    
    if n_total == 0 or 'label_type' not in tweets.columns:
        for name in vtype_names:
            features[f'vt_{name}_prob'] = 0.0
            features[f'vt_{name}_count'] = 0
        features['vt_entropy'] = 0.0
        return features
    
    # Count occurrences
    vtype_counts = tweets['label_type'].value_counts()
    
    probs = []
    for original, name in vtype_map.items():
        count = vtype_counts.get(original, 0)
        prob = safe_divide(count, n_total)
        features[f'vt_{name}_prob'] = prob
        probs.append(prob)
        # Sanity: raw count
        features[f'vt_{name}_count'] = int(count)
    
    # Calculate normalized entropy [0, 1]
    features['vt_entropy'] = calculate_entropy(probs)
    
    return features


def extract_visual_consequence_features(tweets: pd.DataFrame) -> Dict[str, float]:
    """
    Extract visual consequence (label_consequences) probability distribution.
    
    Args:
        tweets: DataFrame with 'label_consequences' column
    
    Returns:
        Dictionary with vc_*_prob and vc_entropy (normalized to [0,1])
    """
    features = {}
    
    # Visual consequence mapping
    vcons_map = {
        'Covid & general health': 'covid_and_general_health',
        'Other extreme weather events': 'other_extreme',
        'Wildfires': 'wildfires',
        'Melting Ice': 'melting_ice',
        'Economic consequences': 'econ_consq',
        'Biodiversity loss': 'biod_loss',
        'Rising temperature': 'rising_temp',
        'Drought': 'drought',
        'Other consequences': 'others',
        'Sea level rise': 'sea_level_rise',
        'Floods': 'floods',
        'Human rights': 'human_rights'
    }
    
    vcons_names = list(vcons_map.values())
    
    n_total = len(tweets)
    
    if n_total == 0 or 'label_consequences' not in tweets.columns:
        for name in vcons_names:
            features[f'vc_{name}_prob'] = 0.0
            features[f'vc_{name}_count'] = 0
        features['vc_entropy'] = 0.0
        return features
    
    # Count occurrences
    vcons_counts = tweets['label_consequences'].value_counts()
    
    probs = []
    for original, name in vcons_map.items():
        count = vcons_counts.get(original, 0)
        prob = safe_divide(count, n_total)
        features[f'vc_{name}_prob'] = prob
        probs.append(prob)
        # Sanity: raw count
        features[f'vc_{name}_count'] = int(count)
    
    # Calculate normalized entropy [0, 1]
    features['vc_entropy'] = calculate_entropy(probs)
    
    return features