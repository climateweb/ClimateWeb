#!/usr/bin/env python3
"""
Evaluation metrics for topic reduction

Matches the evaluation from outlier reduction for direct comparison.
Uses Gensim C_V coherence instead of NPMI.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Set
from collections import Counter

# Gensim for coherence (same as outlier reduction eval)
from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora import Dictionary


def compute_topic_diversity(topic_words: Dict[int, List[str]], top_n: int = 10) -> float:
    """
    Topic Diversity = Unique Words / Total Words
    Range: 0-1 (higher = more diverse)
    Same formula as outlier reduction evaluation
    """
    all_words = []
    for words in topic_words.values():
        all_words.extend(words[:top_n])
    
    if len(all_words) == 0:
        return 0.0
    
    unique_words = len(set(all_words))
    total_words = len(all_words)
    
    return unique_words / total_words


def compute_pairwise_diversity(topic_words: Dict[int, List[str]], top_n: int = 10) -> float:
    """
    Average Jaccard diversity between all topic pairs
    Range: 0-1 (higher = more diverse)
    Same formula as outlier reduction evaluation
    """
    topics = [set(words[:top_n]) for words in topic_words.values()]
    n_topics = len(topics)
    
    if n_topics < 2:
        return 1.0
    
    # For large number of topics, sample pairs
    if n_topics > 500:
        import random
        random.seed(42)
        # Sample 10000 pairs
        n_samples = min(10000, n_topics * (n_topics - 1) // 2)
        diversities = []
        for _ in range(n_samples):
            i, j = random.sample(range(n_topics), 2)
            intersection = len(topics[i] & topics[j])
            union = len(topics[i] | topics[j])
            jaccard = intersection / union if union > 0 else 0
            diversities.append(1 - jaccard)
        return np.mean(diversities)
    
    # For smaller topic counts, compute all pairs
    diversities = []
    for i in range(n_topics):
        for j in range(i + 1, n_topics):
            intersection = len(topics[i] & topics[j])
            union = len(topics[i] | topics[j])
            jaccard = intersection / union if union > 0 else 0
            diversities.append(1 - jaccard)
    
    return np.mean(diversities)


def compute_cv_coherence(
    topic_words: Dict[int, List[str]], 
    documents: List[str],
    top_n: int = 10,
    sample_size: int = 50000
) -> float:
    """
    C_V Coherence using NPMI and cosine similarity
    Range: 0-1 (higher = more coherent)
    Same formula as outlier reduction evaluation
    """
    import random
    
    # Prepare topics
    topics = [words[:top_n] for words in topic_words.values()]
    
    # Sample documents for speed
    if documents and len(documents) > sample_size:
        random.seed(42)
        documents = random.sample(documents, sample_size)
    
    # Tokenize documents
    texts = [doc.lower().split() for doc in documents if isinstance(doc, str)]
    
    if len(texts) == 0:
        # Fallback: use keywords themselves
        texts = topics
    
    print(f"  Building dictionary from {len(texts)} texts...")
    dictionary = Dictionary(texts)
    
    # Filter extremes for better coherence
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    
    # Get valid words in dictionary
    valid_words = set(dictionary.token2id.keys())
    print(f"  Dictionary has {len(valid_words)} valid words after filtering")
    
    # Filter topics to only include words in dictionary
    filtered_topics = []
    skipped = 0
    for topic in topics:
        valid_topic_words = [w for w in topic if w in valid_words]
        if len(valid_topic_words) >= 2:
            filtered_topics.append(valid_topic_words)
        else:
            skipped += 1
    
    if skipped > 0:
        print(f"  ⚠️ Skipped {skipped} topics with <2 valid words")
    
    print(f"  Calculating C_V coherence for {len(filtered_topics)} topics...")
    
    if len(filtered_topics) == 0:
        print("  ❌ No valid topics for coherence calculation!")
        return 0.0
    
    coherence_model = CoherenceModel(
        topics=filtered_topics,
        texts=texts,
        dictionary=dictionary,
        coherence='c_v',
        processes=4  # Parallel processing
    )
    
    return coherence_model.get_coherence()


# Keep old NPMI function for backward compatibility but don't use it
def compute_npmi_coherence(*args, **kwargs):
    """Deprecated: Use compute_cv_coherence instead"""
    raise NotImplementedError("Use compute_cv_coherence for consistency with outlier reduction")


def evaluate_topics(
    topic_model,
    documents: List[str],
    output_path: str = None
) -> Dict:
    """
    Complete evaluation of topic model
    Uses same metrics as outlier reduction for consistency
    
    Args:
        topic_model: BERTopic model
        documents: List of document texts
        output_path: Optional path to save results
        
    Returns:
        Dictionary with evaluation metrics
    """
    # Extract topic words
    topics = topic_model.get_topics()
    topic_words = {}
    
    for topic_id, words in topics.items():
        if topic_id != -1:
            topic_words[topic_id] = [word for word, score in words[:10]]
    
    # Compute metrics (same as outlier reduction)
    print("Computing Topic Diversity...")
    td = compute_topic_diversity(topic_words)
    
    print("Computing Pairwise Diversity...")
    pairwise_div = compute_pairwise_diversity(topic_words)
    
    print("Computing C_V Coherence (this may take a few minutes)...")
    try:
        cv = compute_cv_coherence(topic_words, documents)
    except Exception as e:
        print(f"  ❌ Error calculating coherence: {e}")
        cv = 0.0
    
    # Get topic info
    num_topics = len(topic_words)
    topic_info = topic_model.get_topic_info()
    
    # Average topic size
    avg_topic_size = topic_info[topic_info['Topic'] != -1]['Count'].mean()
    
    results = {
        "n_topics": num_topics,
        "topic_diversity": float(td),
        "pairwise_diversity": float(pairwise_div),
        "cv_coherence": float(cv),
        "avg_topic_size": float(avg_topic_size),
        "outliers": int(topic_info[topic_info['Topic'] == -1]['Count'].sum()) if -1 in topic_info['Topic'].values else 0,
    }
    
    # Print results
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(f"  Total Topics:        {num_topics}")
    print(f"  Topic Diversity:     {td:.4f} ({'✓' if td > 0.7 else '⚠'})")
    print(f"  Pairwise Diversity:  {pairwise_div:.4f} ({'✓' if pairwise_div > 0.8 else '⚠'})")
    print(f"  C_V Coherence:       {cv:.4f} ({'✓' if cv > 0.55 else '⚠'})")
    print(f"  Avg Topic Size:      {avg_topic_size:.0f}")
    print("="*70 + "\n")
    
    # Coherence quality assessment
    if cv > 0.65:
        quality = "Excellent ✓"
    elif cv > 0.55:
        quality = "Good ✓"
    elif cv > 0.45:
        quality = "Fair"
    else:
        quality = "Poor"
    print(f"  Quality Assessment: {quality}\n")
    
    # Save if path provided
    if output_path:
        import json
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"✓ Results saved to {output_path}")
    
    return results


def compare_models(
    results_before: Dict,
    results_after: Dict,
    output_path: str = None
) -> pd.DataFrame:
    """
    Compare evaluation results before and after reduction
    
    Args:
        results_before: Metrics before reduction
        results_after: Metrics after reduction
        output_path: Optional path to save comparison table
        
    Returns:
        DataFrame with comparison
    """
    comparison = pd.DataFrame({
        'Metric': list(results_before.keys()),
        'Before': list(results_before.values()),
        'After': list(results_after.values()),
    })
    
    # Compute change
    comparison['Change'] = comparison['After'] - comparison['Before']
    comparison['Change %'] = (comparison['Change'] / comparison['Before'] * 100).round(2)
    
    print("\n" + "="*80)
    print("COMPARISON: BEFORE vs AFTER REDUCTION")
    print("="*80)
    print(comparison.to_string(index=False))
    print("="*80 + "\n")
    
    if output_path:
        comparison.to_csv(output_path, index=False)
        print(f"✓ Comparison saved to {output_path}")
    
    return comparison


if __name__ == "__main__":
    import argparse
    from bertopic import BERTopic
    
    parser = argparse.ArgumentParser(description="Evaluate topic model")
    parser.add_argument("--model", required=True, help="Path to BERTopic model")
    parser.add_argument("--documents", required=True, help="Path to documents CSV")
    parser.add_argument("--text-column", default="text", help="Column name for text")
    parser.add_argument("--output", help="Output path for results JSON")
    
    args = parser.parse_args()
    
    # Load model
    print(f"Loading model from {args.model}...")
    model = BERTopic.load(args.model)
    
    # Load documents
    print(f"Loading documents from {args.documents}...")
    df = pd.read_csv(args.documents)
    documents = df[args.text_column].tolist()
    print(f"✓ Loaded {len(documents):,} documents")
    
    # Evaluate
    results = evaluate_topics(model, documents, args.output)
