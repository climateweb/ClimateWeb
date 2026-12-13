"""
evaluate_topics.py - Calculate Topic Coherence and Diversity
Run locally on downloaded BERTopic output
"""

import pickle
import numpy as np
from pathlib import Path

# Install if needed: pip install gensim
from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora import Dictionary


def load_keywords(output_dir: Path) -> list:
    """Load topic keywords from keywords_for_coherence.txt"""
    keywords_file = output_dir / "intermediate" / "keywords_for_coherence.txt"
    
    topic_keywords = []
    with open(keywords_file, 'r', encoding='utf-8') as f:
        for line in f:
            words = line.strip().split()
            if words:
                # Remove duplicates while preserving order (bigrams cause duplicates)
                seen = set()
                unique_words = []
                for w in words:
                    if w not in seen:
                        seen.add(w)
                        unique_words.append(w)
                topic_keywords.append(unique_words[:10])  # Top 10 unique
    
    return topic_keywords


def load_documents(output_dir: Path) -> list:
    """Load original documents from pickle file"""
    abstracts_file = output_dir / "intermediate" / "abstracts.pickle"
    
    if abstracts_file.exists():
        with open(abstracts_file, 'rb') as f:
            docs = pickle.load(f)
        return docs
    return None


def calculate_topic_diversity(topic_keywords: list, top_n: int = 10) -> float:
    """
    Topic Diversity = Unique Words / Total Words
    Range: 0-1 (higher = more diverse)
    """
    all_words = []
    for keywords in topic_keywords:
        all_words.extend(keywords[:top_n])
    
    unique_words = set(all_words)
    total_words = len(all_words)
    
    return len(unique_words) / total_words if total_words > 0 else 0


def calculate_pairwise_diversity(topic_keywords: list, top_n: int = 10) -> float:
    """
    Average Jaccard diversity between all topic pairs
    Range: 0-1 (higher = more diverse)
    """
    topics = [set(kw[:top_n]) for kw in topic_keywords]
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


def calculate_coherence_cv(topic_keywords: list, documents: list = None, 
                           top_n: int = 10, sample_size: int = 50000) -> float:
    """
    C_V Coherence using NPMI and cosine similarity
    Range: 0-1 (higher = more coherent)
    """
    import random
    
    # Prepare topics
    topics = [kw[:top_n] for kw in topic_keywords]
    
    # Use documents or keywords as corpus
    if documents:
        # Sample for speed
        if len(documents) > sample_size:
            random.seed(42)
            documents = random.sample(documents, sample_size)
        texts = [doc.lower().split() for doc in documents if isinstance(doc, str)]
    else:
        # Use keywords themselves
        texts = topics
    
    print(f"  Building dictionary from {len(texts)} texts...")
    dictionary = Dictionary(texts)
    
    # Filter extremes for better coherence
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    
    # Get valid words in dictionary
    valid_words = set(dictionary.token2id.keys())
    print(f"  Dictionary has {len(valid_words)} valid words after filtering")
    
    # Filter topics to only include words in dictionary
    # Each topic must have at least 2 words for coherence calculation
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


def calculate_per_topic_coherence(topic_keywords: list, documents: list = None,
                                   top_n: int = 10, sample_size: int = 50000) -> tuple:
    """Get coherence score for each individual topic
    
    Returns: (per_topic_scores, valid_topic_indices)
    """
    import random
    
    topics = [kw[:top_n] for kw in topic_keywords]
    
    if documents:
        if len(documents) > sample_size:
            random.seed(42)
            documents = random.sample(documents, sample_size)
        texts = [doc.lower().split() for doc in documents if isinstance(doc, str)]
    else:
        texts = topics
    
    dictionary = Dictionary(texts)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    
    # Get valid words
    valid_words = set(dictionary.token2id.keys())
    
    # Filter topics and track indices
    filtered_topics = []
    valid_indices = []
    for i, topic in enumerate(topics):
        valid_topic_words = [w for w in topic if w in valid_words]
        if len(valid_topic_words) >= 2:
            filtered_topics.append(valid_topic_words)
            valid_indices.append(i)
    
    if len(filtered_topics) == 0:
        return [], []
    
    coherence_model = CoherenceModel(
        topics=filtered_topics,
        texts=texts,
        dictionary=dictionary,
        coherence='c_v',
        processes=4
    )
    
    return coherence_model.get_coherence_per_topic(), valid_indices


def main():
    # Your local path
    output_dir = Path("/path/to/climateweb/large_file/bertopic_run")
    
    print("=" * 70)
    print("TOPIC QUALITY EVALUATION")
    print("=" * 70)
    
    # Load keywords
    print("\n📥 Loading keywords...")
    topic_keywords = load_keywords(output_dir)
    print(f"   Loaded {len(topic_keywords)} topics")
    
    # Load documents (optional, for better coherence)
    print("\n📥 Loading documents...")
    documents = load_documents(output_dir)
    if documents:
        print(f"   Loaded {len(documents)} documents")
    else:
        print("   No documents found, using keywords only")
    
    # === DIVERSITY METRICS ===
    print("\n" + "=" * 70)
    print("DIVERSITY METRICS")
    print("=" * 70)
    
    td = calculate_topic_diversity(topic_keywords)
    print(f"\n📊 Topic Diversity (TD): {td:.4f}")
    print(f"   → {td*100:.1f}% unique words across all topics")
    print(f"   → {'Good' if td > 0.7 else 'Low'} (target: >0.7)")
    
    print("\n📊 Calculating pairwise diversity (may take a minute)...")
    pd = calculate_pairwise_diversity(topic_keywords)
    print(f"   Pairwise Diversity: {pd:.4f}")
    print(f"   → Topics are {pd*100:.1f}% different on average")
    print(f"   → {'Good' if pd > 0.8 else 'Some overlap'} (target: >0.8)")
    
    # === COHERENCE METRICS ===
    print("\n" + "=" * 70)
    print("COHERENCE METRICS")
    print("=" * 70)
    
    print("\n📊 Calculating C_V coherence (this takes a few minutes)...")
    try:
        cv = calculate_coherence_cv(topic_keywords, documents)
        print(f"\n   C_V Coherence: {cv:.4f}")
    
        if cv > 0.65:
            quality = "Excellent ✓"
        elif cv > 0.55:
            quality = "Good ✓"
        elif cv > 0.45:
            quality = "Fair"
        else:
            quality = "Poor"
        print(f"   → Quality: {quality}")
    except Exception as e:
        print(f"\n   ❌ Error calculating coherence: {e}")
        cv = None
        quality = "N/A"
    
    # === SUMMARY ===
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    cv_str = f"{cv:.4f}" if cv is not None else "N/A"
    cv_status = '✓' if cv is not None and cv > 0.55 else '⚠' if cv is not None else '?'
    
    print(f"""
    Total Topics:        {len(topic_keywords)}
    Topic Diversity:     {td:.4f} ({'✓' if td > 0.7 else '⚠'})
    Pairwise Diversity:  {pd:.4f} ({'✓' if pd > 0.8 else '⚠'})
    C_V Coherence:       {cv_str} ({cv_status})
    """)
    
    # Save results
    results = {
        'n_topics': len(topic_keywords),
        'topic_diversity': td,
        'pairwise_diversity': pd,
        'cv_coherence': cv
    }
    
    import json
    with open(output_dir / "evaluation_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    print(f"💾 Results saved to: {output_dir / 'evaluation_results.json'}")


if __name__ == "__main__":
    main()