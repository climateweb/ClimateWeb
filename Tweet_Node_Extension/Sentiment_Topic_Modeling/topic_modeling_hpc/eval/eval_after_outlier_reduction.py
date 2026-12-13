"""
evaluate_topics_after_outlier_reduction.py
Calculate Topic Coherence and Diversity for outlier reduction results
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
import ast

# Install if needed: pip install gensim
from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora import Dictionary


def load_keywords_from_csv(output_dir: Path) -> list:
    """Load topic keywords from topic_info.csv"""
    topic_info_file = output_dir / "topic_info.csv"
    
    if not topic_info_file.exists():
        raise FileNotFoundError(f"topic_info.csv not found in {output_dir}")
    
    df = pd.read_csv(topic_info_file)
    
    # Filter out the outlier topic (-1)
    df = df[df['Topic'] != -1]
    
    topic_keywords = []
    for _, row in df.iterrows():
        # Parse the Representation column (it's a string representation of a list)
        keywords_str = row['Representation']
        keywords = ast.literal_eval(keywords_str)
        topic_keywords.append(keywords[:10])  # Top 10 keywords
    
    return topic_keywords


def load_documents_from_csv(output_dir: Path, sample_size: int = 50000) -> list:
    """Load documents from document_topics.csv"""
    doc_file = output_dir / "document_topics.csv"
    
    if not doc_file.exists():
        print("  ⚠️ document_topics.csv not found, using keywords only")
        return None
    
    df = pd.read_csv(doc_file)
    
    # Sample for performance
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
    
    documents = df['text'].tolist()
    return documents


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


def main():
    # Path to outlier reduction output
    output_dir = Path("/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/output_with_outlier_reduction")
    
    print("=" * 70)
    print("TOPIC QUALITY EVALUATION - AFTER OUTLIER REDUCTION")
    print("=" * 70)
    
    # Load metadata
    metadata_file = output_dir / "metadata.json"
    if metadata_file.exists():
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        print(f"\n📊 Metadata:")
        print(f"   Total documents: {metadata['n_documents']:,}")
        print(f"   Outliers before: {metadata['outliers_before']:,}")
        print(f"   Outliers after: {metadata['outliers_after']:,}")
        print(f"   Outliers reduced: {metadata['outliers_reduced']:,}")
        print(f"   Reduction: {metadata['reduction_percentage']:.2f}%")
    
    # Load keywords
    print("\n📥 Loading keywords from topic_info.csv...")
    topic_keywords = load_keywords_from_csv(output_dir)
    print(f"   Loaded {len(topic_keywords)} topics (excluding outliers)")
    
    # Load documents (optional, for better coherence)
    print("\n📥 Loading documents from document_topics.csv...")
    documents = load_documents_from_csv(output_dir)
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
    
    output_file = output_dir / "evaluation_results_after.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"💾 Results saved to: {output_file}")
    
    # Compare with before results if available
    before_file = Path("/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/eval/topic_modeling/evaluation_results_before.json")
    if before_file.exists():
        with open(before_file, 'r') as f:
            before_results = json.load(f)
        
        print("\n" + "=" * 70)
        print("COMPARISON: BEFORE vs AFTER OUTLIER REDUCTION")
        print("=" * 70)
        
        def format_change(before_val, after_val, higher_is_better=True):
            if before_val is None or after_val is None:
                return "N/A"
            diff = after_val - before_val
            pct = (diff / before_val * 100) if before_val != 0 else 0
            arrow = "↑" if diff > 0 else "↓"
            if (higher_is_better and diff > 0) or (not higher_is_better and diff < 0):
                return f"{arrow} +{abs(pct):.1f}% (better)"
            elif diff == 0:
                return "→ 0% (same)"
            else:
                return f"{arrow} {pct:.1f}% (worse)"
        
        print(f"\nTopics:")
        print(f"  Before: {before_results['n_topics']}")
        print(f"  After:  {len(topic_keywords)}")
        print(f"  Change: {format_change(before_results['n_topics'], len(topic_keywords), higher_is_better=False)}")
        
        print(f"\nTopic Diversity:")
        print(f"  Before: {before_results['topic_diversity']:.4f}")
        print(f"  After:  {td:.4f}")
        print(f"  Change: {format_change(before_results['topic_diversity'], td)}")
        
        print(f"\nPairwise Diversity:")
        print(f"  Before: {before_results['pairwise_diversity']:.4f}")
        print(f"  After:  {pd:.4f}")
        print(f"  Change: {format_change(before_results['pairwise_diversity'], pd)}")
        
        if cv is not None and before_results.get('cv_coherence') is not None:
            print(f"\nC_V Coherence:")
            print(f"  Before: {before_results['cv_coherence']:.4f}")
            print(f"  After:  {cv:.4f}")
            print(f"  Change: {format_change(before_results['cv_coherence'], cv)}")


if __name__ == "__main__":
    main()
