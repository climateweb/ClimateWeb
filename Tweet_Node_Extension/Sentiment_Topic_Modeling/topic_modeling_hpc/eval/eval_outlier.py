"""
evaluate_topics.py - Calculate Topic Coherence and Diversity
Run locally on downloaded BERTopic output
"""

import pickle
import numpy as np
from pathlib import Path
import pandas as pd
import logging
import sys

# Install if needed: pip install gensim
from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora import Dictionary

def setup_logger(base_dir: Path, log_name: str = "evaluation.log"):
    """Setup logger to write to both console and file"""
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    # File handler
    log_file = base_dir / log_name
    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('%(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

def gen_keywords_for_coherence(base_dir: Path, logger=None) -> list:
    topic_info_path = base_dir / "results/topic_info.csv"
    doc_topics_path = base_dir / "results/document_topics.csv"
    keywords_txt_path = base_dir / "results/keywords_for_coherence_from_csv.txt" 

    doc_df = pd.read_csv(doc_topics_path)
    # Use 'topic_after_reduction' column (after outlier reduction)
    # topics = doc_df["topic_after_reduction"].to_numpy()
    topics = doc_df["topic"].to_numpy()
    msg = f"topics shape: {topics.shape}, unique topics: {np.unique(topics)}"
    if logger:
        logger.info(msg)
    else:
        print(msg)

    ti = pd.read_csv(topic_info_path)

    def parse_representation(rep_str):
        return [w.strip() for w in str(rep_str).split(",") if w.strip()]

    rows = []
    for _, row in ti.sort_values("Topic").iterrows():
        tid = row["Topic"]
        if tid == -1:
            continue
        kws = parse_representation(row["Representation"])
        rows.append((tid, kws[:10]))

    # Ensure the parent directory exists
    keywords_txt_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(keywords_txt_path, "w", encoding="utf-8") as f:
        for _, kws in rows:
            f.write(" ".join(kws) + "\n")

    msg = f"Saved keywords_for_coherence to: {keywords_txt_path}"
    if logger:
        logger.info(msg)
    else:
        print(msg)

def load_keywords(base_dir: Path) -> list:
    """Load topic keywords from keywords_for_coherence.txt"""
    keywords_file = base_dir / "results/keywords_for_coherence_from_csv.txt"
    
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


def load_documents(base_dir: Path) -> list:
    """Load original documents from pickle file"""
    # abstracts_file No valid topics for coherence calculation!= base_dir / "abstracts.pickle"
    # abstracts_file = base_dir.parent.parent / "intermediate" / "abstracts.pickle"
    abstracts_file = base_dir.parent / "intermediate" / "abstracts.pickle"
    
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
                           top_n: int = 10, sample_size: int = 50000, logger=None) -> float:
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
        # if len(documents) > sample_size:
        #     random.seed(42)
        #     documents = random.sample(documents, sample_size)
        texts = [doc.lower().split() for doc in documents if isinstance(doc, str)]
    else:
        # Use keywords themselves
        texts = topics
    
    msg = f"  Building dictionary from {len(texts)} texts..."
    if logger:
        logger.info(msg)
    else:
        print(msg)
    dictionary = Dictionary(texts)
    
    # Filter extremes for better coherence
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    
    # Get valid words in dictionary
    valid_words = set(dictionary.token2id.keys())
    msg = f"  Dictionary has {len(valid_words)} valid words after filtering"
    if logger:
        logger.info(msg)
    else:
        print(msg)
    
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
        msg = f"  ⚠️ Skipped {skipped} topics with <2 valid words"
        if logger:
            logger.info(msg)
        else:
            print(msg)
    
    msg = f"  Calculating C_V coherence for {len(filtered_topics)} topics..."
    if logger:
        logger.info(msg)
    else:
        print(msg)
    
    if len(filtered_topics) == 0:
        msg = "  ❌ No valid topics for coherence calculation!"
        if logger:
            logger.info(msg)
        else:
            print(msg)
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
    experiment = "rm_ch"
    # base_dir = Path(f"/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/outlier_reduction/output_with_outlier_reduction_embeddings_{experiment}").expanduser()
    base_dir = Path(f"/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/rm_climate_ch").expanduser()
    logger = setup_logger(base_dir, f"{experiment}.log")
    
    logger.info("=" * 70)
    logger.info("TOPIC QUALITY EVALUATION")
    logger.info("=" * 70)
    
    # Extract keywords
    gen_keywords_for_coherence(base_dir, logger)

    # Load keywords
    logger.info("\n📥 Loading keywords...")
    topic_keywords = load_keywords(base_dir)
    logger.info(f"   Loaded {len(topic_keywords)} topics")
    
    # Load documents (optional, for better coherence)
    logger.info("\n📥 Loading documents...")
    documents = load_documents(base_dir)
    if documents:
        logger.info(f"   Loaded {len(documents)} documents")
    else:
        logger.info("   No documents found, using keywords only")
    
    # === DIVERSITY METRICS ===
    logger.info("\n" + "=" * 70)
    logger.info("DIVERSITY METRICS")
    logger.info("=" * 70)
    
    td = calculate_topic_diversity(topic_keywords)
    logger.info(f"\n📊 Topic Diversity (TD): {td:.4f}")
    logger.info(f"   → {td*100:.1f}% unique words across all topics")
    logger.info(f"   → {'Good' if td > 0.7 else 'Low'} (target: >0.7)")
    
    logger.info("\n📊 Calculating pairwise diversity (may take a minute)...")
    pd = calculate_pairwise_diversity(topic_keywords)
    logger.info(f"   Pairwise Diversity: {pd:.4f}")
    logger.info(f"   → Topics are {pd*100:.1f}% different on average")
    logger.info(f"   → {'Good' if pd > 0.8 else 'Some overlap'} (target: >0.8)")
    
    # === COHERENCE METRICS ===
    logger.info("\n" + "=" * 70)
    logger.info("COHERENCE METRICS")
    logger.info("=" * 70)
    
    logger.info("\n📊 Calculating C_V coherence (this takes a few minutes)...")
    try:
        # Use half of documents if available, otherwise use default
        cv = calculate_coherence_cv(topic_keywords, documents, sample_size=int(len(documents)/2), logger=logger)
        logger.info(f"\n   C_V Coherence: {cv:.4f}")
        
        if cv > 0.65:
            quality = "Excellent ✓"
        elif cv > 0.55:
            quality = "Good ✓"
        elif cv > 0.45:
            quality = "Fair"
        else:
            quality = "Poor"
        logger.info(f"   → Quality: {quality}")
    except Exception as e:
        logger.info(f"\n   ❌ Error calculating coherence: {e}")
        cv = None
        quality = "N/A"
    
    # === SUMMARY ===
    logger.info("\n" + "=" * 70)
    logger.info("SUMMARY")
    logger.info("=" * 70)
    
    cv_str = f"{cv:.4f}" if cv is not None else "N/A"
    cv_status = '✓' if cv is not None and cv > 0.55 else '⚠' if cv is not None else '?'
    
    logger.info(f"""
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
    with open(base_dir / "evaluation_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"💾 Results saved to: {base_dir / 'evaluation_results.json'}")


if __name__ == "__main__":
    main()