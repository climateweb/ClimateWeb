#!/usr/bin/env python3
"""
BERTopic Outlier Reduction from Checkpoints
============================================
Load existing BERTopic model and apply outlier reduction strategies.
Does NOT require re-training the model or re-computing embeddings/UMAP/HDBSCAN.

Usage:
    python outlier_reduction_only.py --model-dir ./model/bertopic_model \
                                      --intermediate-dir ./intermediate \
                                      --output-dir ./output_with_outlier_reduction \
                                      --ctfidf-threshold 0.2 \
                                      --embedding-threshold 0.8
"""

import argparse
import logging
import pickle
import json
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

from bertopic import BERTopic


def setup_logging(output_dir: Path) -> logging.Logger:
    """Setup logging to both file and console."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"outlier_reduction_{timestamp}.log"
    
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    logger.info(f"📝 Log file: {log_file}")
    
    return logger


def calculate_coherence(topic_model: BERTopic, abstracts: list, sample_size: int = 50000, top_n: int = 10) -> float:
    """Calculate CV coherence score.
    
    Args:
        topic_model: BERTopic model
        abstracts: List of documents
        sample_size: Not used (kept for API compatibility)
        top_n: Number of top words per topic (default: 10)
    
    Returns:
        CV coherence score (0-1, higher is better) or None if calculation fails
    """
    try:
        from gensim.models.coherencemodel import CoherenceModel
        from gensim.corpora import Dictionary
        
        # Get topics
        topics = topic_model.get_topics()
        if -1 in topics:
            topics.pop(-1)
        
        # Get top words per topic
        topic_words = []
        for topic_id in topics.keys():
            words = [word for word, _ in topic_model.get_topic(topic_id)[:top_n]]
            topic_words.append(words)
        
        # Use all documents (no sampling) to match eval_outlier.py
        # Tokenize documents
        texts = [doc.lower().split() for doc in abstracts if isinstance(doc, str)]
        
        # Create dictionary
        dictionary = Dictionary(texts)
        
        # Filter extremes for better coherence
        dictionary.filter_extremes(no_below=5, no_above=0.5)
        
        # Get valid words in dictionary
        valid_words = set(dictionary.token2id.keys())
        
        # Filter topics to only include words in dictionary
        filtered_topics = []
        for topic in topic_words:
            valid_topic_words = [w for w in topic if w in valid_words]
            if len(valid_topic_words) >= 2:  # Need at least 2 words
                filtered_topics.append(valid_topic_words)
        
        if len(filtered_topics) == 0:
            return None
        
        # Calculate coherence with parallel processing
        coherence_model = CoherenceModel(
            topics=filtered_topics,
            texts=texts,
            dictionary=dictionary,
            coherence='c_v',
            processes=4
        )
        
        return coherence_model.get_coherence()
    except Exception as e:
        return None


def calculate_diversity(topic_model: BERTopic, top_n: int = 10) -> tuple:
    """Calculate topic diversity metrics.
    
    Args:
        topic_model: BERTopic model
        top_n: Number of top words per topic (default: 10)
    
    Returns:
        Tuple of (topic_diversity, pairwise_diversity)
        - topic_diversity: Unique words / Total words (0-1, higher is better)
        - pairwise_diversity: Average Jaccard distance between topic pairs (0-1, higher is better)
    """
    import random
    
    topics = topic_model.get_topics()
    if -1 in topics:
        topics.pop(-1)
    
    # Get top N words per topic
    all_words = set()
    topic_words_list = []
    
    for topic_id in topics.keys():
        words = [word for word, _ in topic_model.get_topic(topic_id)[:top_n]]
        topic_words_list.append(set(words))
        all_words.update(words)
    
    # Topic diversity: unique words / total words
    total_words = len(topic_words_list) * top_n
    topic_diversity = len(all_words) / total_words if total_words > 0 else 0
    
    # Pairwise diversity
    n_topics = len(topic_words_list)
    
    if n_topics < 2:
        pairwise_diversity = 1.0
    elif n_topics > 500:
        # For large number of topics, sample pairs for performance
        random.seed(42)
        n_samples = min(10000, n_topics * (n_topics - 1) // 2)
        diversities = []
        
        for _ in range(n_samples):
            i, j = random.sample(range(n_topics), 2)
            intersection = len(topic_words_list[i] & topic_words_list[j])
            union = len(topic_words_list[i] | topic_words_list[j])
            jaccard = intersection / union if union > 0 else 0
            diversities.append(1 - jaccard)
        
        pairwise_diversity = np.mean(diversities) if diversities else 0
    else:
        # For smaller topic counts, compute all pairs
        diversities = []
        for i in range(n_topics):
            for j in range(i + 1, n_topics):
                intersection = len(topic_words_list[i] & topic_words_list[j])
                union = len(topic_words_list[i] | topic_words_list[j])
                jaccard = intersection / union if union > 0 else 0
                diversities.append(1 - jaccard)
        
        pairwise_diversity = np.mean(diversities) if diversities else 0
    
    return topic_diversity, pairwise_diversity


def main():
    parser = argparse.ArgumentParser(
        description="Apply outlier reduction to existing BERTopic model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument('--model-dir', type=str, required=True,
                        help='Path to saved BERTopic model directory')
    parser.add_argument('--intermediate-dir', type=str, required=True,
                        help='Path to intermediate directory with checkpoints')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='Output directory for results')
    parser.add_argument('--ctfidf-threshold', type=float, default=None,
                        help='Threshold for c-TF-IDF strategy (e.g., 0.2)')
    parser.add_argument('--embedding-threshold', type=float, default=None,
                        help='Threshold for embeddings strategy (e.g., 0.8)')
    parser.add_argument('--skip-ctfidf', action='store_true',
                        help='Skip c-TF-IDF strategy (only use embeddings)')
    parser.add_argument('--skip-embeddings', action='store_true',
                        help='Skip embeddings strategy (only use c-TF-IDF)')
    parser.add_argument('--embeddings-path', type=str, default=None,
                        help='Path to embeddings.npy for embedding-based strategies')
    parser.add_argument('--calculate-metrics', action='store_true',
                        help='Calculate evaluation metrics (coherence, diversity)')
    
    args = parser.parse_args()
    
    # Validation
    if args.skip_ctfidf and args.skip_embeddings:
        print("❌ Error: Cannot skip both strategies!")
        sys.exit(1)
    
    if not args.skip_ctfidf and args.ctfidf_threshold is None:
        args.ctfidf_threshold = 0.1  # Default
    
    if not args.skip_embeddings and args.embedding_threshold is None:
        args.embedding_threshold = 0.8  # Default
    
    # Setup paths
    model_dir = Path(args.model_dir)
    intermediate_dir = Path(args.intermediate_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(output_dir)
    
    logger.info("")
    logger.info("╔" + "═" * 68 + "╗")
    logger.info(f"║{' ' * 15}BERTopic Outlier Reduction{' ' * 27}║")
    logger.info("╚" + "═" * 68 + "╝")
    logger.info("")
    logger.info(f"📅 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"📁 Output directory: {output_dir}")
    logger.info("")
    
    # Load model
    logger.info("=" * 60)
    logger.info("📥 Loading BERTopic model...")
    logger.info("=" * 60)
    
    if not model_dir.exists():
        logger.error(f"❌ Model directory not found: {model_dir}")
        sys.exit(1)
    
    topic_model = BERTopic.load(str(model_dir))
    logger.info(f"✓ Loaded model from: {model_dir}")
    
    # Load abstracts
    logger.info("")
    logger.info("📥 Loading documents (abstracts)...")
    abstracts_path = intermediate_dir / "abstracts.pickle"
    
    if not abstracts_path.exists():
        logger.error(f"❌ Abstracts file not found: {abstracts_path}")
        sys.exit(1)
    
    with open(abstracts_path, 'rb') as f:
        abstracts = pickle.load(f)
    logger.info(f"✓ Loaded {len(abstracts):,} documents")
    
    # Load topics
    logger.info("")
    logger.info("📥 Loading topic assignments...")
    topics_path = intermediate_dir / "topics.npy"
    
    if not topics_path.exists():
        logger.error(f"❌ Topics file not found: {topics_path}")
        sys.exit(1)
    
    topics = np.load(topics_path)
    logger.info(f"✓ Loaded {len(topics):,} topic assignments")
    
    # Load embeddings if needed
    embeddings = None
    if not args.skip_embeddings:
        if args.embeddings_path:
            embeddings_path = Path(args.embeddings_path)
            if embeddings_path.exists():
                logger.info("")
                logger.info("📥 Loading embeddings...")
                embeddings = np.load(embeddings_path)
                logger.info(f"✓ Loaded embeddings: {embeddings.shape}")
            else:
                logger.error(f"❌ Embeddings file not found: {embeddings_path}")
                logger.error("   Embeddings required for embedding strategy!")
                sys.exit(1)
        else:
            logger.error("❌ --embeddings-path required when using embedding strategy!")
            sys.exit(1)
    
    # Check initial outliers
    logger.info("")
    logger.info("=" * 60)
    logger.info("📊 OUTLIER REDUCTION")
    logger.info("=" * 60)
    
    n_outliers_before = sum(1 for t in topics if t == -1)
    outlier_pct_before = n_outliers_before / len(topics) * 100
    logger.info(f"📊 Outliers before reduction: {n_outliers_before:,} ({outlier_pct_before:.1f}%)")
    
    if n_outliers_before == 0:
        logger.info("✓ No outliers to reduce!")
        logger.info("")
        sys.exit(0)
    
    new_topics = topics.copy()
    
    # Strategy 1: c-TF-IDF
    if not args.skip_ctfidf:
        logger.info("")
        logger.info(f"🔄 Strategy 1: c-TF-IDF (threshold={args.ctfidf_threshold})")
        
        new_topics = topic_model.reduce_outliers(
            abstracts,
            new_topics,
            strategy="c-tf-idf",
            threshold=args.ctfidf_threshold
        )
        
        n_outliers_after_ctfidf = sum(1 for t in new_topics if t == -1)
        n_reduced_ctfidf = n_outliers_before - n_outliers_after_ctfidf
        logger.info(f"   ✓ Reduced {n_reduced_ctfidf:,} outliers ({n_reduced_ctfidf/n_outliers_before*100:.1f}%)")
        logger.info(f"   📊 Remaining outliers: {n_outliers_after_ctfidf:,}")
    
    # Strategy 2: embeddings
    if not args.skip_embeddings:
        n_before_embeddings = sum(1 for t in new_topics if t == -1)
        
        if n_before_embeddings > 0:
            logger.info("")
            logger.info(f"🔄 Strategy 2: Embeddings (threshold={args.embedding_threshold})")
            
            new_topics = topic_model.reduce_outliers(
                abstracts,
                new_topics,
                strategy="embeddings",
                threshold=args.embedding_threshold,
                embeddings=embeddings
            )
            
            n_outliers_after_embeddings = sum(1 for t in new_topics if t == -1)
            n_reduced_embeddings = n_before_embeddings - n_outliers_after_embeddings
            logger.info(f"   ✓ Reduced {n_reduced_embeddings:,} outliers ({n_reduced_embeddings/n_before_embeddings*100:.1f}%)")
            logger.info(f"   📊 Remaining outliers: {n_outliers_after_embeddings:,}")
    
    # Final statistics
    logger.info("")
    n_outliers_final = sum(1 for t in new_topics if t == -1)
    outlier_pct_final = n_outliers_final / len(new_topics) * 100
    total_reduced = n_outliers_before - n_outliers_final
    
    logger.info(f"📊 Final outliers: {n_outliers_final:,} ({outlier_pct_final:.1f}%)")
    logger.info(f"✓ Total outliers reduced: {total_reduced:,} ({total_reduced/n_outliers_before*100:.1f}% of original)")
    
    # Update topic model
    logger.info("")
    logger.info("🔄 Updating topic representations...")
    topic_model.update_topics(abstracts, topics=new_topics)
    logger.info("✓ Topic model updated")
    
    # Calculate metrics if requested
    topic_diversity = None
    pairwise_diversity = None
    cv_coherence = None
    
    if args.calculate_metrics:
        logger.info("")
        logger.info("=" * 60)
        logger.info("📊 CALCULATING EVALUATION METRICS")
        logger.info("=" * 60)
        
        logger.info("📊 Calculating diversity metrics...")
        topic_diversity, pairwise_diversity = calculate_diversity(topic_model)
        logger.info(f"✓ Topic diversity: {topic_diversity:.4f}")
        logger.info(f"✓ Pairwise diversity: {pairwise_diversity:.4f}")
        
        logger.info("")
        logger.info("📊 Calculating coherence (this may take a while)...")
        cv_coherence = calculate_coherence(topic_model, abstracts)
        if cv_coherence:
            logger.info(f"✓ CV coherence: {cv_coherence:.4f}")
        else:
            logger.warning("⚠️ Coherence calculation failed")
    
    # Save results
    logger.info("")
    logger.info("=" * 60)
    logger.info("💾 SAVING RESULTS")
    logger.info("=" * 60)
    
    # Save updated model
    model_out_dir = output_dir / "model" / "bertopic_model"
    model_out_dir.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"💾 Saving updated model to: {model_out_dir}")
    topic_model.save(
        str(model_out_dir),
        serialization="safetensors",
        save_ctfidf=True
    )
    logger.info("✓ Model saved")
    
    # Save updated topics
    logger.info("")
    logger.info("💾 Saving updated topic assignments...")
    np.save(output_dir / "topics_after_outlier_reduction.npy", new_topics)
    logger.info(f"✓ Saved to: {output_dir / 'topics_after_outlier_reduction.npy'}")
    
    # Save topic info
    logger.info("")
    logger.info("💾 Saving topic information...")
    topic_info = topic_model.get_topic_info()
    topic_info.to_csv(results_dir / "topic_info.csv", index=False)
    logger.info(f"✓ Saved to: {results_dir / 'topic_info.csv'}")
    
    # Save document-topic assignments
    logger.info("")
    logger.info("💾 Saving document-topic assignments...")
    
    # Load titles if available
    titles_path = intermediate_dir / "titles.pickle"
    if titles_path.exists():
        with open(titles_path, 'rb') as f:
            titles = pickle.load(f)
    else:
        titles = [f"Document {i+1}" for i in range(len(abstracts))]
    
    doc_topic_df = pd.DataFrame({
        'document_id': range(len(abstracts)),
        'title': titles,
        'text': abstracts,
        'topic_original': topics,
        'topic_after_reduction': new_topics
    })
    doc_topic_df.to_csv(results_dir / "document_topics.csv", index=False)
    logger.info(f"✓ Saved to: {results_dir / 'document_topics.csv'}")
    
    # Save metadata
    logger.info("")
    logger.info("💾 Saving metadata...")
    
    strategies_used = []
    if not args.skip_ctfidf:
        strategies_used.append('c-tf-idf')
    if not args.skip_embeddings:
        strategies_used.append('embeddings')
    
    metadata = {
        'timestamp': datetime.now().isoformat(),
        'model_dir': str(model_dir),
        'intermediate_dir': str(intermediate_dir),
        'output_dir': str(output_dir),
        'n_documents': len(abstracts),
        'outliers_before': int(n_outliers_before),
        'outliers_after': int(n_outliers_final),
        'outliers_reduced': int(total_reduced),
        'reduction_percentage': float(total_reduced / n_outliers_before * 100) if n_outliers_before > 0 else 0,
        'ctfidf_threshold': args.ctfidf_threshold,
        'embedding_threshold': args.embedding_threshold,
        'strategies_used': strategies_used,
        'n_topics': len(set(new_topics)) - (1 if -1 in new_topics else 0)
    }
    
    # Add metrics if calculated
    if args.calculate_metrics:
        metadata['topic_diversity'] = float(topic_diversity) if topic_diversity else None
        metadata['pairwise_diversity'] = float(pairwise_diversity) if pairwise_diversity else None
        metadata['cv_coherence'] = float(cv_coherence) if cv_coherence else None
    
    with open(output_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"✓ Saved to: {output_dir / 'metadata.json'}")
    
    # Final summary
    logger.info("")
    logger.info("=" * 70)
    logger.info("📊 FINAL SUMMARY")
    logger.info("=" * 70)
    logger.info(f"   Total documents:        {len(abstracts):,}")
    logger.info(f"   Outliers before:        {n_outliers_before:,} ({outlier_pct_before:.1f}%)")
    logger.info(f"   Outliers after:         {n_outliers_final:,} ({outlier_pct_final:.1f}%)")
    logger.info(f"   Outliers reduced:       {total_reduced:,} ({total_reduced/n_outliers_before*100:.1f}%)")
    logger.info(f"   Number of topics:       {metadata['n_topics']}")
    
    if args.calculate_metrics:
        if topic_diversity:
            logger.info(f"   Topic diversity:        {topic_diversity:.4f}")
        if pairwise_diversity:
            logger.info(f"   Pairwise diversity:     {pairwise_diversity:.4f}")
        if cv_coherence:
            logger.info(f"   CV coherence:           {cv_coherence:.4f}")
    
    logger.info(f"   Output directory:       {output_dir}")
    logger.info("=" * 70)
    logger.info("")
    logger.info("✅ Outlier reduction completed successfully!")
    logger.info("")


if __name__ == "__main__":
    main()
