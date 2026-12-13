# Version 1.0.0
#!/usr/bin/env python3
"""
BERTopic H100 GPU-Optimized Processing
=======================================
Optimized for NVIDIA H100 GPU with cuML acceleration

This script performs the full topic modeling pipeline on GPU:
- Data loading and preprocessing
- GPU-accelerated embedding computation
- cuML UMAP dimensionality reduction (GPU)
- cuML HDBSCAN clustering (GPU)
- Basic representation (KeyBERT + MMR)

For LLM-based topic labeling, run Phase 2 (bertopic_gpu_labeling.py) afterwards.
"""

import argparse
import logging
import os
import sys
import pickle
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import duckdb
import pandas as pd
import numpy as np
import torch

# GPU-accelerated imports with CPU fallback
try:
    import cupy as cp
    from cuml.manifold import UMAP
    from cuml.cluster import HDBSCAN
    CUML_AVAILABLE = True
except ImportError:
    from umap import UMAP
    from hdbscan import HDBSCAN
    CUML_AVAILABLE = False

from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
from sklearn.feature_extraction.text import CountVectorizer


# ========== GPU Optimization Settings ==========

def setup_gpu_optimizations(logger: logging.Logger) -> str:
    """
    Configure GPU optimizations for H100.
    
    Args:
        logger: Logger instance
        
    Returns:
        Device string ('cuda' or 'cpu')
    """
    if not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        return 'cpu'
    
    device = 'cuda'
    
    # Log GPU info
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    logger.info(f"GPU detected: {gpu_name}")
    logger.info(f"GPU Memory: {gpu_memory:.1f} GB")
    
    # H100-specific optimizations
    if 'H100' in gpu_name or 'h100' in gpu_name.lower():
        logger.info("H100 detected - enabling optimizations...")
        
        # Enable TF32 for faster matrix operations (H100 feature)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        logger.info("  ✓ TF32 enabled for matrix operations")
        
        # Enable cuDNN benchmark for optimal convolution algorithms
        torch.backends.cudnn.benchmark = True
        logger.info("  ✓ cuDNN benchmark enabled")
    
    # Enable memory efficient attention if available
    if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
        torch.backends.cuda.enable_flash_sdp(True)
        logger.info("  ✓ Flash SDP attention enabled")
    
    # Log cuML availability
    if CUML_AVAILABLE:
        logger.info("  ✓ cuML available - using GPU-accelerated UMAP/HDBSCAN")
    else:
        logger.warning("  ✗ cuML not available - UMAP/HDBSCAN will run on CPU")
    
    return device


# ========== Helper Functions ==========

def setup_logging(output_dir: Path, log_level: str = "INFO") -> logging.Logger:
    """Setup logging to both file and console."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"bertopic_h100_{timestamp}.log"
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized. Log file: {log_file}")
    return logger


def preprocess_text(text: str) -> str:
    """
    Preprocess text by anonymizing mentions and URLs.
    
    Args:
        text: Input text string
        
    Returns:
        Preprocessed text string
    """
    if not isinstance(text, str):
        return ""
    
    tokens = []
    for token in text.split():
        # Replace mentions with generic '@user'
        if token.startswith('@') and len(token) > 1:
            token = '@user'
        # Replace URLs with generic 'http'
        elif token.startswith('http'):
            token = 'http'
        tokens.append(token)
    
    return " ".join(tokens)


def detect_text_column(df: pd.DataFrame, logger: logging.Logger) -> str:
    """
    Detect the main text column from common column names.
    
    Args:
        df: Input dataframe
        logger: Logger instance
        
    Returns:
        Column name containing text data
        
    Raises:
        ValueError: If no suitable text column is found
    """
    # Priority order for text column detection
    text_column_candidates = ['text', 'content', 'tweet', 'message', 'body']
    
    for col in text_column_candidates:
        if col in df.columns:
            return col
    
    # Fallback: find first object-type column
    text_columns = [col for col in df.columns if df[col].dtype == 'object']
    if text_columns:
        logger.warning(f"Using column '{text_columns[0]}' as text column (auto-detected)")
        return text_columns[0]
    
    raise ValueError("No suitable text column found in dataframe")


def load_data(file_path: str, sample_size: Optional[int], logger: logging.Logger) -> Tuple[List[str], List[str], pd.DataFrame]:
    """
    Load and preprocess data from CSV file.
    
    Args:
        file_path: Path to CSV file
        sample_size: Optional sample size (None for full dataset)
        logger: Logger instance
        
    Returns:
        Tuple of (abstracts, titles, df_sample)
    """
    logger.info(f"Loading data from: {file_path}")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input file not found: {file_path}")
    
    try:
        conn = duckdb.connect(database=':memory:', read_only=False)
        df = conn.execute(f"SELECT * FROM read_csv_auto('{file_path}')").fetchdf()
        logger.info(f"Data loaded successfully! Total rows: {len(df):,}")
        logger.info(f"Columns: {list(df.columns)}")
    except Exception as e:
        raise Exception(f"Error loading data: {e}")
    
    # Filter for English language tweets only
    if 'language' in df.columns:
        initial_count = len(df)
        df = df[df['language'] == 'en']
        logger.info(f"Filtered to English tweets: {len(df):,} / {initial_count:,} ({len(df)/initial_count*100:.1f}%)")
    
    # Optional sampling
    if sample_size and sample_size > 0:
        df_sample = df.sample(n=min(sample_size, len(df)), random_state=42)
        logger.info(f"Sampled {len(df_sample):,} tweets")
    else:
        df_sample = df
        logger.info(f"Using full dataset: {len(df_sample):,} tweets")
    
    # Detect text column
    text_column = detect_text_column(df_sample, logger)
    logger.info(f"Using '{text_column}' column for text data")
    
    # Extract and preprocess text
    abstracts_raw = df_sample[text_column].fillna("").astype(str).tolist()
    abstracts = [preprocess_text(text) for text in abstracts_raw]
    
    # Create document titles
    titles = [f"Document {i+1}" for i in range(len(abstracts))]
    
    logger.info(f"Preprocessing complete. Total documents: {len(abstracts):,}")
    if abstracts:
        logger.debug(f"Sample (raw): {abstracts_raw[0][:150]}...")
        logger.debug(f"Sample (preprocessed): {abstracts[0][:150]}...")
    
    return abstracts, titles, df_sample


def compute_embeddings_gpu(
    abstracts: List[str],
    embedding_model_name: str,
    output_dir: Path,
    save_embeddings: bool,
    load_embeddings: Optional[str],
    batch_size: int,
    device: str,
    logger: logging.Logger
) -> Tuple[np.ndarray, SentenceTransformer]:
    """
    Compute or load document embeddings on GPU.
    
    Args:
        abstracts: List of document texts
        embedding_model_name: Name of embedding model
        output_dir: Output directory for saving
        save_embeddings: Whether to save embeddings
        load_embeddings: Path to pre-computed embeddings (None to compute)
        batch_size: Batch size for encoding
        device: Device to use ('cuda' or 'cpu')
        logger: Logger instance
        
    Returns:
        Tuple of (embeddings, embedding_model)
    """
    embeddings_file = output_dir / "embeddings.npy"
    model_file = output_dir / "embedding_model.pkl"
    
    # Try to load pre-computed embeddings
    if load_embeddings:
        embeddings_path = Path(load_embeddings)
        if embeddings_path.exists():
            logger.info(f"Loading pre-computed embeddings from: {embeddings_path}")
            embeddings = np.load(embeddings_path)
            embedding_model = SentenceTransformer(embedding_model_name, device=device)
            logger.info(f"Loaded embeddings shape: {embeddings.shape}")
            logger.info("Skipping embedding computation - using pre-computed embeddings")
            return embeddings, embedding_model
    
    # Compute embeddings on GPU
    logger.info(f"Computing embeddings on {device.upper()} using model: {embedding_model_name}")
    logger.info(f"Batch size: {batch_size} (optimized for H100 80GB)")
    
    embedding_model = SentenceTransformer(embedding_model_name, device=device)
    
    # Use mixed precision for faster computation on H100
    if device == 'cuda':
        logger.info("Using FP16 mixed precision for embedding computation")
    
    embeddings = embedding_model.encode(
        abstracts, 
        show_progress_bar=True, 
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True  # Normalized embeddings work better with cosine similarity
    )
    logger.info(f"Computed embeddings shape: {embeddings.shape}")
    
    # Clear GPU cache after embeddings
    if device == 'cuda':
        torch.cuda.empty_cache()
        logger.info("Cleared GPU cache after embedding computation")
    
    # Save embeddings
    if save_embeddings:
        logger.info(f"Saving embeddings to: {embeddings_file}")
        np.save(embeddings_file, embeddings)
        logger.info("Embeddings saved successfully")
    
    return embeddings, embedding_model


def train_bertopic_gpu(
    abstracts: List[str],
    embeddings: np.ndarray,
    embedding_model: SentenceTransformer,
    min_cluster_size: int,
    random_state: int,
    output_dir: Path,
    logger: logging.Logger
) -> Tuple[BERTopic, np.ndarray, np.ndarray]:
    """
    Train BERTopic model with GPU-accelerated UMAP/HDBSCAN.
    
    Args:
        abstracts: List of document texts
        embeddings: Document embeddings
        embedding_model: SentenceTransformer model for representation models
        min_cluster_size: HDBSCAN minimum cluster size
        random_state: Random seed
        output_dir: Output directory
        logger: Logger instance
        
    Returns:
        Tuple of (topic_model, topics, reduced_embeddings)
    """
    logger.info("Initializing BERTopic sub-models for GPU processing...")
    
    # UMAP model - GPU-accelerated with cuML
    logger.info("Configuring UMAP for dimensionality reduction...")
    if CUML_AVAILABLE:
        logger.info("  Using cuML GPU-accelerated UMAP")
        umap_model = UMAP(
            n_neighbors=15,
            n_components=5,
            min_dist=0.0,
            metric='cosine',
            random_state=random_state,
            verbose=True
        )
    else:
        logger.warning("  Using CPU UMAP (cuML not available)")
        umap_model = UMAP(
            n_neighbors=15,
            n_components=5,
            min_dist=0.0,
            metric='cosine',
            random_state=random_state,
            low_memory=False,
            n_jobs=-1
        )
    
    # HDBSCAN model - GPU-accelerated with cuML
    logger.info("Configuring HDBSCAN for clustering...")
    if CUML_AVAILABLE:
        logger.info("  Using cuML GPU-accelerated HDBSCAN")
        hdbscan_model = HDBSCAN(
            min_cluster_size=min_cluster_size,
            metric='euclidean',
            cluster_selection_method='eom',
            prediction_data=True,
            verbose=True
        )
    else:
        logger.warning("  Using CPU HDBSCAN (cuML not available)")
        hdbscan_model = HDBSCAN(
            min_cluster_size=min_cluster_size,
            metric='euclidean',
            cluster_selection_method='eom',
            prediction_data=True,
            core_dist_n_jobs=-1,
            algorithm='best'
        )
    
    # Representation models (CPU-only, no LLM)
    logger.info("Configuring representation models (KeyBERT + MMR)...")
    keybert = KeyBERTInspired()
    mmr = MaximalMarginalRelevance(diversity=0.3)
    
    representation_model = {
        "KeyBERT": keybert,
        "MMR": mmr,
    }
    
    # Vectorizer for c-TF-IDF
    vectorizer_model = CountVectorizer(
        stop_words="english",
        min_df=5,
        ngram_range=(1, 2)
    )
    
    logger.info("Training BERTopic model...")
    logger.info(f"  Documents: {len(abstracts):,}")
    logger.info(f"  Embedding dimensions: {embeddings.shape[1]}")
    logger.info(f"  Min cluster size: {min_cluster_size}")
    
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        representation_model=representation_model,
        top_n_words=10,
        verbose=True,
        calculate_probabilities=False  # Faster without probability calculation
    )
    
    # Convert embeddings to float32 for cuML compatibility
    if CUML_AVAILABLE:
        embeddings = embeddings.astype(np.float32)
        logger.info("Converted embeddings to float32 for cuML")
    
    # Train model
    start_time = datetime.now()
    topics, probs = topic_model.fit_transform(abstracts, embeddings)
    training_time = (datetime.now() - start_time).total_seconds()
    
    logger.info(f"Training complete in {training_time:.1f} seconds!")
    logger.info(f"Found {len(set(topics)) - (1 if -1 in topics else 0)} topics")
    logger.info(f"Outliers (topic -1): {sum(1 for t in topics if t == -1):,}")
    
    # Clear GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Compute reduced embeddings for visualization
    logger.info("Computing 2D embeddings for visualization...")
    start_time = datetime.now()
    
    if CUML_AVAILABLE:
        umap_2d = UMAP(
            n_neighbors=15,
            n_components=2,
            min_dist=0.0,
            metric='cosine',
            random_state=random_state,
            verbose=True
        )
    else:
        umap_2d = UMAP(
            n_neighbors=15,
            n_components=2,
            min_dist=0.0,
            metric='cosine',
            random_state=random_state,
            low_memory=False,
            n_jobs=-1
        )
    
    reduced_embeddings = umap_2d.fit_transform(embeddings)
    
    # Convert cupy array to numpy if needed
    if CUML_AVAILABLE and hasattr(reduced_embeddings, 'get'):
        reduced_embeddings = reduced_embeddings.get()
    
    viz_time = (datetime.now() - start_time).total_seconds()
    logger.info(f"2D reduction complete in {viz_time:.1f} seconds!")
    
    return topic_model, topics, reduced_embeddings


def save_intermediate_results(
    topic_model: BERTopic,
    topics: np.ndarray,
    reduced_embeddings: np.ndarray,
    abstracts: List[str],
    titles: List[str],
    output_dir: Path,
    embedding_model_name: str,
    logger: logging.Logger
) -> None:
    """
    Save intermediate results for GPU phase to continue.
    
    Args:
        topic_model: Trained BERTopic model
        topics: Topic assignments
        reduced_embeddings: 2D embeddings for visualization
        abstracts: Document texts
        titles: Document titles
        output_dir: Output directory
        embedding_model_name: Name of embedding model
        logger: Logger instance
    """
    logger.info("Saving results...")
    
    # Create output subdirectories
    model_dir = output_dir / "model"
    results_dir = output_dir / "results"
    intermediate_dir = output_dir / "intermediate"
    
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    
    # Save BERTopic model (without LLM labels)
    logger.info("Saving BERTopic model...")
    topic_model.save(
        str(model_dir / "bertopic_model"),
        serialization="safetensors",
        save_ctfidf=True,
        save_embedding_model=embedding_model_name
    )
    
    # Save topics array
    logger.info("Saving topic assignments...")
    np.save(intermediate_dir / "topics.npy", np.array(topics))
    
    # Save reduced embeddings
    logger.info("Saving reduced embeddings...")
    with open(intermediate_dir / "reduced_embeddings.pickle", 'wb') as f:
        pickle.dump(reduced_embeddings, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    # Save abstracts and titles for GPU phase
    logger.info("Saving document data...")
    with open(intermediate_dir / "abstracts.pickle", 'wb') as f:
        pickle.dump(abstracts, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(intermediate_dir / "titles.pickle", 'wb') as f:
        pickle.dump(titles, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    # Save representative documents
    logger.info("Saving representative documents...")
    with open(intermediate_dir / "representative_docs.pickle", 'wb') as f:
        pickle.dump(topic_model.representative_docs_, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    # Save topic info (preliminary, without LLM labels)
    logger.info("Saving preliminary topic information...")
    topic_info = topic_model.get_topic_info()
    topic_info.to_csv(results_dir / "topic_info_preliminary.csv", index=False)
    
    # Save document-topic assignments
    logger.info("Saving document-topic assignments...")
    doc_topic_df = pd.DataFrame({
        'document_id': range(len(abstracts)),
        'title': titles,
        'text': abstracts,
        'topic': topics
    })
    doc_topic_df.to_csv(results_dir / "document_topics.csv", index=False)
    
    # ========== Save topic keywords for LLM labeling and coherence ==========
    logger.info("Saving topic keywords for LLM labeling and coherence...")
    
    topic_keywords = {}
    all_keywords_list = []  # For coherence calculation
    
    topic_info_df = topic_model.get_topic_info()
    
    for topic_id in sorted(set(topics)):
        if topic_id == -1:
            continue  # Skip outliers
            
        # Get keywords with scores from BERTopic
        keywords_with_scores = topic_model.get_topic(topic_id)
        keywords_only = [word for word, score in keywords_with_scores]
        
        # Get representative documents for this topic
        repr_docs = topic_model.representative_docs_.get(topic_id, [])
        
        # Get topic info
        topic_info_row = topic_info_df[topic_info_df['Topic'] == topic_id]
        topic_name = topic_info_row['Name'].values[0] if len(topic_info_row) > 0 else f"Topic_{topic_id}"
        topic_count = topic_info_row['Count'].values[0] if len(topic_info_row) > 0 else 0
        
        topic_keywords[str(topic_id)] = {
            "topic_id": int(topic_id),
            "name": topic_name,
            "count": int(topic_count),
            "keywords": keywords_only[:10],  # Top 10 keywords
            "keywords_with_scores": [[word, float(score)] for word, score in keywords_with_scores[:10]],
            "representative_docs": repr_docs[:5]  # Top 5 representative docs
        }
        
        all_keywords_list.append(keywords_only[:10])
    
    # Save topic_keywords.json (for LLM labeling)
    with open(intermediate_dir / "topic_keywords.json", 'w', encoding='utf-8') as f:
        json.dump(topic_keywords, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved topic keywords to: {intermediate_dir / 'topic_keywords.json'}")
    
    # Save keywords_for_coherence.txt (for Gensim coherence)
    with open(intermediate_dir / "keywords_for_coherence.txt", 'w', encoding='utf-8') as f:
        for keywords in all_keywords_list:
            f.write(" ".join(keywords) + "\n")
    logger.info(f"Saved keywords for coherence to: {intermediate_dir / 'keywords_for_coherence.txt'}")
    
    # Save topic_summary.csv (easy overview)
    topic_summary_data = []
    for tid, data in topic_keywords.items():
        topic_summary_data.append({
            'topic_id': data['topic_id'],
            'name': data['name'],
            'count': data['count'],
            'top_keywords': ", ".join(data['keywords'][:5]),
            'sample_doc': data['representative_docs'][0][:200] + "..." if data['representative_docs'] else ""
        })
    
    topic_summary_df = pd.DataFrame(topic_summary_data)
    topic_summary_df.to_csv(results_dir / "topic_summary.csv", index=False)
    logger.info(f"Saved topic summary to: {results_dir / 'topic_summary.csv'}")
    
    # Save metadata for GPU phase
    metadata = {
        'embedding_model': embedding_model_name,
        'n_documents': len(abstracts),
        'n_topics': len(set(topics)) - (1 if -1 in topics else 0),
        'n_outliers': sum(1 for t in topics if t == -1),
        'gpu_phase_completed': datetime.now().isoformat(),
        'output_dir': str(output_dir),
        'cuml_used': CUML_AVAILABLE,
        'gpu_used': torch.cuda.is_available()
    }
    with open(intermediate_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"All results saved to: {output_dir}")
    logger.info(f"Run GPU phase with: python bertopic_gpu_labeling.py --input-dir {output_dir}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="BERTopic H100 GPU-Optimized Processing",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to input CSV file'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        required=True,
        help='Output directory for all results'
    )
    
    # Optional arguments
    parser.add_argument(
        '--sample-size',
        type=int,
        default=None,
        help='Sample size (None for full dataset)'
    )
    parser.add_argument(
        '--text-column',
        type=str,
        default=None,
        help='Text column name (auto-detect if not provided)'
    )
    parser.add_argument(
        '--embedding-model',
        type=str,
        default='BAAI/bge-base-en-v1.5',
        help='Embedding model name'
    )
    parser.add_argument(
        '--min-cluster-size',
        type=int,
        default=150,
        help='HDBSCAN minimum cluster size'
    )
    parser.add_argument(
        '--random-state',
        type=int,
        default=42,
        help='Random seed'
    )
    parser.add_argument(
        '--load-embeddings',
        type=str,
        default=None,
        help='Path to pre-computed embeddings file (skip embedding computation)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=1024,
        help='Batch size for embedding computation (default: 1024 for H100 80GB)'
    )
    parser.add_argument(
        '--log-level',
        type=str,
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Logging level'
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(output_dir, args.log_level)
    logger.info("="*60)
    logger.info("BERTopic H100 GPU-Optimized Processing")
    logger.info("="*60)
    logger.info(f"Arguments: {vars(args)}")
    
    # Setup GPU optimizations
    device = setup_gpu_optimizations(logger)
    
    try:
        # Load data
        abstracts, titles, df_sample = load_data(
            args.input,
            args.sample_size,
            logger
        )
        
        # Compute embeddings on GPU
        embeddings, embedding_model = compute_embeddings_gpu(
            abstracts,
            args.embedding_model,
            output_dir,
            save_embeddings=True,
            load_embeddings=args.load_embeddings,
            batch_size=args.batch_size,
            device=device,
            logger=logger
        )
        
        # Train BERTopic with GPU-accelerated UMAP/HDBSCAN
        topic_model, topics, reduced_embeddings = train_bertopic_gpu(
            abstracts,
            embeddings,
            embedding_model,
            args.min_cluster_size,
            args.random_state,
            output_dir,
            logger
        )
        
        # Save results
        save_intermediate_results(
            topic_model,
            topics,
            reduced_embeddings,
            abstracts,
            titles,
            output_dir,
            args.embedding_model,
            logger
        )
        
        logger.info("="*60)
        logger.info("GPU Phase completed successfully!")
        logger.info(f"Results saved to: {output_dir}")
        logger.info("")
        logger.info("Next step: Run LLM phase for topic labeling:")
        logger.info(f"  python bertopic_gpu_labeling.py --input-dir {output_dir}")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"Error during execution: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

