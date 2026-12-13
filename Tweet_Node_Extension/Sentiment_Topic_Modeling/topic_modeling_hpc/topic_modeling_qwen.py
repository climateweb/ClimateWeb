# Version 0.1.0
#!/usr/bin/env python3
"""
Topic Modeling with QWEN 2.5 and BERTopic
Optimized for HPC/SLURM batch job execution on BwUniCluster 3.0

This script performs topic modeling on climate change tweets using:
- BERTopic for topic discovery
- QWEN 2.5 7B for topic label generation
- Sentence transformers for embeddings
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
import transformers
from transformers import BitsAndBytesConfig
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance, TextGeneration


# ========== Helper Functions ==========

def setup_logging(output_dir: Path, log_level: str = "INFO") -> logging.Logger:
    """Setup logging to both file and console."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"topic_modeling_{timestamp}.log"
    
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


def initialize_qwen_model(model_id: str, logger: logging.Logger) -> transformers.Pipeline:
    """
    Initialize QWEN 2.5 model with error handling.
    
    Args:
        model_id: HuggingFace model ID
        logger: Logger instance
        
    Returns:
        Text generation pipeline
    """
    logger.info(f"Initializing QWEN model: {model_id}")
    
    device = f'cuda:{torch.cuda.current_device()}' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Configure 4-bit quantization
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    
    # Load model with error handling for flash attention
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map='auto',
            quantization_config=quantization_config,
            attn_implementation='flash_attention_2',
        )
        logger.info("Model loaded with flash_attention_2")
    except Exception as e:
        logger.warning(f"Flash Attention 2 not available, using default attention: {e}")
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map='auto',
            quantization_config=quantization_config,
        )
    
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
    
    # Create text generator pipeline
    generator = transformers.pipeline(
        model=model,
        tokenizer=tokenizer,
        task='text-generation',
        temperature=0.1,
        max_new_tokens=500,
        repetition_penalty=1.1
    )
    
    logger.info("QWEN model initialized successfully")
    return generator


def create_qwen_prompt() -> str:
    """
    Create QWEN 2.5 prompt template for topic labeling.
    
    Returns:
        Combined prompt string
    """
    system_prompt = """<|im_start|>system
You are a helpful assistant specialized in creating high-level topic categories for climate change discourse. Your task is to identify broad thematic categories from document clusters. Create concise, general category names that capture the overarching theme without being overly specific. Focus on the main aspect or domain rather than including "climate change" in every label, as all topics are already climate-related.<|im_end|>
"""
    
    example_prompt = """<|im_start|>user
I have a topic that contains the following documents:
- Renewable energy is now cheaper than fossil fuels in most markets, making the transition to clean energy economically viable.
- Solar and wind power installations hit record highs this year, showing momentum in the energy transition.
- The cost of batteries has dropped by 90% in the last decade, enabling large-scale renewable energy storage.

The topic is described by the following keywords: 'renewable, solar, wind, energy, transition, clean, power, fossil, fuels, cost'.

Based on the information about the topic above, please create a concise, high-level category label. Focus on the general theme rather than specific details. Make sure to only return the label and nothing more.<|im_end|>
<|im_start|>assistant
energy_transition<|im_end|>
"""
    
    main_prompt = """<|im_start|>user
I have a topic that contains the following documents:
[DOCUMENTS]

The topic is described by the following keywords: '[KEYWORDS]'.

Based on the information above, create a concise, high-level category label that captures the overarching theme. Use general terms that describe the broad topic area (e.g., 'education_and_discussion', 'policy_and_governance', 'health_impacts'). Avoid being overly specific or including "climate change" in the label. Return only the category label and nothing more.<|im_end|>
<|im_start|>assistant
"""
    
    return system_prompt + example_prompt + main_prompt


def compute_embeddings(
    abstracts: List[str],
    embedding_model_name: str,
    output_dir: Path,
    save_embeddings: bool,
    load_embeddings: Optional[str],
    batch_size: int,
    logger: logging.Logger
) -> Tuple[np.ndarray, SentenceTransformer]:
    """
    Compute or load document embeddings.
    
    Args:
        abstracts: List of document texts
        embedding_model_name: Name of embedding model
        output_dir: Output directory for saving
        save_embeddings: Whether to save embeddings
        load_embeddings: Path to pre-computed embeddings (None to compute)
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
            logger.info(f"Loading embeddings from: {embeddings_path}")
            embeddings = np.load(embeddings_path)
            if model_file.exists():
                with open(model_file, 'rb') as f:
                    embedding_model = pickle.load(f)
            else:
                embedding_model = SentenceTransformer(embedding_model_name)
            logger.info(f"Loaded embeddings shape: {embeddings.shape}")
            return embeddings, embedding_model
    
    # Compute embeddings
    logger.info(f"Computing embeddings using model: {embedding_model_name} with batch_size={batch_size}")
    embedding_model = SentenceTransformer(embedding_model_name)
    embeddings = embedding_model.encode(abstracts, show_progress_bar=True, batch_size=batch_size)
    logger.info(f"Computed embeddings shape: {embeddings.shape}")
    
    # Save embeddings if requested
    if save_embeddings:
        logger.info(f"Saving embeddings to: {embeddings_file}")
        np.save(embeddings_file, embeddings)
        with open(model_file, 'wb') as f:
            pickle.dump(embedding_model, f)
        logger.info("Embeddings saved successfully")
    
    return embeddings, embedding_model


def train_bertopic(
    abstracts: List[str],
    embeddings: np.ndarray,
    embedding_model: SentenceTransformer,
    generator: transformers.Pipeline,
    prompt: str,
    min_cluster_size: int,
    random_state: int,
    output_dir: Path,
    logger: logging.Logger
) -> Tuple[BERTopic, np.ndarray, np.ndarray]:
    """
    Train BERTopic model.
    
    Args:
        abstracts: List of document texts
        embeddings: Document embeddings
        embedding_model: SentenceTransformer model for representation models
        generator: QWEN text generation pipeline
        prompt: Prompt template for QWEN
        min_cluster_size: HDBSCAN minimum cluster size
        random_state: Random seed
        output_dir: Output directory
        logger: Logger instance
        
    Returns:
        Tuple of (topic_model, topics, probs)
    """
    logger.info("Initializing BERTopic sub-models...")
    
    # UMAP model
    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric='cosine',
        random_state=random_state
    )
    
    # HDBSCAN model
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric='euclidean',
        cluster_selection_method='eom',
        prediction_data=True
    )
    
    # Representation models
    keybert = KeyBERTInspired()
    mmr = MaximalMarginalRelevance(diversity=0.3)
    qwen = TextGeneration(generator, prompt=prompt)
    
    representation_model = {
        "KeyBERT": keybert,
        "QWEN": qwen,
        "MMR": mmr,
    }
    
    logger.info("Training BERTopic model...")
    topic_model = BERTopic(
        embedding_model=embedding_model,  # Pass embedding model for representation models (KeyBERT)
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        representation_model=representation_model,
        top_n_words=10,
        verbose=True
    )
    
    # Train model
    topics, probs = topic_model.fit_transform(abstracts, embeddings)
    
    logger.info(f"Training complete! Found {len(set(topics)) - (1 if -1 in topics else 0)} topics")
    logger.info(f"Outliers (topic -1): {sum(1 for t in topics if t == -1)}")
    
    # Extract and set QWEN labels
    logger.info("Extracting QWEN labels...")
    qwen_labels = []
    for topic_id, label_data in topic_model.get_topics(full=True)["QWEN"].items():
        if label_data and len(label_data) > 0:
            label = label_data[0][0]
            label = label.split("\n")[0].strip()
            label = label.rstrip('.,;:')
            qwen_labels.append(label)
        else:
            qwen_labels.append(f"Topic_{topic_id}")
    
    topic_model.set_topic_labels(qwen_labels)
    logger.info(f"Set {len(qwen_labels)} topic labels")
    
    # Compute reduced embeddings for visualization
    logger.info("Computing 2D embeddings for visualization...")
    reduced_embeddings = UMAP(
        n_neighbors=15,
        n_components=2,
        min_dist=0.0,
        metric='cosine',
        random_state=random_state
    ).fit_transform(embeddings)
    
    return topic_model, topics, reduced_embeddings


def save_results(
    topic_model: BERTopic,
    topics: np.ndarray,
    reduced_embeddings: np.ndarray,
    abstracts: List[str],
    titles: List[str],
    output_dir: Path,
    embedding_model_name: str,
    generate_visualization: bool,
    logger: logging.Logger
) -> None:
    """
    Save all results and model artifacts.
    
    Args:
        topic_model: Trained BERTopic model
        topics: Topic assignments
        reduced_embeddings: 2D embeddings for visualization
        abstracts: Document texts
        titles: Document titles
        output_dir: Output directory
        embedding_model_name: Name of embedding model
        generate_visualization: Whether to generate visualization
        logger: Logger instance
    """
    logger.info("Saving results...")
    
    # Create output subdirectories
    model_dir = output_dir / "model"
    results_dir = output_dir / "results"
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save BERTopic model
    logger.info("Saving BERTopic model...")
    topic_model.save(
        str(model_dir / "bertopic_model"),
        serialization="safetensors",
        save_ctfidf=True,
        save_embedding_model=embedding_model_name
    )
    
    # Save reduced embeddings
    logger.info("Saving reduced embeddings...")
    with open(results_dir / "reduced_embeddings.pickle", 'wb') as f:
        pickle.dump(reduced_embeddings, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    # Save representative documents
    logger.info("Saving representative documents...")
    with open(results_dir / "representative_docs.pickle", 'wb') as f:
        pickle.dump(topic_model.representative_docs_, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    # Save topic info
    logger.info("Saving topic information...")
    topic_info = topic_model.get_topic_info()
    topic_info.to_csv(results_dir / "topic_info.csv", index=False)
    
    # Save document-topic assignments
    logger.info("Saving document-topic assignments...")
    doc_topic_df = pd.DataFrame({
        'document_id': range(len(abstracts)),
        'title': titles,
        'text': abstracts,
        'topic': topics
    })
    doc_topic_df.to_csv(results_dir / "document_topics.csv", index=False)
    
    # Save topic details
    logger.info("Saving detailed topic information...")
    topic_details = {}
    for topic_id in set(topics):
        if topic_id != -1:
            topic_details[int(topic_id)] = {
                'label': topic_model.custom_labels_[int(topic_id)] if hasattr(topic_model, 'custom_labels_') else f"Topic_{topic_id}",
                'keywords': topic_model.get_topic(int(topic_id)),
                'count': int(sum(1 for t in topics if t == topic_id))
            }
    
    with open(results_dir / "topic_details.json", 'w') as f:
        json.dump(topic_details, f, indent=2)
    
    # Generate visualization if requested
    if generate_visualization:
        try:
            logger.info("Generating visualization...")
            viz_file = results_dir / "topic_visualization.html"
            fig = topic_model.visualize_documents(
                titles,
                reduced_embeddings=reduced_embeddings,
                hide_annotations=True,
                hide_document_hover=False,
                custom_labels=True
            )
            fig.write_html(str(viz_file))
            logger.info(f"Visualization saved to: {viz_file}")
        except Exception as e:
            logger.warning(f"Could not generate visualization: {e}")
    
    logger.info(f"All results saved to: {output_dir}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Topic Modeling with QWEN 2.5 and BERTopic for HPC",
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
        '--save-embeddings',
        action='store_true',
        help='Save computed embeddings for reuse'
    )
    parser.add_argument(
        '--load-embeddings',
        type=str,
        default=None,
        help='Path to pre-computed embeddings file'
    )
    parser.add_argument(
        '--no-visualization',
        action='store_true',
        help='Skip visualization generation'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for embedding computation (default: 32, recommended: 256-1024 for A100 80GB)'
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
    logger.info("Topic Modeling with QWEN 2.5 and BERTopic")
    logger.info("="*60)
    logger.info(f"Arguments: {vars(args)}")
    
    try:
        # Load data
        abstracts, titles, df_sample = load_data(
            args.input,
            args.sample_size,
            logger
        )
        
        # Initialize QWEN model
        generator = initialize_qwen_model('Qwen/Qwen2.5-7B-Instruct', logger)
        prompt = create_qwen_prompt()
        
        # Compute embeddings
        embeddings, embedding_model = compute_embeddings(
            abstracts,
            args.embedding_model,
            output_dir,
            args.save_embeddings,
            args.load_embeddings,
            args.batch_size,
            logger
        )
        
        # Train BERTopic
        topic_model, topics, reduced_embeddings = train_bertopic(
            abstracts,
            embeddings,
            embedding_model,
            generator,
            prompt,
            args.min_cluster_size,
            args.random_state,
            output_dir,
            logger
        )
        
        # Save results
        save_results(
            topic_model,
            topics,
            reduced_embeddings,
            abstracts,
            titles,
            output_dir,
            args.embedding_model,
            not args.no_visualization,
            logger
        )
        
        logger.info("="*60)
        logger.info("Topic modeling completed successfully!")
        logger.info(f"Results saved to: {output_dir}")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"Error during execution: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

