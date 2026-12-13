#!/usr/bin/env python3
"""
Calculate coherence scores for completed experiments
Run this after all outlier reduction experiments are done
"""

import json
import logging
from pathlib import Path
from typing import Optional
from bertopic import BERTopic
import pickle
import os
import gc

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def load_abstracts(abstracts_path):
    """Load abstracts from pickle file."""
    logger.info(f"Loading abstracts from {abstracts_path}...")
    with open(abstracts_path, 'rb') as f:
        abstracts = pickle.load(f)
    logger.info(f"✓ Loaded {len(abstracts):,} abstracts")
    return abstracts


def calculate_coherence(topic_model: BERTopic, abstracts: list, top_n: int = 10) -> Optional[float]:
    """Calculate CV coherence score."""
    try:
        from gensim.models.coherencemodel import CoherenceModel
        from gensim.corpora import Dictionary
        
        # Get number of available CPUs
        n_processes = int(os.environ.get('OMP_NUM_THREADS', 76))
        
        # Get topics
        topics = topic_model.get_topics()
        if not topics or len(topics) == 0:
            logger.warning("No topics found in model")
            return None
        
        # Prepare topic keywords
        topic_keywords = []
        for topic_id in sorted(topics.keys()):
            if topic_id != -1:  # Skip outlier topic
                words = [word for word, _ in topic_model.get_topic(topic_id)[:top_n]]
                if len(words) >= 2:
                    topic_keywords.append(words)
        
        if len(topic_keywords) == 0:
            logger.warning("No valid topics for coherence")
            return None
        
        logger.info(f"Calculating coherence for {len(topic_keywords)} topics...")
        
        # Sample abstracts to reduce memory usage (use 500k documents)
        import random
        sample_size = min(500000, len(abstracts))
        if len(abstracts) > sample_size:
            logger.info(f"Sampling {sample_size:,} documents from {len(abstracts):,}")
            sampled_abstracts = random.sample(abstracts, sample_size)
        else:
            sampled_abstracts = abstracts
        
        # Tokenize documents
        logger.info("Tokenizing documents...")
        texts = [doc.lower().split() for doc in sampled_abstracts if isinstance(doc, str) and len(doc.strip()) > 0]
        
        if len(texts) == 0:
            logger.warning("No valid documents")
            return None
        
        logger.info(f"Using {len(texts):,} documents...")
        
        # Create dictionary
        logger.info("Creating dictionary...")
        dictionary = Dictionary(texts)
        dictionary.filter_extremes(no_below=5, no_above=0.5, keep_n=None)
        logger.info(f"Dictionary size: {len(dictionary)}")
        
        # Filter topics
        filtered_topics = []
        for topic_words in topic_keywords:
            filtered_words = [w for w in topic_words if w in dictionary.token2id]
            if len(filtered_words) >= 2:
                filtered_topics.append(filtered_words)
        
        if len(filtered_topics) == 0:
            logger.warning("No valid topics after filtering")
            return None
        
        logger.info(f"Computing coherence for {len(filtered_topics)} topics ({n_processes} processes)...")
        
        # Calculate coherence
        coherence_model = CoherenceModel(
            topics=filtered_topics,
            texts=texts,
            dictionary=dictionary,
            coherence='c_v',
            processes=min(n_processes, 32)  # Limit to 32 processes to save memory
        )
        
        score = coherence_model.get_coherence()
        logger.info(f"✓ Coherence: {score:.4f}")
        
        # Clean up
        del texts, dictionary, coherence_model, filtered_topics
        gc.collect()
        
        return score
        
    except Exception as e:
        logger.error(f"Coherence error: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return None


def process_experiment(exp_dir: Path, abstracts: list) -> bool:
    """Calculate coherence for one experiment and update metadata."""
    
    exp_name = exp_dir.name
    metadata_file = exp_dir / "metadata.json"
    model_dir = exp_dir / "model" / "bertopic_model"
    
    # Check if already has coherence
    if metadata_file.exists():
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        if metadata.get('cv_coherence') is not None:
            logger.info(f"✓ {exp_name}: Already has coherence ({metadata['cv_coherence']:.4f})")
            return True
    else:
        logger.warning(f"❌ {exp_name}: No metadata.json found")
        return False
    
    # Load model
    logger.info(f"📊 {exp_name}: Loading model...")
    try:
        topic_model = BERTopic.load(str(model_dir))
    except Exception as e:
        logger.error(f"❌ {exp_name}: Failed to load model - {e}")
        return False
    
    # Calculate coherence
    logger.info(f"📊 {exp_name}: Calculating coherence...")
    coherence = calculate_coherence(topic_model, abstracts)
    
    # Clean up model
    del topic_model
    gc.collect()
    
    # Update metadata
    if coherence is not None:
        metadata['cv_coherence'] = coherence
        
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"✅ {exp_name}: Coherence = {coherence:.4f} (saved)")
        return True
    else:
        logger.warning(f"⚠️  {exp_name}: Coherence calculation failed")
        return False


def main():
    """Process all experiments."""
    
    workspace = Path(f"/pfs/work9/workspace/scratch/{os.environ.get('USER', '<your_username>')}-topic_modeling_data")
    experiments_dir = workspace / "topic_modeling_hpc" / "experiments"
    abstracts_path = workspace / "topic_modeling_hpc" / "bertopic_run" / "intermediate" / "abstracts.pickle"
    
    logger.info("╔════════════════════════════════════════════════════════════════════╗")
    logger.info("║          Batch Coherence Calculation for Experiments               ║")
    logger.info("╚════════════════════════════════════════════════════════════════════╝")
    logger.info("")
    
    # Load abstracts once
    abstracts = load_abstracts(abstracts_path)
    logger.info("")
    
    # Find all experiment directories
    exp_dirs = sorted([d for d in experiments_dir.glob("exp*") if d.is_dir()])
    
    logger.info(f"Found {len(exp_dirs)} experiments")
    logger.info("")
    
    # Process each experiment
    success_count = 0
    fail_count = 0
    
    for i, exp_dir in enumerate(exp_dirs, 1):
        logger.info(f"{'='*70}")
        logger.info(f"Processing {i}/{len(exp_dirs)}: {exp_dir.name}")
        logger.info(f"{'='*70}")
        
        result = process_experiment(exp_dir, abstracts)
        
        if result:
            # Check if it was calculated or skipped
            metadata_file = exp_dir / "metadata.json"
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            
            if metadata.get('cv_coherence') is not None:
                success_count += 1
        else:
            fail_count += 1
        
        logger.info("")
    
    # Summary
    logger.info("════════════════════════════════════════════════════════════════")
    logger.info("📊 SUMMARY")
    logger.info("════════════════════════════════════════════════════════════════")
    logger.info(f"Total experiments: {len(exp_dirs)}")
    logger.info(f"With coherence:    {success_count}")
    logger.info(f"Failed:            {fail_count}")
    logger.info("════════════════════════════════════════════════════════════════")
    logger.info("")
    
    if success_count == len(exp_dirs):
        logger.info("✅ All experiments have coherence scores!")
        logger.info("")
        logger.info("Next step: Create comparison table")
        logger.info("  python create_comparison_table.py")
    else:
        logger.info(f"⚠️  {fail_count} experiments missing coherence scores")
    
    return True


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
