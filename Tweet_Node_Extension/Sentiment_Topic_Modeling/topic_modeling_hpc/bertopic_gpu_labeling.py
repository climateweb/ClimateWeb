# Version 0.1.0
#!/usr/bin/env python3
"""
BERTopic Phase 2: GPU-Based LLM Topic Labeling
===============================================
Optimized for HPC/SLURM batch job execution on GPU nodes

This script performs LLM-based topic labeling:
- Loads intermediate results from CPU phase (bertopic_cpu.py)
- Initializes QWEN 2.5 7B model on GPU
- Generates high-quality topic labels using LLM
- Updates BERTopic model with LLM labels
- Saves final results and visualizations

Prerequisites: Run Phase 1 (bertopic_cpu.py) on CPU nodes first.
"""

import argparse
import logging
import sys
import pickle
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
import numpy as np
import torch
import transformers
from transformers import BitsAndBytesConfig
from bertopic import BERTopic
from bertopic.representation import TextGeneration


# ========== Helper Functions ==========

def setup_logging(output_dir: Path, log_level: str = "INFO") -> logging.Logger:
    """Setup logging to both file and console."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"bertopic_gpu_{timestamp}.log"
    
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


def load_intermediate_results(input_dir: Path, logger: logging.Logger) -> Dict[str, Any]:
    """
    Load intermediate results from CPU phase.
    
    Args:
        input_dir: Directory containing CPU phase output
        logger: Logger instance
        
    Returns:
        Dictionary containing all intermediate data
    """
    logger.info(f"Loading intermediate results from: {input_dir}")
    
    intermediate_dir = input_dir / "intermediate"
    model_dir = input_dir / "model"
    
    if not intermediate_dir.exists():
        raise FileNotFoundError(f"Intermediate directory not found: {intermediate_dir}")
    
    results = {}
    
    # Load metadata
    metadata_file = intermediate_dir / "metadata.json"
    if metadata_file.exists():
        with open(metadata_file, 'r') as f:
            results['metadata'] = json.load(f)
        logger.info(f"Loaded metadata: {results['metadata']['n_documents']:,} documents, "
                   f"{results['metadata']['n_topics']} topics")
    
    # Load topics
    topics_file = intermediate_dir / "topics.npy"
    if topics_file.exists():
        results['topics'] = np.load(topics_file)
        logger.info(f"Loaded topics array: shape {results['topics'].shape}")
    
    # Load reduced embeddings
    embeddings_file = intermediate_dir / "reduced_embeddings.pickle"
    if embeddings_file.exists():
        with open(embeddings_file, 'rb') as f:
            results['reduced_embeddings'] = pickle.load(f)
        logger.info(f"Loaded reduced embeddings: shape {results['reduced_embeddings'].shape}")
    
    # Load abstracts and titles
    abstracts_file = intermediate_dir / "abstracts.pickle"
    if abstracts_file.exists():
        with open(abstracts_file, 'rb') as f:
            results['abstracts'] = pickle.load(f)
        logger.info(f"Loaded abstracts: {len(results['abstracts']):,} documents")
    
    titles_file = intermediate_dir / "titles.pickle"
    if titles_file.exists():
        with open(titles_file, 'rb') as f:
            results['titles'] = pickle.load(f)
    
    # Load representative documents
    repr_docs_file = intermediate_dir / "representative_docs.pickle"
    if repr_docs_file.exists():
        with open(repr_docs_file, 'rb') as f:
            results['representative_docs'] = pickle.load(f)
        logger.info(f"Loaded representative documents for {len(results['representative_docs'])} topics")
    
    # Load BERTopic model
    model_path = model_dir / "bertopic_model"
    if model_path.exists():
        logger.info(f"Loading BERTopic model from: {model_path}")
        results['topic_model'] = BERTopic.load(str(model_path))
        logger.info("BERTopic model loaded successfully")
    else:
        raise FileNotFoundError(f"BERTopic model not found: {model_path}")
    
    # Load embeddings for KeyBERT (if needed)
    full_embeddings_file = input_dir / "embeddings.npy"
    if full_embeddings_file.exists():
        results['embeddings'] = np.load(full_embeddings_file)
        logger.info(f"Loaded full embeddings: shape {results['embeddings'].shape}")
    
    return results


def initialize_qwen_model(model_id: str, logger: logging.Logger) -> transformers.Pipeline:
    """
    Initialize QWEN 2.5 model on GPU with error handling.
    
    Args:
        model_id: HuggingFace model ID
        logger: Logger instance
        
    Returns:
        Text generation pipeline
    """
    logger.info(f"Initializing QWEN model: {model_id}")
    
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires a GPU.")
    
    device = f'cuda:{torch.cuda.current_device()}'
    logger.info(f"Using device: {device}")
    logger.info(f"GPU: {torch.cuda.get_device_name()}")
    logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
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


def generate_llm_labels(
    topic_model: BERTopic,
    generator: transformers.Pipeline,
    prompt: str,
    logger: logging.Logger
) -> List[str]:
    """
    Generate LLM-based topic labels.
    
    Args:
        topic_model: Trained BERTopic model
        generator: QWEN text generation pipeline
        prompt: Prompt template
        logger: Logger instance
        
    Returns:
        List of topic labels
    """
    logger.info("Generating LLM-based topic labels...")
    
    # Create TextGeneration representation model
    qwen_repr = TextGeneration(generator, prompt=prompt)
    
    # Get topic information
    topic_info = topic_model.get_topic_info()
    topics_to_label = [t for t in topic_info['Topic'].tolist() if t != -1]
    
    logger.info(f"Generating labels for {len(topics_to_label)} topics...")
    
    # Update representation model
    topic_model.update_topics(
        topic_model.original_documents_ if hasattr(topic_model, 'original_documents_') else None,
        representation_model=qwen_repr
    )
    
    # Extract labels from QWEN output
    qwen_labels = []
    topic_representations = topic_model.get_topics(full=True)
    
    if "TextGeneration" in topic_representations:
        for topic_id in sorted(topic_representations["TextGeneration"].keys()):
            label_data = topic_representations["TextGeneration"][topic_id]
            if label_data and len(label_data) > 0:
                label = label_data[0][0]
                label = label.split("\n")[0].strip()
                label = label.rstrip('.,;:')
                qwen_labels.append(label)
            else:
                qwen_labels.append(f"Topic_{topic_id}")
    else:
        # Fallback: generate labels manually for each topic
        logger.info("Using fallback label generation...")
        for topic_id in topics_to_label:
            topic_words = topic_model.get_topic(topic_id)
            if topic_words:
                keywords = ", ".join([word for word, _ in topic_words[:10]])
                
                # Get representative docs
                repr_docs = topic_model.representative_docs_.get(topic_id, [])[:3]
                docs_text = "\n".join([f"- {doc[:200]}..." if len(doc) > 200 else f"- {doc}" 
                                       for doc in repr_docs])
                
                # Generate label
                filled_prompt = prompt.replace("[DOCUMENTS]", docs_text).replace("[KEYWORDS]", keywords)
                
                try:
                    output = generator(filled_prompt, max_new_tokens=50, do_sample=False)
                    label = output[0]['generated_text'].split("<|im_start|>assistant\n")[-1]
                    label = label.split("<|im_end|>")[0].strip()
                    label = label.split("\n")[0].strip()
                    label = label.rstrip('.,;:')
                    qwen_labels.append(label)
                    logger.debug(f"Topic {topic_id}: {label}")
                except Exception as e:
                    logger.warning(f"Error generating label for topic {topic_id}: {e}")
                    qwen_labels.append(f"Topic_{topic_id}")
            else:
                qwen_labels.append(f"Topic_{topic_id}")
    
    logger.info(f"Generated {len(qwen_labels)} topic labels")
    return qwen_labels


def save_final_results(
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
    Save final results with LLM labels.
    
    Args:
        topic_model: BERTopic model with LLM labels
        topics: Topic assignments
        reduced_embeddings: 2D embeddings for visualization
        abstracts: Document texts
        titles: Document titles
        output_dir: Output directory
        embedding_model_name: Name of embedding model
        generate_visualization: Whether to generate visualization
        logger: Logger instance
    """
    logger.info("Saving final results with LLM labels...")
    
    # Create output subdirectories
    model_dir = output_dir / "model_final"
    results_dir = output_dir / "results"
    
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save final BERTopic model
    logger.info("Saving final BERTopic model...")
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
    
    # Save topic info (final with LLM labels)
    logger.info("Saving final topic information...")
    topic_info = topic_model.get_topic_info()
    topic_info.to_csv(results_dir / "topic_info.csv", index=False)
    
    # Save document-topic assignments (update with labels)
    logger.info("Saving document-topic assignments...")
    doc_topic_df = pd.DataFrame({
        'document_id': range(len(abstracts)),
        'title': titles,
        'text': abstracts,
        'topic': topics
    })
    
    # Add topic labels
    if hasattr(topic_model, 'custom_labels_') and topic_model.custom_labels_:
        label_map = {i: label for i, label in enumerate(topic_model.custom_labels_)}
        label_map[-1] = "Outlier"
        doc_topic_df['topic_label'] = doc_topic_df['topic'].map(label_map)
    
    doc_topic_df.to_csv(results_dir / "document_topics.csv", index=False)
    
    # Save topic details
    logger.info("Saving detailed topic information...")
    topic_details = {}
    for topic_id in set(topics):
        if topic_id != -1:
            topic_details[int(topic_id)] = {
                'label': topic_model.custom_labels_[int(topic_id)] if hasattr(topic_model, 'custom_labels_') and topic_model.custom_labels_ else f"Topic_{topic_id}",
                'keywords': topic_model.get_topic(int(topic_id)),
                'count': int(sum(1 for t in topics if t == topic_id))
            }
    
    with open(results_dir / "topic_details.json", 'w') as f:
        json.dump(topic_details, f, indent=2)
    
    # Update metadata
    metadata = {
        'embedding_model': embedding_model_name,
        'n_documents': len(abstracts),
        'n_topics': len(set(topics)) - (1 if -1 in topics else 0),
        'n_outliers': sum(1 for t in topics if t == -1),
        'gpu_phase_completed': datetime.now().isoformat(),
        'output_dir': str(output_dir)
    }
    with open(results_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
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
            
            # Additional visualizations
            logger.info("Generating additional visualizations...")
            
            # Topic hierarchy
            try:
                fig_hierarchy = topic_model.visualize_hierarchy(custom_labels=True)
                fig_hierarchy.write_html(str(results_dir / "topic_hierarchy.html"))
            except Exception as e:
                logger.warning(f"Could not generate hierarchy visualization: {e}")
            
            # Topic barchart
            try:
                fig_barchart = topic_model.visualize_barchart(custom_labels=True, top_n_topics=20)
                fig_barchart.write_html(str(results_dir / "topic_barchart.html"))
            except Exception as e:
                logger.warning(f"Could not generate barchart visualization: {e}")
                
        except Exception as e:
            logger.warning(f"Could not generate visualization: {e}")
    
    logger.info(f"Final results saved to: {output_dir}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="BERTopic Phase 2: GPU-Based LLM Topic Labeling",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        '--input-dir',
        type=str,
        required=True,
        help='Input directory containing CPU phase output'
    )
    
    # Optional arguments
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory (defaults to input-dir)'
    )
    parser.add_argument(
        '--llm-model',
        type=str,
        default='Qwen/Qwen2.5-7B-Instruct',
        help='LLM model for topic labeling'
    )
    parser.add_argument(
        '--no-visualization',
        action='store_true',
        help='Skip visualization generation'
    )
    parser.add_argument(
        '--log-level',
        type=str,
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Logging level'
    )
    
    args = parser.parse_args()
    
    # Set output directory
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(output_dir, args.log_level)
    logger.info("="*60)
    logger.info("BERTopic Phase 2: GPU-Based LLM Topic Labeling")
    logger.info("="*60)
    logger.info(f"Input directory: {input_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"LLM model: {args.llm_model}")
    
    try:
        # Load intermediate results from CPU phase
        data = load_intermediate_results(input_dir, logger)
        
        topic_model = data['topic_model']
        topics = data['topics']
        reduced_embeddings = data['reduced_embeddings']
        abstracts = data['abstracts']
        titles = data['titles']
        metadata = data['metadata']
        
        # Initialize QWEN model on GPU
        generator = initialize_qwen_model(args.llm_model, logger)
        prompt = create_qwen_prompt()
        
        # Generate LLM-based topic labels
        qwen_labels = generate_llm_labels(topic_model, generator, prompt, logger)
        
        # Set topic labels
        topic_model.set_topic_labels(qwen_labels)
        logger.info(f"Set {len(qwen_labels)} topic labels from LLM")
        
        # Save final results
        save_final_results(
            topic_model,
            topics,
            reduced_embeddings,
            abstracts,
            titles,
            output_dir,
            metadata['embedding_model'],
            not args.no_visualization,
            logger
        )
        
        logger.info("="*60)
        logger.info("GPU Phase completed successfully!")
        logger.info(f"Final results saved to: {output_dir}")
        logger.info("="*60)
        
        # Print summary
        logger.info("\nTopic Summary:")
        topic_info = topic_model.get_topic_info()
        for _, row in topic_info.head(10).iterrows():
            if row['Topic'] != -1:
                label = topic_model.custom_labels_[row['Topic']] if hasattr(topic_model, 'custom_labels_') else f"Topic_{row['Topic']}"
                logger.info(f"  Topic {row['Topic']}: {label} ({row['Count']} docs)")
        
    except Exception as e:
        logger.error(f"Error during execution: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

