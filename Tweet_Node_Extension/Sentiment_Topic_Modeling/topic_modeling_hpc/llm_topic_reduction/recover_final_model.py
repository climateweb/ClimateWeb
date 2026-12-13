#!/usr/bin/env python3
"""
Recovery script to finalize the LLM topic reduction model.

The main job completed all merges (reached 50 topics) but crashed at the 
final c-TF-IDF recalculation step due to a length mismatch.

This script:
1. Loads the last model checkpoint
2. Replays merges from the merge history to get to 50 topics
3. Validates lengths and runs update_topics() correctly
4. Saves the final model
"""

import argparse
import json
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add parent directory for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from bertopic import BERTopic


def load_merge_history(output_dir: Path):
    """Load merge history from JSONL file"""
    history_file = output_dir / "results" / "merge_history.jsonl"
    merges = []
    with open(history_file, 'r') as f:
        for line in f:
            merges.append(json.loads(line.strip()))
    return merges


def find_best_model_checkpoint(output_dir: Path):
    """Find the model checkpoint closest to (but above) 50 topics"""
    models_dir = output_dir / "checkpoints" / "models"
    checkpoints = list(models_dir.glob("model_*topics"))
    
    if not checkpoints:
        raise FileNotFoundError("No model checkpoints found!")
    
    # Get checkpoint with fewest topics >= 50
    valid_checkpoints = []
    for cp in checkpoints:
        n_topics = int(cp.name.split('_')[1].replace('topics', ''))
        if n_topics >= 50:
            valid_checkpoints.append((n_topics, cp))
    
    if not valid_checkpoints:
        # Just get the one closest to 50
        valid_checkpoints = [(int(cp.name.split('_')[1].replace('topics', '')), cp) for cp in checkpoints]
    
    valid_checkpoints.sort(key=lambda x: x[0])
    return valid_checkpoints[0][1] / "bertopic_model"


def main():
    parser = argparse.ArgumentParser(description="Recover and finalize LLM topic reduction model")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory with checkpoints")
    parser.add_argument("--documents", type=str, required=True, help="Path to documents CSV")
    parser.add_argument("--text-column", type=str, default="text", help="Column name for text")
    parser.add_argument("--target-topics", type=int, default=50, help="Target number of topics")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    
    # Load documents - use the FILTERED document file that matches the model
    print(f"Loading documents from {args.documents}...")
    df = pd.read_csv(args.documents)
    documents = df[args.text_column].tolist()
    print(f"✓ Loaded {len(documents):,} documents")
    
    # Load merge history
    print(f"\nLoading merge history...")
    merges = load_merge_history(output_dir)
    print(f"✓ Found {len(merges)} merges in history")
    
    # Find best checkpoint
    print(f"\nFinding model checkpoint...")
    model_path = find_best_model_checkpoint(output_dir)
    print(f"✓ Using checkpoint: {model_path}")
    
    # Load model (BERTopic v0.17.3 workaround: cd to model dir, load ".")
    print(f"\nLoading BERTopic model...")
    original_dir = os.getcwd()
    try:
        os.chdir(model_path)  # cd into bertopic_model directory itself
        topic_model = BERTopic.load(".")
    finally:
        os.chdir(original_dir)  # Always restore original directory
    
    n_topics = len(topic_model.get_topics()) - 1
    n_assignments = len(topic_model.topics_)
    print(f"✓ Model loaded: {n_topics} topics, {n_assignments:,} topic assignments")
    
    # Validate
    if n_assignments != len(documents):
        print(f"❌ Length mismatch: {n_assignments:,} assignments vs {len(documents):,} documents")
        print("This model checkpoint has corrupted topic assignments.")
        print("Will need to load original model and replay ALL merges...")
        return 1
    
    # Find merges to replay
    merges_to_replay = [m for m in merges if m['topics_left'] < n_topics and m['topics_left'] >= args.target_topics]
    merges_to_replay.sort(key=lambda x: x['iter'])
    
    print(f"\nNeed to replay {len(merges_to_replay)} merges to reach {args.target_topics} topics")
    
    if merges_to_replay:
        print("Replaying merges...")
        for m in merges_to_replay:
            topic_a, topic_b = m['merged']
            # Merge topic_a into topic_b
            topic_model.topics_ = [topic_b if t == topic_a else t for t in topic_model.topics_]
            
            # Update topic_representations_
            topics_dict = topic_model.get_topics()
            if topic_a in topics_dict:
                del topics_dict[topic_a]
                topic_model.topic_representations_ = topics_dict
        
        current_topics = len(topic_model.get_topics()) - 1
        print(f"✓ After replay: {current_topics} topics")
    else:
        current_topics = n_topics
        print(f"✓ No merges to replay, already at {current_topics} topics")
    
    # Validate lengths before update_topics
    print(f"\nValidating lengths...")
    print(f"  Documents: {len(documents):,}")
    print(f"  Topic assignments: {len(topic_model.topics_):,}")
    
    if len(documents) != len(topic_model.topics_):
        print(f"❌ Length mismatch still present!")
        return 1
    
    # Run update_topics
    print(f"\n📊 Recalculating c-TF-IDF for final topics...")
    topic_model.update_topics(documents, n_gram_range=(1, 1))
    print(f"✓ c-TF-IDF updated successfully!")
    
    # Get final topic count
    final_topics = len(topic_model.get_topics()) - 1
    print(f"\n✅ Final model has {final_topics} topics")
    
    # Save final model
    final_dir = output_dir / "final_model"
    final_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nSaving final model to {final_dir}...")
    topic_model.save(str(final_dir / "bertopic_model"), serialization="safetensors", save_ctfidf=True)
    print(f"✓ Model saved!")
    
    # Save topic info
    topic_info = topic_model.get_topic_info()
    topic_info.to_csv(final_dir / "topic_info.csv", index=False)
    print(f"✓ Topic info saved: {len(topic_info)} rows")
    
    # Save document-topic assignments
    doc_topics_df = pd.DataFrame({
        "document_id": range(len(documents)),
        "topic": topic_model.topics_,
    })
    doc_topics_df.to_csv(final_dir / "document_topics.csv", index=False)
    print(f"✓ Document topics saved: {len(doc_topics_df):,} rows")
    
    # Save metadata
    metadata = {
        "target_topics": args.target_topics,
        "final_topics": final_topics,
        "total_merges": len(merges),
        "documents_count": len(documents),
    }
    with open(final_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n🎉 Recovery complete!")
    print(f"   Final topics: {final_topics}")
    print(f"   Output: {final_dir}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
