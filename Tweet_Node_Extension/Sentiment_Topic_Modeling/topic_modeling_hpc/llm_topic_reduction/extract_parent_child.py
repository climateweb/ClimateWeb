#!/usr/bin/env python3
"""
Fast extraction of parent-child topic relationships from merge history.
No tree building, no visualization - just a simple CSV output.
"""

import json
import pandas as pd
from pathlib import Path


def extract_parent_child(output_dir: str):
    """Extract parent-child relationships - very fast version"""
    
    output_dir = Path(output_dir)
    merge_history_path = output_dir / "results" / "merge_history.jsonl"
    
    # Load merge history
    relationships = []
    with open(merge_history_path) as f:
        for line in f:
            if line.strip():
                m = json.loads(line)
                merged = m.get('merged', [])
                parent = m.get('into')
                iteration = m.get('iter', 0)
                
                if len(merged) == 2:
                    t1, t2 = merged
                    child = t2 if t1 == parent else t1
                    relationships.append({
                        'child_topic': child,
                        'parent_topic': parent,
                        'merge_iteration': iteration
                    })
    
    # Create DataFrame
    df = pd.DataFrame(relationships)
    
    # Save to CSV
    output_path = output_dir / "results" / "parent_child_relationships.csv"
    df.to_csv(output_path, index=False)
    
    print(f"✅ Extracted {len(df)} parent-child relationships")
    print(f"📄 Saved to: {output_path}")
    
    return df


if __name__ == "__main__":
    import sys
    extract_parent_child(sys.argv[1] if len(sys.argv) > 1 else "output/qwen_30b_enriched")
