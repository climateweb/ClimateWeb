#!/usr/bin/env python3
"""
Verify Outlier Reduction Results
=================================
Analyze the outlier reduction results to check if 0 outliers is correct or suspicious.
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

def main():
    # Find the document_topics.csv file
    base_path = Path(__file__).parent / "output_with_outlier_reduction"
    
    # Try different possible paths
    possible_paths = [
        base_path / "document_topics.csv",
        base_path / "Tweet_Node_Extension" / "Sentiment_Topic_Modeling" / "topic_modeling_hpc" / "output_with_outlier_reduction" / "document_topics.csv",
        base_path / "results" / "document_topics.csv",
    ]
    
    csv_path = None
    for path in possible_paths:
        if path.exists():
            csv_path = path
            break
    
    if csv_path is None:
        print("❌ Could not find document_topics.csv")
        print("Searched in:")
        for p in possible_paths:
            print(f"   {p}")
        sys.exit(1)
    
    print(f"📂 Found file: {csv_path}")
    print(f"📊 Loading CSV (this may take a moment for 2.2M rows)...")
    
    try:
        # Read just the topic columns first for quick analysis
        df = pd.read_csv(csv_path, usecols=['topic_original', 'topic_after_reduction'])
        
        print(f"\n✅ Total documents: {len(df):,}")
        print(f"📊 Original outliers: {(df['topic_original'] == -1).sum():,}")
        print(f"📊 After reduction outliers: {(df['topic_after_reduction'] == -1).sum():,}")
        
        # Check if any outliers remain
        remaining_outliers = (df['topic_after_reduction'] == -1).sum()
        original_outliers = (df['topic_original'] == -1).sum()
        
        print(f"\n{'='*70}")
        print(f"🔍 VERIFICATION RESULTS")
        print(f"{'='*70}")
        
        if remaining_outliers == 0:
            print(f"\n⚠️  WARNING: 0 outliers remaining!")
            print(f"   Original outliers: {original_outliers:,} ({(original_outliers/len(df)*100):.1f}%)")
            print(f"   After reduction: {remaining_outliers:,} (0.0%)")
            print(f"\n   This is SUSPICIOUS because:")
            print(f"   • The embeddings strategy may have been too aggressive")
            print(f"   • Some documents may have been forced into topics they don't belong to")
            print(f"   • Real outliers should exist in any large dataset")
        else:
            print(f"\n✅ {remaining_outliers:,} outliers remain ({(remaining_outliers/len(df)*100):.1f}%)")
            print(f"   This is more reasonable!")
        
        # Check reassignments
        reassigned = df[df['topic_original'] == -1]
        print(f"\n🔄 Reassignment Statistics:")
        print(f"   Documents reassigned: {len(reassigned):,}")
        print(f"   Unique topics assigned to: {reassigned['topic_after_reduction'].nunique():,}")
        
        # Check topic distribution
        topic_counts = df['topic_after_reduction'].value_counts()
        print(f"\n📈 Topic Size Distribution (after reduction):")
        print(f"   Total topics: {len(topic_counts)}")
        print(f"   Topics with < 10 docs: {(topic_counts < 10).sum()}")
        print(f"   Topics with < 50 docs: {(topic_counts < 50).sum()}")
        print(f"   Topics with < 100 docs: {(topic_counts < 100).sum()}")
        print(f"   Smallest topic size: {topic_counts.min()}")
        print(f"   Largest topic size: {topic_counts.max():,}")
        print(f"   Mean topic size: {topic_counts.mean():.1f} docs")
        print(f"   Median topic size: {topic_counts.median():.1f} docs")
        
        # Check for suspiciously small topics (might indicate forced assignments)
        very_small_topics = (topic_counts < 10).sum()
        if very_small_topics > 0:
            print(f"\n⚠️  {very_small_topics} topics have < 10 documents")
            print(f"   This might indicate forced assignments from outlier reduction")
        
        # Sample some reassigned documents if we have the full CSV
        print(f"\n🔍 Checking if we can sample reassigned documents...")
        try:
            df_full = pd.read_csv(csv_path, nrows=1000)  # Just read first 1000 for sampling
            reassigned_sample = df_full[df_full['topic_original'] == -1]
            if len(reassigned_sample) > 0:
                print(f"\n📝 Sample Reassigned Documents (first 3):")
                for idx, row in reassigned_sample.head(3).iterrows():
                    topic = row['topic_after_reduction']
                    text_preview = str(row.get('text', 'N/A'))[:100] if 'text' in row else 'N/A'
                    print(f"   Topic {topic}: {text_preview}...")
        except Exception as e:
            print(f"   (Could not load text column: {e})")
        
        print(f"\n{'='*70}")
        print(f"💡 RECOMMENDATION:")
        print(f"{'='*70}")
        if remaining_outliers == 0:
            print(f"   Consider re-running with SKIP_EMBEDDINGS=true")
            print(f"   This will use only c-TF-IDF (threshold=0.05) which should leave ~200K outliers")
            print(f"   This is more conservative and likely more accurate.")
        else:
            print(f"   Results look reasonable. {remaining_outliers:,} outliers remain.")
        print()
        
    except Exception as e:
        print(f"❌ Error analyzing file: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

