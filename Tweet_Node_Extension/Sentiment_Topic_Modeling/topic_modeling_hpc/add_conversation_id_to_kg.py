#!/usr/bin/env python3
"""
Add conversation_id from Nash dataset to KG dataset
Both datasets have the same rows, so we can merge by row index
"""

import pandas as pd
import sys
from pathlib import Path
from datetime import datetime

def add_conversation_id(nash_file: str, kg_file: str, output_file: str):
    """
    Add conversation_id column from Nash dataset to KG dataset.
    
    Args:
        nash_file: Path to Nash English-only CSV (source of conversation_id)
        kg_file: Path to KG dataset sorted CSV (target)
        output_file: Path to output CSV with conversation_id added
    """
    print("="*70)
    print("🔗 Adding conversation_id to KG Dataset")
    print("="*70)
    print(f"📂 Nash file (source):  {nash_file}")
    print(f"📂 KG file (target):    {kg_file}")
    print(f"📂 Output file:         {output_file}")
    print()
    
    # Check if files exist
    if not Path(nash_file).exists():
        print(f"❌ Error: Nash file not found: {nash_file}")
        sys.exit(1)
    
    if not Path(kg_file).exists():
        print(f"❌ Error: KG file not found: {kg_file}")
        sys.exit(1)
    
    print(f"⏰ Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    try:
        # Step 1: Load conversation_id from Nash dataset
        print("📊 Step 1: Loading conversation_id from Nash dataset...")
        print("⏳ Reading Nash file (this may take a moment for large files)...")
        
        # Read only the columns we need from Nash file
        nash_df = pd.read_csv(nash_file, usecols=['conversation_id'], low_memory=False)
        
        print(f"✓ Loaded {len(nash_df):,} rows from Nash file")
        print(f"  conversation_id column loaded")
        print()
        
        # Step 2: Load the KG dataset
        print("📊 Step 2: Loading KG dataset...")
        print("⏳ Reading KG file (this may take a moment for large files)...")
        
        kg_df = pd.read_csv(kg_file, low_memory=False)
        
        print(f"✓ Loaded {len(kg_df):,} rows from KG file")
        print(f"  Columns: {list(kg_df.columns)}")
        print()
        
        # Step 3: Verify row counts match
        print("📊 Step 3: Verifying row counts...")
        if len(nash_df) != len(kg_df):
            print(f"⚠️  WARNING: Row counts don't match!")
            print(f"   Nash file: {len(nash_df):,} rows")
            print(f"   KG file:   {len(kg_df):,} rows")
            print(f"   Difference: {abs(len(nash_df) - len(kg_df)):,} rows")
            print()
            response = input("Continue anyway? (y/n): ")
            if response.lower() != 'y':
                print("❌ Aborted by user")
                sys.exit(1)
        else:
            print(f"✓ Row counts match: {len(nash_df):,} rows")
        print()
        
        # Step 4: Add conversation_id to KG dataset
        print("📊 Step 4: Adding conversation_id column to KG dataset...")
        
        # Check if conversation_id already exists in KG
        if 'conversation_id' in kg_df.columns:
            print("⚠️  conversation_id column already exists in KG dataset")
            print("   It will be overwritten with values from Nash file")
        
        # Add conversation_id column (aligned by row index)
        kg_df['conversation_id'] = nash_df['conversation_id'].values
        
        print(f"✓ Added conversation_id column to KG dataset")
        print(f"  Total columns now: {len(kg_df.columns)}")
        print()
        
        # Step 5: Verify the merge
        print("📊 Step 5: Verifying merge...")
        print(f"  Sample conversation_id values (first 10):")
        print(f"  {list(kg_df['conversation_id'].head(10).values)}")
        print(f"  Non-null conversation_ids: {kg_df['conversation_id'].notna().sum():,}")
        print(f"  Null conversation_ids: {kg_df['conversation_id'].isna().sum():,}")
        print()
        
        # Step 6: Save the merged dataset
        print("📊 Step 6: Saving merged dataset...")
        print("⏳ Writing to file (this may take a moment)...")
        
        kg_df.to_csv(output_file, index=False)
        
        print(f"✓ Saved {len(kg_df):,} rows to: {output_file}")
        print()
        
        # Summary
        print("="*70)
        print("✅ SUCCESS!")
        print("="*70)
        print(f"Total rows:              {len(kg_df):,}")
        print(f"Columns added:           conversation_id")
        print(f"Total columns:           {len(kg_df.columns)}")
        print(f"Non-null conversation_ids: {kg_df['conversation_id'].notna().sum():,}")
        print()
        print(f"📁 Output file: {output_file}")
        print(f"⏰ Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*70)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    # Configuration
    NASH_FILE = "/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/tweet_attributes_final_by_Nash_english_only.csv"
    KG_FILE = "/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/kg_dataset_final_sorted.csv"
    OUTPUT_FILE = "/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/kg_dataset_final_with_conversation_id.csv"
    
    # Allow command-line override
    if len(sys.argv) >= 4:
        NASH_FILE = sys.argv[1]
        KG_FILE = sys.argv[2]
        OUTPUT_FILE = sys.argv[3]
    
    add_conversation_id(NASH_FILE, KG_FILE, OUTPUT_FILE)
