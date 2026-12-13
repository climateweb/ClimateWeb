#!/usr/bin/env python3
"""
Filter Nash CSV to English-only tweets using DuckDB
Based on bertopic_h100_optimized.py filtering logic
"""

import duckdb
import sys
from pathlib import Path
from datetime import datetime

def filter_english_only(input_file: str, output_file: str):
    """
    Filter CSV to English-only rows using DuckDB for speed.
    
    Args:
        input_file: Path to input CSV
        output_file: Path to output CSV
    """
    print("="*70)
    print("🌍 Filtering Nash CSV for English-only tweets")
    print("="*70)
    print(f"📂 Input:  {input_file}")
    print(f"📂 Output: {output_file}")
    print()
    
    # Check if input exists
    if not Path(input_file).exists():
        print(f"❌ Error: Input file not found: {input_file}")
        sys.exit(1)
    
    print(f"⏰ Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    try:
        # Connect to DuckDB (in-memory for speed)
        print("🦆 Initializing DuckDB...")
        conn = duckdb.connect(database=':memory:', read_only=False)
        
        # Set parallel processing (use all CPU cores)
        conn.execute("SET threads TO 8")
        print("✓ DuckDB initialized with 8 threads")
        print()
        
        # Step 1: Count total rows
        print("📊 Step 1: Counting total rows...")
        total_count = conn.execute(
            f"SELECT COUNT(*) FROM read_csv_auto('{input_file}', parallel=true)"
        ).fetchone()[0]
        print(f"✓ Total rows: {total_count:,}")
        print()
        
        # Step 2: Check if 'language' column exists
        print("📊 Step 2: Checking columns...")
        columns_query = f"SELECT * FROM read_csv_auto('{input_file}', parallel=true) LIMIT 1"
        sample_df = conn.execute(columns_query).fetchdf()
        
        if 'language' not in sample_df.columns:
            print(f"❌ Error: 'language' column not found in CSV")
            print(f"Available columns: {list(sample_df.columns)}")
            conn.close()
            sys.exit(1)
        
        print(f"✓ Found 'language' column")
        print(f"  Total columns: {len(sample_df.columns)}")
        print()
        
        # Step 3: Count English rows
        print("📊 Step 3: Counting English rows...")
        en_count = conn.execute(
            f"SELECT COUNT(*) FROM read_csv_auto('{input_file}', parallel=true) WHERE language = 'en'"
        ).fetchone()[0]
        print(f"✓ English rows: {en_count:,} ({en_count/total_count*100:.2f}%)")
        print()
        
        # Step 4: Filter and export
        print("📊 Step 4: Filtering and exporting English-only rows...")
        print("⏳ This may take a few minutes for large files...")
        
        # Use DuckDB's COPY TO for fast export
        export_query = f"""
        COPY (
            SELECT * 
            FROM read_csv_auto('{input_file}', parallel=true) 
            WHERE language = 'en'
        ) TO '{output_file}' (HEADER, DELIMITER ',')
        """
        
        conn.execute(export_query)
        print(f"✓ Exported {en_count:,} English rows to: {output_file}")
        print()
        
        # Close connection
        conn.close()
        
        # Summary
        print("="*70)
        print("✅ SUCCESS!")
        print("="*70)
        print(f"Total rows:    {total_count:,}")
        print(f"English rows:  {en_count:,} ({en_count/total_count*100:.2f}%)")
        print(f"Filtered out:  {total_count - en_count:,} ({(total_count - en_count)/total_count*100:.2f}%)")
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
    INPUT_FILE = "/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/tweet_attributes_final_by_Nash.csv"
    OUTPUT_FILE = "/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/tweet_attributes_final_by_Nash_english_only.csv"
    
    # Allow command-line override
    if len(sys.argv) >= 2:
        INPUT_FILE = sys.argv[1]
    if len(sys.argv) >= 3:
        OUTPUT_FILE = sys.argv[2]
    
    filter_english_only(INPUT_FILE, OUTPUT_FILE)
