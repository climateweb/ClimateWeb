#!/usr/bin/env python3
"""
Sort KG dataset by doc_id (ascending) using DuckDB for speed
"""

import duckdb
import sys
from pathlib import Path
from datetime import datetime

def sort_by_doc_id(input_file: str, output_file: str):
    """
    Sort CSV by doc_id in ascending order using DuckDB.
    
    Args:
        input_file: Path to input CSV
        output_file: Path to output CSV (sorted)
    """
    print("="*70)
    print("🔢 Sorting KG Dataset by doc_id (ascending)")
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
        
        # Step 1: Count total rows and check columns
        print("📊 Step 1: Analyzing dataset...")
        sample_df = conn.execute(
            f"SELECT * FROM read_csv_auto('{input_file}', parallel=true) LIMIT 5"
        ).fetchdf()
        
        print(f"✓ Columns found: {list(sample_df.columns)}")
        
        # Check for doc_id column (case-insensitive)
        doc_id_col = None
        for col in sample_df.columns:
            if col.lower() in ['doc_id', 'docid', 'document_id', 'id']:
                doc_id_col = col
                break
        
        if doc_id_col is None:
            print(f"❌ Error: No doc_id column found!")
            print(f"Available columns: {list(sample_df.columns)}")
            conn.close()
            sys.exit(1)
        
        print(f"✓ Using column for sorting: '{doc_id_col}'")
        print()
        
        # Step 2: Count total rows
        print("📊 Step 2: Counting rows...")
        total_count = conn.execute(
            f"SELECT COUNT(*) FROM read_csv_auto('{input_file}', parallel=true)"
        ).fetchone()[0]
        print(f"✓ Total rows: {total_count:,}")
        print()
        
        # Step 3: Check doc_id range
        print("📊 Step 3: Checking doc_id range...")
        stats = conn.execute(
            f"SELECT MIN({doc_id_col}) as min_id, MAX({doc_id_col}) as max_id FROM read_csv_auto('{input_file}', parallel=true)"
        ).fetchone()
        min_id, max_id = stats
        print(f"✓ doc_id range: {min_id} to {max_id}")
        print()
        
        # Step 4: Sort and export
        print("📊 Step 4: Sorting by doc_id and exporting...")
        print("⏳ This may take a few minutes for large files...")
        
        # Use DuckDB's COPY TO for fast export with ORDER BY
        export_query = f"""
        COPY (
            SELECT * 
            FROM read_csv_auto('{input_file}', parallel=true) 
            ORDER BY {doc_id_col} ASC
        ) TO '{output_file}' (HEADER, DELIMITER ',')
        """
        
        conn.execute(export_query)
        print(f"✓ Sorted {total_count:,} rows and exported to: {output_file}")
        print()
        
        # Step 5: Verify sorting
        print("📊 Step 5: Verifying sort order...")
        verify_df = conn.execute(
            f"SELECT {doc_id_col} FROM read_csv_auto('{output_file}', parallel=true) LIMIT 10"
        ).fetchdf()
        print(f"✓ First 10 doc_ids in sorted file:")
        print(f"  {list(verify_df[doc_id_col].values)}")
        print()
        
        # Close connection
        conn.close()
        
        # Summary
        print("="*70)
        print("✅ SUCCESS!")
        print("="*70)
        print(f"Total rows:     {total_count:,}")
        print(f"Sorted by:      {doc_id_col} (ascending)")
        print(f"doc_id range:   {min_id} → {max_id}")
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
    INPUT_FILE = "/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/kg_dataset_final.csv"
    OUTPUT_FILE = "/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/kg_dataset_final_sorted.csv"
    
    # Allow command-line override
    if len(sys.argv) >= 2:
        INPUT_FILE = sys.argv[1]
    if len(sys.argv) >= 3:
        OUTPUT_FILE = sys.argv[2]
    
    sort_by_doc_id(INPUT_FILE, OUTPUT_FILE)
