#!/usr/bin/env python3
"""
Generate final knowledge graph dataset by joining 3 tables using DuckDB.

Tables:
1. document_topics.csv (original) - document_id, text, topic_after_reduction
2. document_topics_merged.csv - Topic, Original_Topic mapping
3. topic_labels_merged.csv - Topic, Merged_Label, Theme

Output: Final enriched dataset with document_id, text, topic, label, theme
"""

import duckdb
import argparse
from pathlib import Path


def create_knowledge_graph_data(
    original_docs_path: str,
    merged_topics_path: str,
    labels_path: str,
    output_path: str
):
    """Join 3 tables using DuckDB for fast processing"""
    
    print("=" * 60)
    print("CREATING KNOWLEDGE GRAPH DATA")
    print("=" * 60)
    
    # Create DuckDB connection (in-memory for speed)
    con = duckdb.connect()
    
    print(f"\n📖 Loading data...")
    
    # Load CSVs into DuckDB
    con.execute(f"""
        CREATE TABLE original_docs AS 
        SELECT * FROM read_csv_auto('{original_docs_path}')
    """)
    original_count = con.execute("SELECT COUNT(*) FROM original_docs").fetchone()[0]
    print(f"  ✓ Original documents: {original_count:,}")
    
    # Show columns
    cols = con.execute("DESCRIBE original_docs").fetchall()
    print(f"    Columns: {[c[0] for c in cols]}")
    
    con.execute(f"""
        CREATE TABLE merged_topics AS 
        SELECT * FROM read_csv_auto('{merged_topics_path}')
    """)
    merged_count = con.execute("SELECT COUNT(*) FROM merged_topics").fetchone()[0]
    print(f"  ✓ Merged topic mappings: {merged_count:,}")
    
    con.execute(f"""
        CREATE TABLE labels AS 
        SELECT * FROM read_csv_auto('{labels_path}')
    """)
    labels_count = con.execute("SELECT COUNT(*) FROM labels").fetchone()[0]
    print(f"  ✓ Topic labels: {labels_count}")
    
    print(f"\n🔗 Joining tables...")
    
    # Add row numbers for proper joining (both files are ordered the same way)
    con.execute("""
        CREATE TABLE original_docs_numbered AS 
        SELECT ROW_NUMBER() OVER () as row_id, * FROM original_docs
    """)
    con.execute("""
        CREATE TABLE merged_topics_numbered AS 
        SELECT ROW_NUMBER() OVER () as row_id, * FROM merged_topics
    """)
    
    # Join by row number (documents are in same order in both files)
    # Then join with labels by merged Topic
    final_count = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT 
                d.document_id,
                d.text,
                d.topic_after_reduction AS original_topic_id,
                m.Topic AS merged_topic_id,
                l.Merged_Label AS topic_label,
                l.Theme AS theme
            FROM original_docs_numbered d
            JOIN merged_topics_numbered m ON d.row_id = m.row_id
            LEFT JOIN labels l ON m.Topic = l.Topic
        )
    """).fetchone()[0]
    print(f"  ✓ Final joined rows: {final_count:,}")
    
    # Export to CSV
    print(f"\n💾 Exporting to: {output_path}")
    con.execute(f"""
        COPY (
            SELECT 
                d.document_id,
                d.text,
                d.topic_after_reduction AS original_topic_id,
                m.Topic AS merged_topic_id,
                l.Merged_Label AS topic_label,
                l.Theme AS theme
            FROM original_docs_numbered d
            JOIN merged_topics_numbered m ON d.row_id = m.row_id
            LEFT JOIN labels l ON m.Topic = l.Topic
        ) TO '{output_path}' (HEADER, DELIMITER ',')
    """)
    
    # Show sample
    print(f"\n📊 Sample output (first 5 rows):")
    sample = con.execute("""
        SELECT 
            d.document_id,
            SUBSTRING(d.text, 1, 50) || '...' AS text_preview,
            m.Topic AS merged_topic_id,
            l.Merged_Label AS topic_label,
            l.Theme AS theme
        FROM original_docs_numbered d
        JOIN merged_topics_numbered m ON d.row_id = m.row_id
        LEFT JOIN labels l ON m.Topic = l.Topic
        LIMIT 5
    """).fetchall()
    
    for row in sample:
        print(f"  {row}")
    
    # Show distribution by theme
    print(f"\n📈 Distribution by Theme:")
    theme_dist = con.execute("""
        SELECT 
            l.Theme,
            COUNT(*) as doc_count,
            ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM original_docs), 2) as pct
        FROM original_docs_numbered d
        JOIN merged_topics_numbered m ON d.row_id = m.row_id
        LEFT JOIN labels l ON m.Topic = l.Topic
        GROUP BY l.Theme
        ORDER BY doc_count DESC
    """).fetchall()
    
    for theme, count, pct in theme_dist:
        print(f"  {theme}: {count:,} ({pct}%)")
    
    con.close()
    
    print(f"\n🎉 Done! Output saved to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Create knowledge graph dataset")
    parser.add_argument("--original-docs", required=True, help="Path to original document_topics.csv")
    parser.add_argument("--merged-topics", required=True, help="Path to document_topics_merged.csv")
    parser.add_argument("--labels", required=True, help="Path to topic_labels_merged.csv")
    parser.add_argument("--output", required=True, help="Output path for final CSV")
    
    args = parser.parse_args()
    
    create_knowledge_graph_data(
        args.original_docs,
        args.merged_topics,
        args.labels,
        args.output
    )


if __name__ == "__main__":
    main()
