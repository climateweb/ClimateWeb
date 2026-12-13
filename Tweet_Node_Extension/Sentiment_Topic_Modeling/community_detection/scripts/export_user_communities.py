"""
Export Users and Their Community Assignments to CSV
====================================================

This script exports user-community mappings from Neo4j to CSV files.
Run this after completing community detection analysis.

Usage:
    python scripts/export_user_communities.py
"""

import sys
import pandas as pd
from pathlib import Path

# Add src directory to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from neo4j_client import get_driver, close_driver
from utils import load_settings


def export_basic_mapping(driver, database, output_file):
    """Export basic user-community mapping."""
    query = """
    MATCH (u:User)
    WHERE u.communityId IS NOT NULL
    RETURN 
        u.username AS username,
        u.communityId AS community_id
    ORDER BY u.communityId, u.username
    """
    
    print(f"🔄 Exporting basic user-community mapping...")
    
    with driver.session(database=database) as session:
        result = session.run(query)
        records = [dict(record) for record in result]
    
    df = pd.DataFrame(records)
    df.to_csv(output_file, index=False)
    
    print(f"✅ Exported {len(records):,} users to: {output_file}")
    print(f"   Total communities: {df['community_id'].nunique():,}")
    
    return df


def export_detailed_mapping(driver, database, output_file):
    """Export detailed user-community mapping with metrics."""
    query = """
    MATCH (u:User)
    WHERE u.communityId IS NOT NULL
    RETURN 
        id(u) AS user_id,
        u.username AS username,
        u.communityId AS community_id,
        COUNT { (u)-[:INTERACTS]-() } AS degree,
        u.pageRankScore AS pagerank_score,
        u.betweennessScore AS betweenness_score,
        u.actor_type AS actor_type
    ORDER BY u.communityId, degree DESC
    """
    
    print(f"🔄 Exporting detailed user-community mapping...")
    
    with driver.session(database=database) as session:
        result = session.run(query)
        records = [dict(record) for record in result]
    
    df = pd.DataFrame(records)
    df.to_csv(output_file, index=False)
    
    print(f"✅ Exported {len(records):,} users with metrics to: {output_file}")
    
    return df


def export_community_summary(driver, database, output_file):
    """Export community-level summary statistics."""
    query = """
    MATCH (u:User)
    WHERE u.communityId IS NOT NULL
    WITH u.communityId AS community_id, count(u) AS member_count
    ORDER BY member_count DESC
    
    MATCH (u:User {communityId: community_id})
    WITH community_id, member_count,
         avg(COUNT { (u)-[:INTERACTS]-() }) AS avg_degree
    
    RETURN 
        community_id,
        member_count,
        round(avg_degree, 2) AS avg_degree
    ORDER BY member_count DESC
    """
    
    print(f"🔄 Exporting community summary...")
    
    with driver.session(database=database) as session:
        result = session.run(query)
        records = [dict(record) for record in result]
    
    df = pd.DataFrame(records)
    df.to_csv(output_file, index=False)
    
    print(f"✅ Exported {len(records):,} communities to: {output_file}")
    
    return df


def main():
    """Main execution function."""
    
    # Load settings
    config_path = Path(__file__).parent.parent / 'config' / 'settings.yaml'
    settings = load_settings(str(config_path))
    neo4j_settings = settings.get("neo4j", {})
    
    # Connect to database
    driver, config = get_driver()
    database = neo4j_settings.get("database") or config.database
    
    print(f"📊 Connected to database: {database}\n")
    
    # Create output directory
    output_dir = Path(__file__).parent.parent / 'outputs' / 'user_communities'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Export 1: Basic mapping
        basic_file = output_dir / 'user_communities_basic.csv'
        df_basic = export_basic_mapping(driver, database, basic_file)
        
        print(f"\n📋 Preview:")
        print(df_basic.head(10))
        
        # Export 2: Detailed mapping
        print("\n" + "="*60)
        detailed_file = output_dir / 'user_communities_detailed.csv'
        df_detailed = export_detailed_mapping(driver, database, detailed_file)
        
        print(f"\n📋 Preview:")
        print(df_detailed.head(10))
        
        # Export 3: Community summary
        print("\n" + "="*60)
        summary_file = output_dir / 'community_summary.csv'
        df_summary = export_community_summary(driver, database, summary_file)
        
        print(f"\n📋 Top 10 communities:")
        print(df_summary.head(10))
        
        # Final summary
        print("\n" + "="*60)
        print(f"✅ All exports complete!")
        print(f"📂 Files saved to: {output_dir}")
        print(f"\n📁 Exported files:")
        print(f"   1. {basic_file.name}")
        print(f"   2. {detailed_file.name}")
        print(f"   3. {summary_file.name}")
        
    finally:
        close_driver(driver)


if __name__ == "__main__":
    main()
