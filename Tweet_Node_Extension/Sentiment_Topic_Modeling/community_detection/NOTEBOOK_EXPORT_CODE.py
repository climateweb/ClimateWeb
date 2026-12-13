"""
COPY-PASTE THIS INTO YOUR NOTEBOOK
===================================

Simple code to export users and their community assignments to CSV.
Just copy the code block below into a new cell in your notebook.
"""

# ==============================================================================
# BASIC EXPORT - Copy this entire block into a notebook cell
# ==============================================================================

import pandas as pd
from pathlib import Path

# Create output directory
output_dir = Path.cwd().parent / 'outputs' / 'user_communities'
output_dir.mkdir(parents=True, exist_ok=True)

# Query to get users and their communities
query = """
MATCH (u:User)
WHERE u.communityId IS NOT NULL
RETURN 
    u.username AS username,
    u.communityId AS community_id
ORDER BY u.communityId, u.username
"""

print("🔄 Exporting user-community mapping...")

with driver.session(database=database) as session:
    result = session.run(query)
    records = [dict(record) for record in result]

# Save to CSV
df = pd.DataFrame(records)
output_file = output_dir / 'user_communities.csv'
df.to_csv(output_file, index=False)

print(f"✅ Exported {len(records):,} users to: {output_file}")
print(f"   Total communities: {df['community_id'].nunique():,}")
print(f"\n📋 Preview:")
print(df.head(10))
print(f"\n📊 Community size distribution (top 10):")
print(df['community_id'].value_counts().head(10))

# ==============================================================================
# END OF BASIC EXPORT
# ==============================================================================


# ==============================================================================
# OPTIONAL: DETAILED EXPORT WITH METRICS
# ==============================================================================
# Uncomment and run this if you want additional metrics

"""
query_detailed = \"\"\"
MATCH (u:User)
WHERE u.communityId IS NOT NULL
RETURN 
    u.username AS username,
    u.communityId AS community_id,
    COUNT { (u)-[:INTERACTS]-() } AS degree,
    u.pageRankScore AS pagerank_score,
    u.betweennessScore AS betweenness_score,
    u.actor_type AS actor_type
ORDER BY u.communityId, degree DESC
\"\"\"

print("\\n🔄 Exporting detailed user-community mapping...")

with driver.session(database=database) as session:
    result = session.run(query_detailed)
    records = [dict(record) for record in result]

df_detailed = pd.DataFrame(records)
output_file_detailed = output_dir / 'user_communities_detailed.csv'
df_detailed.to_csv(output_file_detailed, index=False)

print(f"✅ Exported {len(records):,} users with metrics to: {output_file_detailed}")
print(f"\\n📋 Preview:")
print(df_detailed.head(10))
"""
