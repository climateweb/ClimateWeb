# User-Community CSV Export Guide

## Quick Start (Copy-Paste into Notebook)

### Option 1: Basic Export (Fastest)
```python
import pandas as pd
from pathlib import Path

# Create output directory
output_dir = Path.cwd().parent / 'outputs' / 'user_communities'
output_dir.mkdir(parents=True, exist_ok=True)

# Export query
query = """
MATCH (u:User)
WHERE u.communityId IS NOT NULL
RETURN 
    u.username AS username,
    u.communityId AS community_id
ORDER BY u.communityId
"""

with driver.session(database=database) as session:
    result = session.run(query)
    records = [dict(record) for record in result]

# Save to CSV
df = pd.DataFrame(records)
output_file = output_dir / 'user_communities.csv'
df.to_csv(output_file, index=False)

print(f"✅ Exported {len(records):,} users to: {output_file}")
print(df.head())
```

### Option 2: Detailed Export (With Metrics)
```python
query = """
MATCH (u:User)
WHERE u.communityId IS NOT NULL
RETURN 
    u.username AS username,
    u.communityId AS community_id,
    COUNT { (u)-[:INTERACTS]-() } AS degree,
    u.pageRankScore AS pagerank,
    u.betweennessScore AS betweenness,
    u.actor_type AS actor_type
ORDER BY u.communityId, degree DESC
"""

with driver.session(database=database) as session:
    result = session.run(query)
    df = pd.DataFrame([dict(r) for r in result])

df.to_csv(output_dir / 'user_communities_detailed.csv', index=False)
print(f"✅ Exported {len(df):,} users with metrics")
```

### Option 3: Community Summary
```python
query = """
MATCH (u:User)
WHERE u.communityId IS NOT NULL
WITH u.communityId AS cid, count(u) AS size
ORDER BY size DESC
RETURN cid AS community_id, size AS member_count
"""

with driver.session(database=database) as session:
    result = session.run(query)
    df = pd.DataFrame([dict(r) for r in result])

df.to_csv(output_dir / 'community_summary.csv', index=False)
print(f"✅ Exported {len(df):,} communities")
```

## Using the Standalone Script

Run from terminal:
```bash
cd /path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/community_detection

python export_user_communities.py
```

## Output Files

All files will be saved to:
```
community_detection/outputs/user_communities/
```

### 1. user_communities_basic.csv
- Columns: `username`, `community_id`
- Use for: Simple community membership lookup

### 2. user_communities_detailed.csv
- Columns: `user_id`, `username`, `community_id`, `degree`, `pagerank_score`, `betweenness_score`, `actor_type`
- Use for: Analyzing user influence within communities

### 3. community_summary.csv
- Columns: `community_id`, `member_count`, `avg_degree`, `top_user`, `internal_edges`, `external_edges`, `ei_index`
- Use for: Community-level analysis and comparison

## Common Use Cases

### Filter users by community
```python
df = pd.read_csv('user_communities.csv')
community_675_users = df[df['community_id'] == 675]
```

### Find largest communities
```python
df = pd.read_csv('community_summary.csv')
top_10 = df.nlargest(10, 'member_count')
```

### Merge with other data
```python
users_df = pd.read_csv('user_communities.csv')
tweets_df = pd.read_csv('tweets.csv')
merged = tweets_df.merge(users_df, left_on='username', right_on='username')
```

## Troubleshooting

### Error: "communityId IS NULL for all users"
**Solution:** Run the Leiden write operation first:
```python
query = """
CALL gds.leiden.write(
    'user-mention-graph',
    {
        relationshipWeightProperty: 'weight',
        randomSeed: 42,
        writeProperty: 'communityId'
    }
)
"""
with driver.session(database=database) as session:
    session.run(query)
```

### Error: "No such property: pageRankScore"
**Solution:** These metrics are optional. Use the basic export or run PageRank first:
```python
query = """
CALL gds.pageRank.write(
    'user-mention-graph',
    {
        relationshipWeightProperty: 'weight',
        writeProperty: 'pageRankScore'
    }
)
"""
```

## Tips

1. **Always check the data first:**
   ```python
   print(df.head())
   print(df.info())
   print(df['community_id'].value_counts())
   ```

2. **Handle large datasets:**
   - Use chunking for very large exports
   - Consider filtering by community size
   - Export specific communities only

3. **Data validation:**
   ```python
   # Check for missing values
   print(df.isnull().sum())
   
   # Verify community IDs
   print(f"Communities: {df['community_id'].nunique()}")
   print(f"Users: {len(df)}")
   ```
