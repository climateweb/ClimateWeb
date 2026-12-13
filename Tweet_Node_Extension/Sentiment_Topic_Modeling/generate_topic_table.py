import pandas as pd

# Read the CSV file
print("Loading dataset...")
df = pd.read_csv('/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/kg_dataset_final_with_conversation_id.csv')

print(f"Total records: {len(df):,}")

# Create a summary table with merged_topic_id, theme, topic_label, and count
topic_summary = df.groupby(['merged_topic_id', 'topic_label', 'theme']).size().reset_index(name='count')

# Sort by merged_topic_id
topic_summary = topic_summary.sort_values('merged_topic_id')

# Rename columns for clarity
topic_summary.columns = ['ID', 'Topic', 'Theme', 'Count']

# Reorder columns
topic_summary = topic_summary[['ID', 'Theme', 'Topic', 'Count']]

print(f"\nTotal unique topics: {len(topic_summary)}")
print("\n" + "="*100)
print("TOPIC SUMMARY TABLE")
print("="*100)
print(topic_summary.to_string(index=False))

# Calculate percentage for each topic
topic_summary['Percentage'] = (topic_summary['Count'] / topic_summary['Count'].sum() * 100).round(2)

# Save to CSV
output_csv = '/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/topic_summary_table.csv'
topic_summary.to_csv(output_csv, index=False)
print(f"\n\nTable saved to: {output_csv}")

# Also create a formatted text version
output_txt = '/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/topic_summary_table.txt'

with open(output_txt, 'w') as f:
    f.write("="*120 + "\n")
    f.write("COMPLETE TOPIC SUMMARY TABLE\n")
    f.write("="*120 + "\n\n")
    f.write(f"Total Records: {len(df):,}\n")
    f.write(f"Total Unique Topics: {len(topic_summary)}\n")
    f.write(f"Total Unique Themes: {topic_summary['Theme'].nunique()}\n\n")
    f.write("="*120 + "\n")
    
    # Write header
    f.write(f"{'ID':<5} {'Theme':<30} {'Topic':<60} {'Count':>12} {'%':>8}\n")
    f.write("="*120 + "\n")
    
    # Write data
    for _, row in topic_summary.iterrows():
        f.write(f"{row['ID']:<5} {row['Theme']:<30} {row['Topic']:<60} {row['Count']:>12,} {row['Percentage']:>7.2f}%\n")
    
    f.write("="*120 + "\n")
    f.write(f"{'TOTAL':<97} {topic_summary['Count'].sum():>12,} {topic_summary['Percentage'].sum():>7.2f}%\n")
    f.write("="*120 + "\n")

print(f"Formatted table saved to: {output_txt}")

# Print summary by theme
print("\n" + "="*100)
print("SUMMARY BY THEME")
print("="*100)
theme_summary = topic_summary.groupby('Theme').agg({
    'Count': 'sum',
    'Topic': 'count'
}).rename(columns={'Topic': 'Number of Topics'})
theme_summary['Percentage'] = (theme_summary['Count'] / theme_summary['Count'].sum() * 100).round(2)
theme_summary = theme_summary.sort_values('Count', ascending=False)
print(theme_summary)

print("\n✅ Analysis complete!")
