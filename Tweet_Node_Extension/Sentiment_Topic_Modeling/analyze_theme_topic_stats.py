import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

# Read the CSV file
print("Loading dataset...")
df = pd.read_csv('/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/kg_dataset_final_with_conversation_id.csv')

print(f"Total records: {len(df)}")
print(f"\nDataset columns: {df.columns.tolist()}")
print(f"\nDataset shape: {df.shape}")

# ========================================
# THEME STATISTICS
# ========================================
print("\n" + "="*60)
print("THEME STATISTICS")
print("="*60)

# Count themes
theme_counts = df['theme'].value_counts()
print(f"\nTotal unique themes: {len(theme_counts)}")
print(f"\nTheme distribution:")
for theme, count in theme_counts.items():
    percentage = (count / len(df)) * 100
    print(f"  {theme}: {count:,} ({percentage:.2f}%)")

# ========================================
# TOPIC STATISTICS  
# ========================================
print("\n" + "="*60)
print("TOPIC LABEL STATISTICS")
print("="*60)

# Count topics
topic_counts = df['topic_label'].value_counts()
print(f"\nTotal unique topic labels: {len(topic_counts)}")
print(f"\nTop 20 topic labels by frequency:")
for i, (topic, count) in enumerate(topic_counts.head(20).items(), 1):
    percentage = (count / len(df)) * 100
    print(f"  {i}. {topic}: {count:,} ({percentage:.2f}%)")

# ========================================
# MERGED TOPIC ID STATISTICS
# ========================================
print("\n" + "="*60)
print("MERGED TOPIC ID STATISTICS")
print("="*60)

merged_topic_counts = df['merged_topic_id'].value_counts()
print(f"\nTotal unique merged topic IDs: {len(merged_topic_counts)}")
print(f"\nTop 20 merged topic IDs by frequency:")
for i, (topic_id, count) in enumerate(merged_topic_counts.head(20).items(), 1):
    percentage = (count / len(df)) * 100
    # Get the topic label for this merged_topic_id
    topic_label = df[df['merged_topic_id'] == topic_id]['topic_label'].iloc[0]
    print(f"  {i}. Topic ID {topic_id} ({topic_label}): {count:,} ({percentage:.2f}%)")

# ========================================
# THEME + TOPIC CROSS-TABULATION
# ========================================
print("\n" + "="*60)
print("THEME × TOPIC LABEL CROSS-TABULATION")
print("="*60)

# Create cross-tabulation
cross_tab = pd.crosstab(df['theme'], df['topic_label'], margins=True)
print("\nCross-tabulation of Theme and Topic Label:")
print(cross_tab)

# ========================================
# THEME-TOPIC SUMMARY
# ========================================
print("\n" + "="*60)
print("TOPICS PER THEME BREAKDOWN")
print("="*60)

for theme in df['theme'].unique():
    if pd.notna(theme):  # Skip NaN themes
        theme_df = df[df['theme'] == theme]
        topic_dist = theme_df['topic_label'].value_counts()
        print(f"\n{theme}:")
        print(f"  Total documents: {len(theme_df):,}")
        print(f"  Unique topics: {len(topic_dist)}")
        print(f"  Top 5 topics:")
        for i, (topic, count) in enumerate(topic_dist.head(5).items(), 1):
            percentage = (count / len(theme_df)) * 100
            print(f"    {i}. {topic}: {count:,} ({percentage:.2f}%)")

# ========================================
# SAVE STATISTICS TO FILE
# ========================================
print("\n" + "="*60)
print("SAVING STATISTICS TO FILE")
print("="*60)

output_file = '/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/theme_topic_statistics.txt'

with open(output_file, 'w') as f:
    f.write("="*60 + "\n")
    f.write("THEME AND TOPIC STATISTICS REPORT\n")
    f.write("="*60 + "\n\n")
    
    f.write(f"Total records: {len(df):,}\n")
    f.write(f"Total unique themes: {len(theme_counts)}\n")
    f.write(f"Total unique topic labels: {len(topic_counts)}\n")
    f.write(f"Total unique merged topic IDs: {len(merged_topic_counts)}\n\n")
    
    f.write("="*60 + "\n")
    f.write("THEME DISTRIBUTION\n")
    f.write("="*60 + "\n\n")
    for theme, count in theme_counts.items():
        percentage = (count / len(df)) * 100
        f.write(f"{theme}: {count:,} ({percentage:.2f}%)\n")
    
    f.write("\n" + "="*60 + "\n")
    f.write("TOP 20 TOPIC LABELS\n")
    f.write("="*60 + "\n\n")
    for i, (topic, count) in enumerate(topic_counts.head(20).items(), 1):
        percentage = (count / len(df)) * 100
        f.write(f"{i}. {topic}: {count:,} ({percentage:.2f}%)\n")
    
    f.write("\n" + "="*60 + "\n")
    f.write("TOPICS PER THEME BREAKDOWN\n")
    f.write("="*60 + "\n\n")
    for theme in df['theme'].unique():
        if pd.notna(theme):
            theme_df = df[df['theme'] == theme]
            topic_dist = theme_df['topic_label'].value_counts()
            f.write(f"{theme}:\n")
            f.write(f"  Total documents: {len(theme_df):,}\n")
            f.write(f"  Unique topics: {len(topic_dist)}\n")
            f.write(f"  Top 5 topics:\n")
            for i, (topic, count) in enumerate(topic_dist.head(5).items(), 1):
                percentage = (count / len(theme_df)) * 100
                f.write(f"    {i}. {topic}: {count:,} ({percentage:.2f}%)\n")
            f.write("\n")

print(f"\nStatistics saved to: {output_file}")

# ========================================
# CREATE VISUALIZATIONS
# ========================================
print("\n" + "="*60)
print("CREATING VISUALIZATIONS")
print("="*60)

# Set style
plt.rcParams['figure.figsize'] = (14, 8)

# 1. Theme Distribution
fig, ax = plt.subplots(figsize=(12, 6))
theme_counts.plot(kind='barh', ax=ax, color='steelblue')
ax.set_xlabel('Number of Documents', fontsize=12)
ax.set_ylabel('Theme', fontsize=12)
ax.set_title('Distribution of Documents by Theme', fontsize=14, fontweight='bold')
ax.grid(axis='x', alpha=0.3)
for i, v in enumerate(theme_counts):
    ax.text(v + 10000, i, f'{v:,}', va='center', fontsize=10)
plt.tight_layout()
plt.savefig('/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/theme_distribution.png', dpi=300, bbox_inches='tight')
print("Saved: theme_distribution.png")

# 2. Top 15 Topics (colored by theme)
# Define theme color mapping
theme_colors = {
    'Civil Society & Culture': '#1f77b4',      # Blue
    'Economics & Solutions': '#ff7f0e',        # Orange
    'Politics & Policy': '#2ca02c',            # Green
    'Impacts & Consequences': '#d62728',       # Red
    'Science & Knowledge': '#9467bd'           # Purple
}

# Get top 15 topics
top_15_topics = topic_counts.head(15)

# Create a mapping of topic to theme
topic_to_theme = df.groupby('topic_label')['theme'].agg(lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0]).to_dict()

# Get colors for each topic based on its theme
colors = [theme_colors.get(topic_to_theme.get(topic, ''), 'gray') for topic in top_15_topics.index]

# Create the plot
fig, ax = plt.subplots(figsize=(12, 8))
bars = ax.barh(range(len(top_15_topics)), top_15_topics.values, color=colors)
ax.set_yticks(range(len(top_15_topics)))
ax.set_yticklabels(top_15_topics.index)
ax.set_xlabel('Number of Documents', fontsize=12)
ax.set_ylabel('Topic Label', fontsize=12)
ax.set_title('Top 15 Most Frequent Topic Labels (Colored by Theme)', fontsize=14, fontweight='bold')
ax.grid(axis='x', alpha=0.3)

# Add value labels
for i, v in enumerate(top_15_topics.values):
    ax.text(v + 5000, i, f'{v:,}', va='center', fontsize=10)

# Create legend (positioned outside the plot area on the right)
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=color, label=theme) 
                  for theme, color in theme_colors.items()]
ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1, 0.5), 
         fontsize=10, title='Theme', title_fontsize=11, framealpha=0.9)

plt.tight_layout()
plt.savefig('/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/top_topics.png', dpi=300, bbox_inches='tight')
print("Saved: top_topics.png")

# 3. Theme Distribution Pie Chart
fig, ax = plt.subplots(figsize=(10, 10))
ax.pie(theme_counts, labels=theme_counts.index, autopct='%1.1f%%', startangle=90)
ax.set_title('Theme Distribution (Percentage)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/llm_topic_reduction/output/qwen_30b_enriched/results/merged/theme_pie.png', dpi=300, bbox_inches='tight')
print("Saved: theme_pie.png")

print("\n" + "="*60)
print("ANALYSIS COMPLETE!")
print("="*60)
