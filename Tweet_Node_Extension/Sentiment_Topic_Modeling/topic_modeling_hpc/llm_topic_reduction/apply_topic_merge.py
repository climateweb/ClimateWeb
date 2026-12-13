#!/usr/bin/env python3
"""
Apply manual topic merge mapping to create merged topic labels and update document assignments.

Input:
- merge_mapping.csv: Manual mapping of merged labels to original topic IDs
- topic_labels_llm.csv: Original 201 topic labels
- document_topics.csv: Document-to-topic assignments (2M tweets)

Output:
- topic_labels_merged.csv: New 36 merged topic labels
- document_topics_merged.csv: Updated document assignments with new topic IDs
"""

import pandas as pd
import argparse
from pathlib import Path


# Your manual merge mapping
MERGE_MAPPING = """Merged Topic Label,Original Topic IDs
Climate Policy & Legislation,"1565, 1886, 1897, 2029, 2044, 2077, 2124, 2125, 2126, 2163, 2181, 2199, 2236, 2250"
International Summits & Agreements,"2027, 2036, 2054, 2129, 2187, 2196, 2206, 2225, 2233, 2247, 2251"
Corporate Sustainability & Green Business,"2050, 2058, 2142, 2149, 2153, 2160, 2243"
Climate Activism & Protests,"2007, 2008, 2065, 2071, 2113, 2141, 2186, 2215, 2245"
Climate Denialism & Misinformation,"2012, 2035, 2049, 2246"
Public Discourse & Media Coverage,"1879, 2039, 2051, 2052, 2063, 2096, 2097, 2136, 2158, 2167, 2189, 2205, 2220, 2235, 2241"
Climate Education & Literacy,"2028, 2056, 2075, 2143, 2169, 2179, 2219"
Arctic & Polar Changes,"777, 2066, 2116, 2130, 2135, 2156, 2177, 2217"
Extreme Heat & Temperature Trends,"2061, 2080, 2123, 2122, 2127, 2139, 2180, 2191, 2254"
Ocean Health & Marine Life,"2017, 2140, 2221, 2244, 2252"
Glaciers & Sea Level Rise,"2159, 2212, 2228"
Forestry & Tree Planting,"2038, 2079, 2081, 2148"
Sustainable Agriculture & Food Security,"2030, 2033, 2070, 2119, 2172, 2223, 2253"
Renewable Energy Transition,"2086, 2133, 2162, 2178, 2184, 2213, 2234"
Green Building & Urban Planning,"2047, 2161, 2193, 2242"
Human Health Impacts,"2045, 2057, 2069, 2151, 2200"
Mental Health & Climate Anxiety,"2087, 2147, 2146, 2165, 2166, 2210, 2240"
Climate Justice & Human Rights,"2026, 2094, 2170, 2197, 2204, 2214, 2248, 2249"
Migration & Displacement,"2137, 2198, 2222, 2229"
Biodiversity & Ecosystem Loss,"2093, 2152, 2154, 2183, 2185, 2231, 2239"
Water Scarcity & Drought,"2171"
Storms Cyclones & Hurricanes,"2164, 2173, 2174"
Carbon Pricing & Economics,"2037, 2110, 2120, 2211"
Individual Action & Lifestyle,"2090, 2190, 2192"
Local & Community Resilience,"2034, 2115, 2203, 2218, 2237"
General Climate Action Advocacy,"2024, 2042, 2053, 2078, 2128, 2134, 2168, 2194, 2195, 2224, 2238"
Science & Research Data,"2131, 2132, 2182, 2188, 2202, 2216, 2230"
Space & Planetary Analogies,"2144, 2155, 2201, 2209"
Philanthropy & Funding,"2150, 2207, 2227"
Risk Management,"2043, 2064, 2157"
Events & Panels,"2060, 2091, 2121, 2175, 2232"
Womens Leadership,"2145"
Pollution,"2138, 2226"
Military Implications,"2025"
Historical & Regional Records,"2048, 2176, 2208"
Outliers,-1"""


def parse_merge_mapping():
    """Parse the merge mapping into a dictionary"""
    old_to_new = {}  # old_topic_id -> new_topic_id
    new_labels = {}  # new_topic_id -> label
    
    lines = MERGE_MAPPING.strip().split('\n')[1:]  # Skip header
    
    for new_id, line in enumerate(lines):
        # Split by first comma (label might contain commas in quotes)
        parts = line.split(',', 1)
        label = parts[0].strip().strip('"')
        
        # Parse topic IDs
        if len(parts) > 1:
            ids_str = parts[1].strip().strip('"')
            topic_ids = [int(x.strip()) for x in ids_str.split(',') if x.strip().lstrip('-').isdigit()]
        else:
            topic_ids = []
        
        # Handle outliers specially (keep as -1)
        if label == "Outliers":
            new_topic_id = -1
            old_to_new[-1] = -1
            new_labels[-1] = "Outliers/Noise"
        else:
            new_topic_id = new_id
            new_labels[new_topic_id] = label
            for old_id in topic_ids:
                old_to_new[old_id] = new_topic_id
    
    return old_to_new, new_labels


def apply_merge(doc_topics_path: str, output_dir: str):
    """Apply the merge mapping to document topics"""
    
    print("=" * 60)
    print("APPLYING TOPIC MERGE MAPPING")
    print("=" * 60)
    
    # Parse mapping
    old_to_new, new_labels = parse_merge_mapping()
    
    print(f"\n✓ Parsed merge mapping:")
    print(f"  - Old topics: {len(old_to_new)}")
    print(f"  - New topics: {len(new_labels)}")
    
    # Create new topic labels CSV
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    labels_df = pd.DataFrame([
        {"Topic": tid, "Merged_Label": label}
        for tid, label in sorted(new_labels.items())
    ])
    labels_file = output_path / "topic_labels_merged.csv"
    labels_df.to_csv(labels_file, index=False)
    print(f"\n✓ Saved merged topic labels to: {labels_file}")
    print(f"  - Total merged topics: {len(labels_df)}")
    
    # Load and update document topics
    print(f"\n📖 Loading document topics from: {doc_topics_path}")
    doc_df = pd.read_csv(doc_topics_path)
    print(f"  - Documents: {len(doc_df):,}")
    
    # Map old topics to new topics
    print("\n🔄 Mapping old topic IDs to new merged IDs...")
    doc_df['Original_Topic'] = doc_df['Topic']
    doc_df['Topic'] = doc_df['Original_Topic'].map(old_to_new)
    
    # Check for unmapped topics
    unmapped = doc_df[doc_df['Topic'].isna()]['Original_Topic'].unique()
    if len(unmapped) > 0:
        print(f"  ⚠️ Warning: {len(unmapped)} unmapped topic IDs: {unmapped[:10]}...")
        # Map unmapped to -1 (outliers)
        doc_df['Topic'] = doc_df['Topic'].fillna(-1).astype(int)
    
    # Save updated document topics
    doc_topics_file = output_path / "document_topics_merged.csv"
    doc_df.to_csv(doc_topics_file, index=False)
    print(f"\n✓ Saved merged document topics to: {doc_topics_file}")
    
    # Print summary statistics
    print("\n" + "=" * 60)
    print("MERGE SUMMARY")
    print("=" * 60)
    
    topic_counts = doc_df['Topic'].value_counts().sort_index()
    print(f"\n📊 Document distribution across {len(topic_counts)} merged topics:")
    
    for tid in sorted(new_labels.keys()):
        if tid in topic_counts.index:
            count = topic_counts[tid]
            label = new_labels[tid]
            print(f"  Topic {tid:3d}: {count:>10,} docs | {label}")
    
    print(f"\n✓ Total documents: {len(doc_df):,}")
    print(f"✓ Total merged topics: {len(new_labels)}")
    
    return labels_df, doc_df


def main():
    parser = argparse.ArgumentParser(description="Apply topic merge mapping")
    parser.add_argument("--doc-topics", required=True, help="Path to document_topics.csv")
    parser.add_argument("--output-dir", required=True, help="Output directory for merged files")
    
    args = parser.parse_args()
    
    apply_merge(args.doc_topics, args.output_dir)
    
    print("\n🎉 Merge complete!")


if __name__ == "__main__":
    main()
