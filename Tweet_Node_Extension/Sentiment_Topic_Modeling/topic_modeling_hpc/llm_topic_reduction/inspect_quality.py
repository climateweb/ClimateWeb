#!/usr/bin/env python3
"""
Quality Inspection Script for Topic Reduction Output
Run this before consuming the results to spot potential issues.
"""

import pandas as pd
import json
from pathlib import Path
import sys

def inspect_results(output_dir: str):
    """Comprehensive quality inspection of topic reduction results"""
    
    output_dir = Path(output_dir)
    print("=" * 70)
    print("🔍 TOPIC REDUCTION QUALITY INSPECTION")
    print("=" * 70)
    print(f"📁 Output directory: {output_dir}")
    print()
    
    # 1. Check metadata
    print("1️⃣  METADATA")
    print("-" * 40)
    metadata_path = output_dir / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)
        for key, value in metadata.items():
            print(f"   {key}: {value}")
    else:
        print("   ⚠️  No metadata.json found!")
    print()
    
    # 2. Check evaluation metrics
    print("2️⃣  EVALUATION METRICS")
    print("-" * 40)
    metrics_path = output_dir / "evaluation" / "metrics_over_time.csv"
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        latest = metrics.iloc[-1]
        
        coherence = latest.get('cv_coherence', 0)
        diversity = latest.get('topic_diversity', 0)
        
        # Quality thresholds
        coh_status = "✅ Good" if coherence > 0.45 else ("⚠️ Fair" if coherence > 0.35 else "❌ Poor")
        div_status = "✅ Good" if diversity > 0.70 else ("⚠️ Fair" if diversity > 0.50 else "❌ Poor")
        
        print(f"   C_V Coherence:    {coherence:.4f} {coh_status}")
        print(f"   Topic Diversity:  {diversity:.4f} {div_status}")
        print(f"   Topics:           {latest.get('topics_remaining', 'N/A')}")
    else:
        print("   ⚠️  No metrics file found!")
    print()
    
    # 3. Check labels quality
    print("3️⃣  LABEL QUALITY ANALYSIS")
    print("-" * 40)
    labels_path = output_dir / "results" / "topic_labels_llm.csv"
    if labels_path.exists():
        labels_df = pd.read_csv(labels_path)
        
        # Word count analysis
        labels_df['word_count'] = labels_df['LLM_Label'].fillna('').str.split().str.len()
        
        print(f"   Total topics: {len(labels_df)}")
        print(f"   Avg words per label: {labels_df['word_count'].mean():.1f}")
        print()
        
        # Junk detection patterns
        junk_patterns = {
            'URL noise': ['Http', 'Https', 'Www'],
            'Hashtag noise': ['grey', 'Grey'],
            'Generic noise': ['User', 'The', 'And'],
            'Random codes': ['2020Mark', 'Markrobin', 'Jmlwn'],
        }
        
        junk_count = 0
        for category, patterns in junk_patterns.items():
            matches = labels_df[labels_df['LLM_Label'].str.contains('|'.join(patterns), case=False, na=False)]
            if len(matches) > 0:
                junk_count += len(matches)
                print(f"   ⚠️ {category}: {len(matches)} labels")
        
        # Quality categories
        good_labels = labels_df[(labels_df['word_count'] >= 2) & (labels_df['word_count'] <= 4)]
        fallback_labels = labels_df[labels_df['LLM_Label'].str.match(r'^[A-Z][a-z]+ [A-Z][a-z]+ [A-Z][a-z]+$', na=False)]
        
        quality_pct = (len(labels_df) - junk_count) / len(labels_df) * 100
        print()
        print(f"   📊 Quality Score: {quality_pct:.0f}% clean labels")
        print(f"   🎯 Labels with 2-4 words: {len(good_labels)} ({len(good_labels)/len(labels_df)*100:.0f}%)")
        
        # Show samples
        print()
        print("   📋 Sample Labels (first 10):")
        for _, row in labels_df.head(10).iterrows():
            topic = row['Topic']
            label = row['LLM_Label']
            status = "✅" if 2 <= len(label.split()) <= 4 else "⚠️"
            print(f"      {status} Topic {topic}: {label}")
        
        # Show problematic labels
        print()
        print("   ⚠️ Potentially Problematic Labels:")
        problem_labels = labels_df[
            (labels_df['word_count'] > 5) | 
            (labels_df['LLM_Label'].str.contains('Http|User|Grey', case=False, na=False))
        ]
        for _, row in problem_labels.head(5).iterrows():
            print(f"      ❌ Topic {row['Topic']}: {row['LLM_Label']}")
            
    else:
        print("   ⚠️  No labels file found!")
    print()
    
    # 4. Check topic info
    print("4️⃣  TOPIC INFO SUMMARY")
    print("-" * 40)
    topic_info_path = output_dir / "results" / "topic_info_final.csv"
    if topic_info_path.exists():
        topic_info = pd.read_csv(topic_info_path)
        
        # Exclude outlier topic (-1)
        main_topics = topic_info[topic_info['Topic'] != -1]
        outliers = topic_info[topic_info['Topic'] == -1]
        
        print(f"   Main topics: {len(main_topics)}")
        print(f"   Outlier documents: {outliers['Count'].sum() if len(outliers) > 0 else 0}")
        print(f"   Avg docs per topic: {main_topics['Count'].mean():.0f}")
        print(f"   Min docs per topic: {main_topics['Count'].min()}")
        print(f"   Max docs per topic: {main_topics['Count'].max()}")
        
        # Size distribution
        small_topics = main_topics[main_topics['Count'] < 100]
        large_topics = main_topics[main_topics['Count'] > 10000]
        print(f"   Tiny topics (<100 docs): {len(small_topics)}")
        print(f"   Large topics (>10k docs): {len(large_topics)}")
    else:
        print("   ⚠️  No topic_info_final.csv found!")
    print()
    
    # 5. Merge Quality Analysis
    print("5️⃣  MERGE QUALITY ANALYSIS")
    print("-" * 40)
    merge_history_path = output_dir / "results" / "merge_history.jsonl"
    if merge_history_path.exists():
        merges = []
        with open(merge_history_path) as f:
            for line in f:
                if line.strip():
                    merges.append(json.loads(line))
        
        total_merges = len(merges)
        
        # Count LLM decisions vs fallbacks
        llm_decisions = [m for m in merges if 'Fallback' not in m.get('reason', '')]
        fallback_decisions = [m for m in merges if 'Fallback' in m.get('reason', '')]
        
        llm_pct = len(llm_decisions) / total_merges * 100 if total_merges > 0 else 0
        
        print(f"   Total merges: {total_merges}")
        print(f"   LLM decisions: {len(llm_decisions)} ({llm_pct:.1f}%)")
        print(f"   Fallback decisions: {len(fallback_decisions)} ({100-llm_pct:.1f}%)")
        
        # Merge speed analysis
        times = [m.get('time', 0) for m in merges if m.get('time')]
        if times:
            avg_time = sum(times) / len(times)
            print(f"   Avg merge time: {avg_time:.2f}s")
        
        # Quality assessment
        if llm_pct > 95:
            print(f"   📊 Merge Quality: ✅ Excellent (LLM guided {llm_pct:.0f}% of merges)")
        elif llm_pct > 80:
            print(f"   📊 Merge Quality: ⚠️ Good (LLM guided {llm_pct:.0f}% of merges)")
        else:
            print(f"   📊 Merge Quality: ❌ Poor (Many fallbacks, LLM only guided {llm_pct:.0f}%)")
        
        # Show some sample merges
        print()
        print("   📋 Sample Merge Decisions (first 5):")
        for m in merges[:5]:
            t1, t2 = m.get('merged', [0, 0])
            reason = m.get('reason', 'unknown')[:40]
            print(f"      Topic {t1} + Topic {t2} → Reason: {reason}")
        
        # Show fallback examples if any
        if fallback_decisions:
            print()
            print("   ⚠️ Fallback Examples (embedding similarity used):")
            for m in fallback_decisions[:3]:
                t1, t2 = m.get('merged', [0, 0])
                print(f"      Topic {t1} + Topic {t2}")
    else:
        print("   ⚠️  No merge_history.jsonl found!")
    print()
    
    # 6. Overall verdict
    print("=" * 70)
    print("📋 OVERALL VERDICT")
    print("=" * 70)
    
    issues = []
    if metrics_path.exists() and coherence < 0.35:
        issues.append("Low coherence - topics may not be semantically meaningful")
    if labels_path.exists() and quality_pct < 70:
        issues.append(f"Many junk labels ({100-quality_pct:.0f}%) - consider relabeling")
    if topic_info_path.exists() and len(small_topics) > len(main_topics) * 0.3:
        issues.append(f"Many tiny topics ({len(small_topics)}) - may need further reduction")
    
    if not issues:
        print("✅ OUTPUT LOOKS GOOD FOR USE!")
    else:
        print("⚠️ ISSUES DETECTED:")
        for issue in issues:
            print(f"   • {issue}")
    
    print()
    print("=" * 70)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        output_dir = sys.argv[1]
    else:
        # Default path
        output_dir = "output/qwen_30b_enriched"
    
    inspect_results(output_dir)
