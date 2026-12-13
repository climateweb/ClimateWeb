#!/usr/bin/env python3
"""
Comprehensive Merge Quality Report
Combines: merge list view, hierarchical tree view, and quality statistics
All in one interactive HTML report with tabs.
"""

import json
import pandas as pd
from pathlib import Path
from collections import defaultdict
import ast
import re

def clean_tweet(text):
    """Clean tweet text for display"""
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = ' '.join(text.split())
    if len(text) > 200:
        text = text[:200] + "..."
    return text.strip()

def generate_quality_report(output_dir: str, original_topic_info_path: str = None, documents_path: str = None):
    """Generate comprehensive HTML report with tabs"""
    
    output_dir = Path(output_dir)
    merge_history_path = output_dir / "results" / "merge_history.jsonl"
    topic_info_final_path = output_dir / "results" / "topic_info_final.csv"
    
    # Load original topic info
    if original_topic_info_path:
        original_info = pd.read_csv(original_topic_info_path)
    else:
        search_paths = [
            output_dir.parent.parent / "output_with_outlier_reduction" / "topic_info.csv",
        ]
        original_info = None
        for path in search_paths:
            if path.exists():
                original_info = pd.read_csv(path)
                print(f"✓ Found original topic info: {path}")
                break
    
    if original_info is None:
        print("⚠️ Could not find original topic_info.csv")
        return
    
    # Load documents
    documents_df = None
    if documents_path:
        print(f"Loading documents from: {documents_path}")
        documents_df = pd.read_csv(documents_path, usecols=['text', 'topic_original'])
    else:
        search_paths = [
            output_dir.parent.parent / "output_with_outlier_reduction" / "results" / "exp15_best_overall" / "results" / "document_topics.csv",
        ]
        for path in search_paths:
            if path.exists():
                print(f"✓ Loading documents from: {path}")
                documents_df = pd.read_csv(path, usecols=['text', 'topic_original'])
                print(f"  Loaded {len(documents_df):,} documents")
                break
    
    # Build topic examples
    topic_examples = defaultdict(list)
    if documents_df is not None:
        print("Building topic examples index...")
        for topic_id in documents_df['topic_original'].unique():
            if topic_id < 0:
                continue
            topic_docs = documents_df[documents_df['topic_original'] == topic_id]['text'].head(3).tolist()
            topic_examples[topic_id] = [clean_tweet(t) for t in topic_docs if clean_tweet(t)]
    
    # Load merge history and final topics
    merges = []
    with open(merge_history_path) as f:
        for line in f:
            if line.strip():
                merges.append(json.loads(line))
    
    final_topics = pd.read_csv(topic_info_final_path)
    final_topic_ids = set(final_topics[final_topics['Topic'] != -1]['Topic'].tolist())
    
    # Build mappings
    children_of = defaultdict(list)
    topic_mapping = {}
    
    for m in merges:
        merged = m.get('merged', [])
        into = m.get('into')
        iteration = m.get('iter', 0)
        if len(merged) == 2:
            t1, t2 = merged
            child = t2 if t1 == into else t1
            children_of[into].append((child, iteration))
            topic_mapping[child] = into
    
    def get_keywords(topic_id):
        row = original_info[original_info['Topic'] == topic_id]
        if len(row) == 0:
            return []
        rep = row.iloc[0].get('Representation', '')
        if pd.isna(rep) or rep == '':
            return []
        try:
            return ast.literal_eval(rep)[:8]
        except:
            return []
    
    def get_llm_label(topic_id):
        row = final_topics[final_topics['Topic'] == topic_id]
        if len(row) == 0:
            return None
        label = row.iloc[0].get('LLM_Label', '')
        return label if not pd.isna(label) and label else None
    
    # Build merge details for list view
    print("Processing merges...")
    merge_details = []
    for m in merges:
        merged = m.get('merged', [])
        into = m.get('into')
        if len(merged) != 2:
            continue
        t1, t2 = merged
        parent, child = into, (t2 if t1 == into else t1)
        parent_kw, child_kw = get_keywords(parent), get_keywords(child)
        if not parent_kw and not child_kw:
            continue
        merge_details.append({
            'iteration': m.get('iter', 0),
            'parent_id': parent, 'child_id': child,
            'parent_keywords': parent_kw, 'child_keywords': child_kw,
            'parent_examples': topic_examples.get(parent, [])[:2],
            'child_examples': topic_examples.get(child, [])[:2],
            'is_fallback': 'Fallback' in m.get('reason', '')
        })
    
    # Build trees for tree view - find root topics (parents that were never absorbed)
    all_parents = set(children_of.keys())
    all_children = set(topic_mapping.keys())
    root_topics = all_parents - all_children  # Topics that absorbed others but were never absorbed
    
    def build_tree(topic_id, depth=0):
        if depth > 10:
            return None
        keywords = get_keywords(topic_id)
        children_data = []
        for child_id, iteration in sorted(children_of.get(topic_id, []), key=lambda x: x[1]):
            child_tree = build_tree(child_id, depth + 1)
            if child_tree:
                child_tree['iteration'] = iteration
                children_data.append(child_tree)
        return {'id': topic_id, 'keywords': keywords[:5], 'llm_label': get_llm_label(topic_id), 
                'is_final': topic_id in final_topic_ids, 'children': children_data}
    
    # Build trees for root topics that have children
    trees = []
    for tid in sorted(root_topics):
        if children_of.get(tid):
            tree = build_tree(tid)
            if tree and tree['children']:
                trees.append(tree)
    
    print(f"  Built {len(trees)} topic trees from {len(root_topics)} root topics")
    
    # Stats
    llm_decisions = len([m for m in merge_details if not m['is_fallback']])
    fallback_decisions = len([m for m in merge_details if m['is_fallback']])
    good_merges = len([m for m in merge_details if not m['is_fallback'] and 
                       set(k.lower() for k in m['parent_keywords']) & set(k.lower() for k in m['child_keywords'])])
    
    # Generate HTML
    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Topic Merge Quality Report</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; background: #f5f5f5; }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; text-align: center; }}
        .header h1 {{ margin: 0; }}
        .tabs {{ display: flex; background: white; border-bottom: 2px solid #eee; position: sticky; top: 0; z-index: 100; }}
        .tab {{ padding: 15px 30px; cursor: pointer; border-bottom: 3px solid transparent; font-weight: 500; }}
        .tab:hover {{ background: #f8f9fa; }}
        .tab.active {{ border-bottom-color: #667eea; color: #667eea; }}
        .tab-content {{ display: none; padding: 20px; }}
        .tab-content.active {{ display: block; }}
        
        /* Stats */
        .stats {{ display: flex; gap: 20px; flex-wrap: wrap; margin-bottom: 20px; }}
        .stat-card {{ background: white; padding: 20px; border-radius: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); text-align: center; min-width: 150px; }}
        .stat-value {{ font-size: 32px; font-weight: bold; color: #667eea; }}
        .stat-label {{ font-size: 12px; color: #666; margin-top: 5px; }}
        
        /* Merge cards */
        .merge-card {{ background: white; padding: 15px; margin: 10px 0; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .merge-good {{ border-left: 4px solid #4CAF50; }}
        .merge-questionable {{ border-left: 4px solid #ff9800; }}
        .merge-fallback {{ border-left: 4px solid #9e9e9e; }}
        .topics-row {{ display: flex; gap: 20px; margin: 10px 0; }}
        .topic-box {{ flex: 1; background: #f8f9fa; padding: 10px; border-radius: 4px; }}
        .topic-box h4 {{ margin: 0 0 8px 0; color: #666; font-size: 12px; text-transform: uppercase; }}
        .keywords {{ display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 10px; }}
        .keyword {{ background: #e3f2fd; color: #1976d2; padding: 2px 8px; border-radius: 12px; font-size: 12px; }}
        .keyword.common {{ background: #c8e6c9; color: #388e3c; }}
        .arrow {{ display: flex; align-items: center; font-size: 24px; color: #666; padding-top: 30px; }}
        .example-tweet {{ background: #fff; border: 1px solid #e0e0e0; padding: 8px; border-radius: 4px; margin: 4px 0; font-size: 12px; color: #555; }}
        .status {{ padding: 4px 8px; border-radius: 4px; font-size: 11px; font-weight: bold; }}
        .status-good {{ background: #c8e6c9; color: #2e7d32; }}
        .status-warn {{ background: #fff3e0; color: #e65100; }}
        .status-fallback {{ background: #f5f5f5; color: #757575; }}
        .verdict-buttons {{ margin-top: 10px; display: flex; gap: 5px; }}
        .verdict-btn {{ padding: 4px 10px; border: none; border-radius: 4px; cursor: pointer; font-size: 11px; }}
        .verdict-btn.good {{ background: #e8f5e9; color: #2e7d32; }}
        .verdict-btn.bad {{ background: #ffebee; color: #c62828; }}
        .marked-good {{ background: #e8f5e9 !important; }}
        .marked-bad {{ background: #ffebee !important; }}
        .hidden {{ display: none; }}
        .filter-bar {{ margin-bottom: 15px; display: flex; gap: 10px; flex-wrap: wrap; }}
        .filter-bar button {{ padding: 8px 16px; border: none; border-radius: 4px; cursor: pointer; }}
        .filter-bar button.active {{ background: #667eea; color: white; }}
        .filter-bar button:not(.active) {{ background: #e0e0e0; }}
        .filter-bar input {{ padding: 8px 15px; border: 1px solid #ddd; border-radius: 20px; width: 250px; }}
        
        /* Tree view */
        .tree-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(400px, 1fr)); gap: 20px; }}
        .tree-card {{ background: white; border-radius: 12px; padding: 15px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
        .tree-header {{ display: flex; align-items: center; gap: 10px; padding-bottom: 10px; border-bottom: 2px solid #eee; margin-bottom: 10px; }}
        .tree-header .badge {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 4px 12px; border-radius: 20px; font-weight: bold; font-size: 13px; }}
        .tree-node {{ position: relative; padding-left: 20px; margin: 6px 0; }}
        .tree-node::before {{ content: ''; position: absolute; left: 0; top: 0; width: 15px; height: 50%; border-left: 2px solid #ddd; border-bottom: 2px solid #ddd; }}
        .tree-node:last-child::before {{ height: 10px; }}
        .tree-node::after {{ content: ''; position: absolute; left: 0; top: 50%; bottom: 0; border-left: 2px solid #ddd; }}
        .tree-node:last-child::after {{ display: none; }}
        .node-content {{ display: inline-flex; align-items: center; gap: 6px; background: #f8f9fa; padding: 4px 10px; border-radius: 6px; border-left: 3px solid #667eea; font-size: 12px; }}
        .node-content:hover {{ background: #e8eaf6; }}
        .expand-btn {{ background: #667eea; color: white; border: none; border-radius: 4px; padding: 2px 6px; font-size: 10px; cursor: pointer; margin-left: 5px; }}
        .children-container {{ margin-left: 12px; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🔍 Topic Merge Quality Report</h1>
        <p style="margin: 5px 0 0 0; opacity: 0.9;">{len(merge_details)} merges analyzed</p>
    </div>
    
    <div class="tabs">
        <div class="tab active" onclick="showTab('overview')">📊 Overview</div>
        <div class="tab" onclick="showTab('merges')">📋 Merge List</div>
        <div class="tab" onclick="showTab('tree')">🌳 Hierarchy Tree</div>
    </div>
    
    <!-- OVERVIEW TAB -->
    <div id="overview" class="tab-content active">
        <div class="stats">
            <div class="stat-card"><div class="stat-value">{len(merge_details)}</div><div class="stat-label">Total Merges</div></div>
            <div class="stat-card"><div class="stat-value">{llm_decisions}</div><div class="stat-label">LLM Decisions</div></div>
            <div class="stat-card"><div class="stat-value">{fallback_decisions}</div><div class="stat-label">Fallbacks</div></div>
            <div class="stat-card"><div class="stat-value">{good_merges}</div><div class="stat-label">Keyword Overlap</div></div>
            <div class="stat-card"><div class="stat-value">{len(trees)}</div><div class="stat-label">Topic Trees</div></div>
            <div class="stat-card"><div class="stat-value">{len(final_topic_ids)}</div><div class="stat-label">Final Topics</div></div>
        </div>
        <div style="background: white; padding: 20px; border-radius: 12px;">
            <h3>Quality Summary</h3>
            <p>✅ <strong>{llm_decisions/len(merge_details)*100:.1f}%</strong> of merges were LLM-guided</p>
            <p>{'✅' if good_merges/len(merge_details) > 0.05 else '⚠️'} <strong>{good_merges}</strong> merges ({good_merges/len(merge_details)*100:.1f}%) have keyword overlap</p>
            <p>💡 Use <strong>Merge List</strong> tab to review individual merges with examples</p>
            <p>🌳 Use <strong>Hierarchy Tree</strong> tab to see how topics merged together</p>
        </div>
    </div>
    
    <!-- MERGE LIST TAB -->
    <div id="merges" class="tab-content">
        <div class="filter-bar">
            <button onclick="filterMerges('all')" class="active" id="btn-all">All</button>
            <button onclick="filterMerges('questionable')" id="btn-questionable">⚠️ Check These</button>
            <button onclick="filterMerges('fallback')" id="btn-fallback">Fallbacks</button>
            <button onclick="filterMerges('marked-bad')" id="btn-marked-bad">❌ Marked Bad</button>
        </div>
        <div id="merge-list">
"""
    
    # Add merge cards (limit to 500 for performance)
    for idx, m in enumerate(merge_details[:500]):
        parent_kw, child_kw = m['parent_keywords'], m['child_keywords']
        common = set(k.lower() for k in parent_kw) & set(k.lower() for k in child_kw)
        has_overlap = len(common) > 0
        
        if m['is_fallback']:
            card_class, status_class, status, data_type = "merge-fallback", "status-fallback", "FALLBACK", "fallback"
        elif has_overlap:
            card_class, status_class, status, data_type = "merge-good", "status-good", "✓ OVERLAP", "good"
        else:
            card_class, status_class, status, data_type = "merge-questionable", "status-warn", "⚠️ CHECK", "questionable"
        
        child_kw_html = ''.join(f'<span class="keyword{"" if k.lower() not in common else " common"}">{k}</span>' for k in child_kw[:6])
        parent_kw_html = ''.join(f'<span class="keyword{"" if k.lower() not in common else " common"}">{k}</span>' for k in parent_kw[:6])
        child_ex = ''.join(f'<div class="example-tweet">"{e}"</div>' for e in m['child_examples']) or '<div style="color:#999;font-size:11px;">No examples</div>'
        parent_ex = ''.join(f'<div class="example-tweet">"{e}"</div>' for e in m['parent_examples']) or '<div style="color:#999;font-size:11px;">No examples</div>'
        
        html += f"""
        <div class="merge-card {card_class}" data-type="{data_type}" id="merge-{idx}">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="color:#999;font-size:11px;">Merge {idx+1} | Iter {m['iteration']}</span>
                <span class="status {status_class}">{status}</span>
            </div>
            <div class="topics-row">
                <div class="topic-box">
                    <h4>🔵 Child (absorbed)</h4>
                    <div style="font-weight:bold;margin-bottom:5px;">Topic {m['child_id']}</div>
                    <div class="keywords">{child_kw_html}</div>
                    {child_ex}
                </div>
                <div class="arrow">→</div>
                <div class="topic-box">
                    <h4>🟢 Parent (kept)</h4>
                    <div style="font-weight:bold;margin-bottom:5px;">Topic {m['parent_id']}</div>
                    <div class="keywords">{parent_kw_html}</div>
                    {parent_ex}
                </div>
            </div>
            <div class="verdict-buttons">
                <button class="verdict-btn good" onclick="markMerge('merge-{idx}','good')">👍 Good</button>
                <button class="verdict-btn bad" onclick="markMerge('merge-{idx}','bad')">👎 Bad</button>
            </div>
        </div>"""
    
    html += """
        </div>
    </div>
    
    <!-- TREE TAB -->
    <div id="tree" class="tab-content">
        <div class="filter-bar">
            <input type="text" id="tree-search" placeholder="🔍 Search by topic ID or keyword..." onkeyup="filterTrees()">
        </div>
        <div class="tree-grid" id="tree-grid">
"""
    
    # Add tree cards
    def render_tree_node(node, is_root=False):
        tid, kw = node['id'], ', '.join(node['keywords'][:4]) if node['keywords'] else 'N/A'
        label, children = node.get('llm_label') or '', node.get('children', [])
        
        if is_root:
            h = f'<div class="tree-card" data-keywords="{kw.lower()}">'
            h += f'<div class="tree-header"><span class="badge">Topic {tid}</span><span style="font-weight:600;">{label}</span></div>'
            h += f'<div style="color:#888;font-size:11px;margin-bottom:10px;">🏷️ {kw}</div>'
            if children:
                h += '<div class="children-container">'
                for c in children:
                    h += render_tree_node(c, False)
                h += '</div>'
            h += '</div>'
        else:
            h = f'<div class="tree-node"><div class="node-content"><strong>T{tid}</strong> <span style="color:#666;">{kw[:25]}...</span> <span style="color:#999;font-size:10px;">iter {node.get("iteration","")}</span>'
            if children:
                h += f'<button class="expand-btn" onclick="toggleNode(this)">+{len(children)}</button>'
            h += '</div>'
            if children:
                h += '<div class="children-container" style="display:none;">'
                for c in children:
                    h += render_tree_node(c, False)
                h += '</div>'
            h += '</div>'
        return h
    
    for tree in trees:
        html += render_tree_node(tree, True)
    
    html += """
        </div>
    </div>
    
    <script>
        function showTab(name) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
            document.querySelector(`.tab[onclick*="${name}"]`).classList.add('active');
            document.getElementById(name).classList.add('active');
        }
        function filterMerges(type) {
            const cards = document.querySelectorAll('.merge-card');
            document.querySelectorAll('.filter-bar button').forEach(b => b.classList.remove('active'));
            document.getElementById('btn-' + type).classList.add('active');
            cards.forEach(c => {
                if (type === 'all') c.classList.remove('hidden');
                else if (type === 'marked-bad') c.classList.toggle('hidden', c.dataset.verdict !== 'bad');
                else c.classList.toggle('hidden', c.dataset.type !== type);
            });
        }
        function markMerge(id, verdict) {
            const card = document.getElementById(id);
            card.classList.remove('marked-good', 'marked-bad');
            card.classList.add('marked-' + verdict);
            card.dataset.verdict = verdict;
            const verdicts = JSON.parse(localStorage.getItem('mergeVerdicts') || '{}');
            verdicts[id] = verdict;
            localStorage.setItem('mergeVerdicts', JSON.stringify(verdicts));
        }
        function toggleNode(btn) {
            const children = btn.closest('.tree-node').querySelector('.children-container');
            if (children) {
                children.style.display = children.style.display === 'none' ? 'block' : 'none';
                btn.textContent = (children.style.display === 'none' ? '+' : '-') + btn.textContent.substring(1);
            }
        }
        function filterTrees() {
            const q = document.getElementById('tree-search').value.toLowerCase();
            document.querySelectorAll('.tree-card').forEach(c => {
                c.style.display = c.textContent.toLowerCase().includes(q) ? 'block' : 'none';
            });
        }
        // Load saved verdicts
        const savedVerdicts = JSON.parse(localStorage.getItem('mergeVerdicts') || '{}');
        for (const [id, v] of Object.entries(savedVerdicts)) {
            const card = document.getElementById(id);
            if (card) { card.classList.add('marked-' + v); card.dataset.verdict = v; }
        }
    </script>
</body>
</html>
"""
    
    report_path = output_dir / "results" / "merge_quality_report.html"
    with open(report_path, 'w') as f:
        f.write(html)
    
    print(f"\n✅ Generated comprehensive report: {report_path}")
    print(f"   📊 Overview | 📋 Merge List | 🌳 Hierarchy Tree")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate comprehensive merge quality report")
    parser.add_argument("output_dir", help="Topic reduction output directory")
    parser.add_argument("--original-info", "-o", help="Path to original topic_info.csv")
    parser.add_argument("--documents", "-d", help="Path to document_topics.csv")
    args = parser.parse_args()
    generate_quality_report(args.output_dir, args.original_info, args.documents)
