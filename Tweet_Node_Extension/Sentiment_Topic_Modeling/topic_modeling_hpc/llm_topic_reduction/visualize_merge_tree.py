#!/usr/bin/env python3
"""
Visualize Topic Merge Tree with Names
======================================

Creates interactive and static visualizations of the LLM-guided topic merging process,
showing parent-child relationships along with topic names/keywords.

Usage:
    python visualize_merge_tree.py [--interactive] [--focus TOPIC_ID] [--max-depth N]

Options:
    --interactive    Create interactive Plotly visualization (HTML)
    --focus ID       Focus on specific topic and its ancestors/descendants
    --max-depth N    Limit tree depth for cleaner visualization (default: all)
    --show-all       Show all topics including small ones
"""

import json
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict, deque
import argparse


def load_data(base_path: Path):
    """Load merge history and topic information."""
    # Load merge history
    merge_file = base_path / "results" / "merge_history.jsonl"
    merges = []
    with open(merge_file, 'r') as f:
        for line in f:
            merges.append(json.loads(line))
    
    # Load topic info
    topic_file = base_path / "results" / "topic_info.csv"
    if not topic_file.exists():
        topic_file = base_path / "topic_info.csv"
    topic_info = pd.read_csv(topic_file)
    
    return merges, topic_info


def get_topic_label(topic_id: int, topic_info: pd.DataFrame, max_words: int = 3) -> str:
    """Get a readable label for a topic."""
    if topic_id == -1:
        return "Outliers"
    
    topic_row = topic_info[topic_info['Topic'] == topic_id]
    if topic_row.empty:
        return f"Topic {topic_id}"
    
    # Get representation (top keywords)
    rep = topic_row['Representation'].iloc[0]
    if pd.notna(rep):
        # Parse representation string to get keywords
        # Format is typically: "['word1', 'word2', ...]"
        try:
            words = eval(rep)  # Safe here since we control the input
            keywords = ', '.join(words[:max_words])
            return f"T{topic_id}: {keywords}"
        except:
            pass
    
    # Fallback to name if available
    if 'Name' in topic_row.columns and pd.notna(topic_row['Name'].iloc[0]):
        name = topic_row['Name'].iloc[0]
        # Truncate long names
        if len(name) > 40:
            name = name[:37] + "..."
        return f"T{topic_id}: {name}"
    
    # Get count for context
    count = topic_row['Count'].iloc[0] if 'Count' in topic_row.columns else 0
    return f"T{topic_id} ({count:,} docs)"


def build_merge_graph(merges: list, topic_info: pd.DataFrame):
    """Build directed graph from merge history."""
    G = nx.DiGraph()
    
    # Add all final topics as nodes
    for _, row in topic_info.iterrows():
        topic_id = row['Topic']
        label = get_topic_label(topic_id, topic_info)
        count = row['Count'] if 'Count' in topic_info.columns else 0
        G.add_node(topic_id, label=label, count=count, final=True)
    
    # Track which topics have been merged (disappeared)
    merged_topics = set()
    parent_topics = set()
    
    # Add merge edges (child -> parent)
    for merge in merges:
        # Handle both formats: merged can be a single ID or [topic1, topic2]
        merged_field = merge['merged']
        if isinstance(merged_field, list):
            # Find which topic was actually merged (the one that's not the parent)
            parent = merge['into']
            children = [t for t in merged_field if t != parent]
            if not children:
                # Both topics in the list are the same? Skip this
                continue
            child = children[0]  # The topic that was merged away
        else:
            child = merged_field
            parent = merge['into']
        
        reason = merge.get('reason', '')
        
        merged_topics.add(child)
        parent_topics.add(parent)
        
        # Add intermediate nodes if they don't exist
        if child not in G:
            label = f"T{child}"  # Intermediate topic
            G.add_node(child, label=label, count=0, final=False)
        
        if parent not in G:
            label = f"T{parent}"
            G.add_node(parent, label=label, count=0, final=False)
        
        # Add edge from child to parent
        G.add_edge(child, parent, reason=reason[:50])  # Truncate reason
    
    # Identify root topics (final topics that were never merged into others)
    root_topics = parent_topics - merged_topics
    
    # Update node attributes
    for node in G.nodes():
        G.nodes[node]['is_root'] = node in root_topics
        G.nodes[node]['was_merged'] = node in merged_topics
    
    return G, root_topics


def get_subgraph(G: nx.DiGraph, focus_topic: int, max_depth: int = None):
    """Extract subgraph focused on a specific topic."""
    # Get all ancestors (topics that merged into this one)
    ancestors = nx.ancestors(G, focus_topic)
    
    # Get all descendants (topics this merged into)
    descendants = nx.descendants(G, focus_topic)
    
    # Combine with focus topic
    nodes = ancestors | descendants | {focus_topic}
    
    # Optionally limit by depth
    if max_depth:
        # BFS to limit depth
        limited_nodes = {focus_topic}
        queue = deque([(focus_topic, 0)])
        visited = {focus_topic}
        
        while queue:
            node, depth = queue.popleft()
            if depth >= max_depth:
                continue
            
            # Add predecessors (children)
            for pred in G.predecessors(node):
                if pred not in visited:
                    limited_nodes.add(pred)
                    visited.add(pred)
                    queue.append((pred, depth + 1))
            
            # Add successors (parents)
            for succ in G.successors(node):
                if succ not in visited:
                    limited_nodes.add(succ)
                    visited.add(succ)
                    queue.append((succ, depth + 1))
        
        nodes = limited_nodes
    
    return G.subgraph(nodes).copy()


def create_static_visualization(G: nx.DiGraph, output_path: Path, title: str = "Topic Merge Tree"):
    """Create static matplotlib visualization."""
    plt.figure(figsize=(20, 12))
    
    # Use hierarchical layout
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # Separate nodes by type
    root_nodes = [n for n in G.nodes() if G.nodes[n].get('is_root', False)]
    final_nodes = [n for n in G.nodes() if G.nodes[n].get('final', False) and not G.nodes[n].get('is_root', False)]
    intermediate_nodes = [n for n in G.nodes() if not G.nodes[n].get('final', False)]
    
    # Draw nodes with different colors
    nx.draw_networkx_nodes(G, pos, nodelist=root_nodes, 
                          node_color='lightgreen', node_size=2000, 
                          label='Final Root Topics', alpha=0.9)
    nx.draw_networkx_nodes(G, pos, nodelist=final_nodes,
                          node_color='lightblue', node_size=1500,
                          label='Final Topics', alpha=0.8)
    nx.draw_networkx_nodes(G, pos, nodelist=intermediate_nodes,
                          node_color='lightgray', node_size=1000,
                          label='Merged Topics', alpha=0.6)
    
    # Draw edges
    nx.draw_networkx_edges(G, pos, edge_color='gray', arrows=True,
                          arrowsize=20, width=1.5, alpha=0.5)
    
    # Draw labels
    labels = {n: G.nodes[n]['label'] for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels, font_size=8, font_weight='bold')
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.legend(loc='upper left', fontsize=12)
    plt.axis('off')
    plt.tight_layout()
    
    # Save
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Static visualization saved to: {output_path}")
    plt.close()


def create_interactive_visualization(G: nx.DiGraph, output_path: Path, title: str = "Topic Merge Tree"):
    """Create interactive Plotly visualization."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("⚠ Plotly not installed. Install with: pip install plotly")
        return
    
    # Use hierarchical layout
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # Create edge traces
    edge_traces = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_trace = go.Scatter(
            x=[x0, x1, None],
            y=[y0, y1, None],
            mode='lines',
            line=dict(width=1, color='gray'),
            hoverinfo='none',
            showlegend=False
        )
        edge_traces.append(edge_trace)
    
    # Create node traces by type
    root_nodes = [n for n in G.nodes() if G.nodes[n].get('is_root', False)]
    final_nodes = [n for n in G.nodes() if G.nodes[n].get('final', False) and not G.nodes[n].get('is_root', False)]
    intermediate_nodes = [n for n in G.nodes() if not G.nodes[n].get('final', False)]
    
    node_traces = []
    
    # Root topics
    if root_nodes:
        x = [pos[n][0] for n in root_nodes]
        y = [pos[n][1] for n in root_nodes]
        labels = [G.nodes[n]['label'] for n in root_nodes]
        counts = [G.nodes[n].get('count', 0) for n in root_nodes]
        hover_text = [f"{label}<br>Documents: {count:,}" for label, count in zip(labels, counts)]
        
        root_trace = go.Scatter(
            x=x, y=y,
            mode='markers+text',
            text=labels,
            textposition='top center',
            hovertext=hover_text,
            hoverinfo='text',
            marker=dict(size=20, color='lightgreen', line=dict(width=2, color='darkgreen')),
            name='Final Root Topics',
            showlegend=True
        )
        node_traces.append(root_trace)
    
    # Final topics
    if final_nodes:
        x = [pos[n][0] for n in final_nodes]
        y = [pos[n][1] for n in final_nodes]
        labels = [G.nodes[n]['label'] for n in final_nodes]
        counts = [G.nodes[n].get('count', 0) for n in final_nodes]
        hover_text = [f"{label}<br>Documents: {count:,}" for label, count in zip(labels, counts)]
        
        final_trace = go.Scatter(
            x=x, y=y,
            mode='markers+text',
            text=labels,
            textposition='top center',
            hovertext=hover_text,
            hoverinfo='text',
            marker=dict(size=15, color='lightblue', line=dict(width=2, color='darkblue')),
            name='Final Topics',
            showlegend=True
        )
        node_traces.append(final_trace)
    
    # Intermediate topics
    if intermediate_nodes:
        x = [pos[n][0] for n in intermediate_nodes]
        y = [pos[n][1] for n in intermediate_nodes]
        labels = [G.nodes[n]['label'] for n in intermediate_nodes]
        
        intermediate_trace = go.Scatter(
            x=x, y=y,
            mode='markers+text',
            text=labels,
            textposition='top center',
            hovertext=labels,
            hoverinfo='text',
            marker=dict(size=10, color='lightgray', line=dict(width=1, color='gray')),
            name='Merged Topics',
            showlegend=True
        )
        node_traces.append(intermediate_trace)
    
    # Create figure
    fig = go.Figure(data=edge_traces + node_traces,
                   layout=go.Layout(
                       title=title,
                       showlegend=True,
                       hovermode='closest',
                       margin=dict(b=0, l=0, r=0, t=40),
                       xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                       yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                       height=800
                   ))
    
    # Save
    fig.write_html(output_path)
    print(f"✓ Interactive visualization saved to: {output_path}")


def print_merge_statistics(G: nx.DiGraph, merges: list):
    """Print statistics about the merge tree."""
    print("\n" + "="*60)
    print("MERGE TREE STATISTICS")
    print("="*60)
    
    total_nodes = G.number_of_nodes()
    total_edges = G.number_of_edges()
    root_nodes = [n for n in G.nodes() if G.nodes[n].get('is_root', False)]
    final_nodes = [n for n in G.nodes() if G.nodes[n].get('final', False)]
    
    print(f"\nTotal topics in tree: {total_nodes}")
    print(f"Total merge operations: {total_edges}")
    print(f"Final topics (roots): {len(root_nodes)}")
    print(f"Topics that were merged away: {total_nodes - len(final_nodes)}")
    
    # Find topics with most children (most merges into them)
    in_degrees = dict(G.in_degree())
    top_parents = sorted(in_degrees.items(), key=lambda x: x[1], reverse=True)[:10]
    
    print(f"\nTop 10 Topics by Number of Merges Received:")
    print("-" * 60)
    for topic_id, num_merges in top_parents:
        if num_merges > 0:
            label = G.nodes[topic_id]['label']
            count = G.nodes[topic_id].get('count', 0)
            print(f"  {label} - {num_merges} merges ({count:,} docs)")
    
    # Find longest merge chains
    print(f"\nLongest Merge Chains:")
    print("-" * 60)
    
    # Find all root topics
    roots = [n for n in G.nodes() if G.out_degree(n) == 0 and G.in_degree(n) > 0]
    
    max_depth = 0
    longest_chain = []
    
    for root in roots:
        # Find longest path to this root
        for node in G.nodes():
            if G.in_degree(node) == 0:  # Leaf node
                try:
                    paths = list(nx.all_simple_paths(G, node, root))
                    for path in paths:
                        if len(path) > max_depth:
                            max_depth = len(path)
                            longest_chain = path
                except:
                    pass
    
    if longest_chain:
        print(f"  Depth: {max_depth - 1} merges")
        print(f"  Chain:")
        for topic_id in longest_chain:
            label = G.nodes[topic_id]['label']
            print(f"    → {label}")
    
    print("\n" + "="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Visualize topic merge tree with names")
    parser.add_argument('--interactive', action='store_true', 
                       help='Create interactive Plotly visualization')
    parser.add_argument('--focus', type=int, metavar='TOPIC_ID',
                       help='Focus visualization on specific topic')
    parser.add_argument('--max-depth', type=int, metavar='N',
                       help='Limit tree depth for focused view')
    parser.add_argument('--show-all', action='store_true',
                       help='Show all topics including small ones')
    
    args = parser.parse_args()
    
    # Find base path
    base_path = Path(__file__).parent / "qwen_30b_58topics"
    if not base_path.exists():
        # Try output directory
        base_path = Path(__file__).parent / "output" / "qwen_30b_top10keywords" / "final_model"
    
    if not base_path.exists():
        print(f"❌ Could not find results directory")
        print(f"   Searched: {base_path}")
        return 1
    
    print(f"📂 Loading data from: {base_path}")
    
    # Load data
    merges, topic_info = load_data(base_path)
    print(f"✓ Loaded {len(merges)} merges and {len(topic_info)} topics")
    
    # Build graph
    G, root_topics = build_merge_graph(merges, topic_info)
    print(f"✓ Built merge graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Print statistics
    print_merge_statistics(G, merges)
    
    # Focus on specific topic if requested
    if args.focus:
        if args.focus not in G:
            print(f"❌ Topic {args.focus} not found in graph")
            return 1
        
        print(f"\n🔍 Focusing on topic {args.focus}")
        G = get_subgraph(G, args.focus, args.max_depth)
        print(f"   Subgraph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        title = f"Merge Tree for Topic {args.focus}"
    else:
        title = f"Complete Topic Merge Tree ({len(root_topics)} final topics)"
    
    # Create visualizations
    output_dir = Path(__file__).parent / "visualizations"
    output_dir.mkdir(exist_ok=True)
    
    if args.interactive:
        output_file = output_dir / "merge_tree_interactive.html"
        create_interactive_visualization(G, output_file, title)
    else:
        output_file = output_dir / "merge_tree.png"
        create_static_visualization(G, output_file, title)
    
    print(f"\n✅ Visualization complete!")
    print(f"   Output: {output_file}")
    
    # Export merge tree data
    export_file = output_dir / "merge_tree_data.csv"
    
    # Create dataframe with all edges
    edges_data = []
    for child, parent in G.edges():
        edges_data.append({
            'Child_Topic': child,
            'Child_Label': G.nodes[child]['label'],
            'Parent_Topic': parent,
            'Parent_Label': G.nodes[parent]['label'],
            'Merge_Reason': G.edges[child, parent].get('reason', '')
        })
    
    if edges_data:
        df_edges = pd.DataFrame(edges_data)
        df_edges.to_csv(export_file, index=False)
        print(f"   Data: {export_file}")
    
    return 0


if __name__ == '__main__':
    exit(main())
