"""
Create summary heatmap: Broker Type Significance across all domains
Shows % of significant outcomes (p<0.05) for each domain
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Summary data collected from all analyses
# Format: Domain → (Total variables, Significant variables, Significant %)

DOMAIN_SUMMARY = {
    "Sentiment": {
        "total": 2,
        "significant": 1,
        "description": "Authored sentiment only"
    },
    "Emotion": {
        "total": 12,
        "significant": 11,
        "description": "11/12 emotions show broker type differences"
    },
    "Rhetorical": {
        "total": 10,
        "significant": 5,
        "description": "Logical reasoning, Pos Self, Authored entropy, Rec negative, Rec entropy"
    },
    "Topic": {
        "total": 71,
        "significant": 40,
        "description": "~56% of topic variables (policy, adaptation, science, funding, etc.)"
    },
    "Visualization": {
        "total": 21,
        "significant": 15,
        "description": "VT & VC: 6/8 VT types + 9/13 VC issues"
    }
}

# Broker type specific patterns (which brokers drive significance)
BROKER_PATTERNS = {
    "Liaison": {
        "Sentiment": "Lower authored",
        "Emotion": "Lower joy/opt, higher anger",
        "Rhetorical": "Lower diversity, diverse replies",
        "Topic": "Avoids policy/science",
        "Visualization": "Fewer formats, less content"
    },
    "Itinerant": {
        "Sentiment": "Not significant",
        "Emotion": "Highest joy/optimism",
        "Rhetorical": "Not major driver",
        "Topic": "Adaptation/solutions focus",
        "Visualization": "Prefers photos"
    },
    "Representative": {
        "Sentiment": "Not significant",
        "Emotion": "Mid-range",
        "Rhetorical": "Lower negative received",
        "Topic": "Standard engagement",
        "Visualization": "Standard"
    },
    "Coordinator": {
        "Sentiment": "Baseline (not sig)",
        "Emotion": "Baseline",
        "Rhetorical": "Baseline",
        "Topic": "Baseline",
        "Visualization": "Baseline"
    },
    "Gatekeeper": {
        "Sentiment": "Not significant",
        "Emotion": "Not major",
        "Rhetorical": "Not major",
        "Topic": "Not major",
        "Visualization": "Prefers memes"
    }
}

def create_domain_summary_heatmap():
    """Create heatmap showing significance % for each domain"""
    
    domains = list(DOMAIN_SUMMARY.keys())
    sig_pct = [
        (DOMAIN_SUMMARY[d]["significant"] / DOMAIN_SUMMARY[d]["total"]) * 100 
        for d in domains
    ]
    
    # Create dataframe for heatmap
    data = pd.DataFrame({
        "Domain": domains,
        "% Significant\n(p<0.05)": sig_pct,
        "N Variables": [DOMAIN_SUMMARY[d]["total"] for d in domains],
        "N Significant": [DOMAIN_SUMMARY[d]["significant"] for d in domains]
    })
    
    # Create heatmap-style visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: % Significant
    colors = ['#2ecc71' if x >= 70 else '#f39c12' if x >= 50 else '#e74c3c' for x in sig_pct]
    bars = ax1.barh(domains, sig_pct, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_xlabel("% of Variables Showing Significant\nBroker Type Differences (p<0.05)", fontsize=11, fontweight='bold')
    ax1.set_title("Significance by Domain", fontsize=13, fontweight='bold')
    ax1.set_xlim(0, 100)
    
    # Add percentage labels
    for i, (bar, pct) in enumerate(zip(bars, sig_pct)):
        ax1.text(pct + 2, i, f'{pct:.0f}%', va='center', fontweight='bold', fontsize=10)
    
    # Add count labels
    for i, d in enumerate(domains):
        count = f"{DOMAIN_SUMMARY[d]['significant']}/{DOMAIN_SUMMARY[d]['total']}"
        ax1.text(2, i, count, va='center', ha='left', fontweight='bold', 
                color='white', fontsize=9)
    
    ax1.grid(axis='x', alpha=0.3)
    
    # Plot 2: Summary table
    ax2.axis('tight')
    ax2.axis('off')
    
    table_data = []
    for d in domains:
        table_data.append([
            d,
            f"{DOMAIN_SUMMARY[d]['significant']}/{DOMAIN_SUMMARY[d]['total']}",
            f"{(DOMAIN_SUMMARY[d]['significant']/DOMAIN_SUMMARY[d]['total']*100):.0f}%",
            DOMAIN_SUMMARY[d]['description']
        ])
    
    table = ax2.table(
        cellText=table_data,
        colLabels=['Domain', 'Significant', '%', 'Notes'],
        cellLoc='left',
        loc='center',
        colWidths=[0.15, 0.12, 0.08, 0.65]
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.5)
    
    # Style header
    for i in range(4):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(table_data) + 1):
        for j in range(4):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ecf0f1')
            else:
                table[(i, j)].set_facecolor('white')
    
    plt.tight_layout()
    os.makedirs('output', exist_ok=True)
    plt.savefig('output/figure_broker_type_domain_significance_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ Saved: output/figure_broker_type_domain_significance_summary.png")


def create_broker_type_heatmap():
    """
    Create heatmap: Domains vs Broker Types
    Values: Which brokers drive significance in each domain
    """
    
    # Create binary indicators for which brokers matter
    broker_types = ["Liaison", "Itinerant", "Representative", "Coordinator", "Gatekeeper"]
    domains = ["Sentiment", "Emotion", "Rhetorical", "Topic", "Visualization"]
    
    # Heuristic: Liaison drives most effects, Itinerant second, etc.
    # Value = number of unique findings for that broker in that domain
    data_dict = {
        "Liaison": [1, 1, 1, 1, 1],           # Liaison significant in all
        "Itinerant": [0, 1, 0, 1, 1],        # Itinerant in Emotion, Topic, Visual
        "Representative": [0, 0, 1, 0, 0],   # Representative in Rhetorical only
        "Gatekeeper": [0, 0, 0, 0, 1],       # Gatekeeper in Visual (memes)
        "Coordinator": [0, 0, 0, 0, 0],      # Baseline
    }
    
    heatmap_data = pd.DataFrame(data_dict, index=domains)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Create heatmap
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt='d',
        cmap='RdYlGn',
        cbar_kws={'label': 'Number of Significant Findings'},
        linewidths=2,
        linecolor='white',
        ax=ax,
        vmin=0,
        vmax=1,
        cbar=False
    )
    
    ax.set_title("Broker Type Significance Drivers by Domain\n(✓ = Broker type drives significance; □ = No major effect)", 
                 fontsize=13, fontweight='bold', pad=20)
    ax.set_xlabel("Broker Type", fontsize=11, fontweight='bold')
    ax.set_ylabel("Outcome Domain", fontsize=11, fontweight='bold')
    
    # Custom tick labels
    ax.set_yticklabels(domains, rotation=0)
    ax.set_xticklabels(broker_types, rotation=45, ha='right')
    
    plt.tight_layout()
    os.makedirs('output', exist_ok=True)
    plt.savefig('output/figure_broker_type_domain_drivers.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ Saved: output/figure_broker_type_domain_drivers.png")


def create_comprehensive_summary_table():
    """Create comprehensive summary table as CSV"""
    
    summary_rows = []
    for domain in ["Sentiment", "Emotion", "Rhetorical", "Topic", "Visualization"]:
        info = DOMAIN_SUMMARY[domain]
        row = {
            "Domain": domain,
            "Total Variables": info["total"],
            "Significant (p<0.05)": info["significant"],
            "% Significant": f"{(info['significant']/info['total']*100):.1f}%",
            "Key Findings": info["description"]
        }
        summary_rows.append(row)
    
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv('output/broker_type_domain_significance_summary.csv', index=False)
    
    print("✓ Saved: output/broker_type_domain_significance_summary.csv")
    print("\nDomain Significance Summary:")
    print(summary_df.to_string(index=False))


def create_broker_driver_table():
    """Create table showing which brokers drive significance in each domain"""
    
    driver_data = {
        "Domain": [],
        "Primary Driver": [],
        "Secondary Drivers": [],
        "Non-Drivers": []
    }
    
    drivers_spec = {
        "Sentiment": {
            "primary": "Liaison",
            "secondary": "None",
            "non": "Itinerant, Representative, Gatekeeper"
        },
        "Emotion": {
            "primary": "Liaison",
            "secondary": "Itinerant (positive emotions)",
            "non": "Gatekeeper, Coordinator"
        },
        "Rhetorical": {
            "primary": "Liaison",
            "secondary": "Representative (received)",
            "non": "Gatekeeper, Itinerant, Coordinator"
        },
        "Topic": {
            "primary": "Liaison (avoids topics)",
            "secondary": "Itinerant (solutions focus)",
            "non": "Gatekeeper, Coordinator"
        },
        "Visualization": {
            "primary": "Liaison (fewer formats)",
            "secondary": "Itinerant (photos), Gatekeeper (memes)",
            "non": "Coordinator"
        }
    }
    
    for domain in ["Sentiment", "Emotion", "Rhetorical", "Topic", "Visualization"]:
        driver_data["Domain"].append(domain)
        driver_data["Primary Driver"].append(drivers_spec[domain]["primary"])
        driver_data["Secondary Drivers"].append(drivers_spec[domain]["secondary"])
        driver_data["Non-Drivers"].append(drivers_spec[domain]["non"])
    
    driver_df = pd.DataFrame(driver_data)
    driver_df.to_csv('output/broker_type_drivers_by_domain.csv', index=False)
    
    print("\nBroker Type Drivers by Domain:")
    print(driver_df.to_string(index=False))
    print("\n✓ Saved: output/broker_type_drivers_by_domain.csv")


if __name__ == "__main__":
    print("=" * 80)
    print("Creating Broker Type × Domain Significance Summary")
    print("=" * 80)
    
    create_comprehensive_summary_table()
    print()
    create_broker_driver_table()
    print()
    create_domain_summary_heatmap()
    create_broker_type_heatmap()
    
    print("\n" + "=" * 80)
    print("✓ All summary visualizations complete")
    print("=" * 80)
