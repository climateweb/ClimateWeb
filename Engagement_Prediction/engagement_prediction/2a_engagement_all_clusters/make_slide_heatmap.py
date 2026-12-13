"""
Section 4 heatmap for slides: 3×3 grid of horizontal bar charts.
Each panel = one feature group. Bars = median engagement per category.
Wide 16:9 layout suitable for presentation slides.
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

# ── Load test split ──────────────────────────────────────────────────────────
BASE = "/path/to/climateweb/engagement_prediction"
df = pd.read_parquet(f"{BASE}/outputs/splits_v2/test.parquet")
TARGET = "engagement_count"
OVERALL_MEDIAN = df[TARGET].median()          # ≈ 4.0

GROUPS = [
    ("User Type",         "user_type"),
    ("Actor Type",        "actor_type"),
    ("Sentiment",         "sentiment"),
    ("Dominant Emotion",  "dominant_emotion"),
    ("Rhetorical Style",  "rhetorical_style"),
    ("Label Type",        "label_type"),
    ("Label Consequences","label_consequences"),
    ("Topic",             "topic"),
    ("Theme",             "theme"),
]

# ── Colormap ─────────────────────────────────────────────────────────────────
VMIN, VMAX = 0, 35
norm  = mcolors.TwoSlopeNorm(vmin=VMIN, vcenter=OVERALL_MEDIAN, vmax=VMAX)
cmap  = plt.cm.RdYlGn

# ── Build figure (3 cols × 3 rows, 16:9) ─────────────────────────────────────
NCOLS, NROWS = 3, 3
fig, axes = plt.subplots(NROWS, NCOLS, figsize=(18, 10))
fig.patch.set_facecolor("#1a1a2e")

for idx, (title, col) in enumerate(GROUPS):
    ax = axes[idx // NCOLS][idx % NCOLS]
    ax.set_facecolor("#16213e")

    # compute stats
    grp = (df.groupby(col)[TARGET]
             .agg(median="median", count="count")
             .reset_index()
             .sort_values("median", ascending=False))

    # cap at 12 rows: top 6 + bottom 6 (avoids crowding in panels like Topic)
    MAX_ROWS = 12
    if len(grp) > MAX_ROWS:
        half = MAX_ROWS // 2
        grp = pd.concat([grp.head(half), grp.tail(half)]).drop_duplicates()

    grp = grp.sort_values("median", ascending=True)

    # shorten long labels
    grp[col] = grp[col].astype(str).str[:22]

    medians = grp["median"].values
    labels  = grp[col].values
    y       = np.arange(len(labels))

    # color each bar by its median value
    colors = [cmap(norm(m)) for m in medians]

    bars = ax.barh(y, medians, color=colors, height=0.65, edgecolor="none")

    # reference line at overall median
    ax.axvline(OVERALL_MEDIAN, color="white", linewidth=0.8,
               linestyle="--", alpha=0.6)

    # value labels inside bars
    for bar, med in zip(bars, medians):
        w = bar.get_width()
        ax.text(max(w - 0.3, 0.2), bar.get_y() + bar.get_height()/2,
                f"{med:.1f}", va="center", ha="right",
                fontsize=7, color="black", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8, color="white")
    ax.set_xlabel("Median Engagement", fontsize=8, color="#aaaaaa")
    ax.set_title(title, fontsize=10, color="white", fontweight="bold", pad=4)
    ax.tick_params(colors="#aaaaaa", labelsize=7)
    ax.spines[:].set_visible(False)
    ax.set_xlim(0, max(medians.max() * 1.15, OVERALL_MEDIAN * 2))

# ── Global title & colorbar ───────────────────────────────────────────────────
fig.suptitle(
    "Median Engagement by Feature Group  |  Test Set  |  Dashed line = overall median (4.0)",
    fontsize=12, color="white", y=1.01
)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=axes, orientation="horizontal",
                    fraction=0.02, pad=0.08, shrink=0.5)
cbar.set_label("Median Engagement Count", color="white", fontsize=9)
cbar.ax.tick_params(colors="white", labelsize=8)
cbar.outline.set_edgecolor("white")

plt.tight_layout(rect=[0, 0.05, 1, 1])
out = f"{BASE}/2a_engagement_all_clusters/section4_heatmap_slide.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Saved → {out}")
