"""
Generate two slide-ready grids using Erin's boxplot style, recreated directly
in each panel so x-axis is clipped per-panel (no wasted whitespace).

  slide1_author_identity.png  — user_type + actor_type (1×2, large)
  slide2_content_features.png — 7 content features (3+4 layout)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import numpy as np
import seaborn as sns

BASE = "/path/to/climateweb/engagement_prediction"
TARGET = "engagement_count"
CLIP_Q = 0.95   # clip x-axis at this quantile per panel

df = pd.read_parquet(f"{BASE}/outputs/splits_v2/test.parquet")


MAX_CATS = {"topic": 8}   # per-column category cap for crowded features


def draw_panel(ax, col, title, df, clip_q=CLIP_Q):
    """Erin's style: horizontal boxplot + jittered strip + red mean dot."""
    # order by median descending
    order = (df.groupby(col)[TARGET].median()
               .sort_values(ascending=False).index.tolist())

    # cap number of categories if specified
    if col in MAX_CATS:
        order = order[:MAX_CATS[col]]
        df = df[df[col].isin(order)]

    # clip x-axis per panel
    xmax = df[TARGET].quantile(clip_q)
    clipped = df[df[TARGET] <= xmax].copy()

    # sample for strip (max 3000 pts)
    strip_sample = clipped.sample(min(3000, len(clipped)), random_state=42)

    sns.boxplot(data=clipped, x=TARGET, y=col, order=order,
                orient="h", showfliers=False,
                width=0.5, linewidth=0.8, ax=ax)
    sns.stripplot(data=strip_sample, x=TARGET, y=col, order=order,
                  orient="h", color="black", alpha=0.18, size=2, ax=ax, jitter=True)

    # red mean dots
    means = clipped.groupby(col)[TARGET].mean().reindex(order)
    y_pos = range(len(order))
    ax.scatter(means.values, y_pos, color="red", marker="o", s=36,
               zorder=5, label="mean")

    ax.set_xlim(0, xmax * 1.02)
    ax.set_xlabel(TARGET, fontsize=8, color="#444")
    ax.set_ylabel("")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=5)
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # legend only in first panel
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, fontsize=7, loc="lower right",
                  framealpha=0.6, markerscale=0.8)


# ── Slide 1: Author Identity ─────────────────────────────────────────────────
fig1, axes1 = plt.subplots(1, 2, figsize=(16, 6))
fig1.subplots_adjust(wspace=0.25, left=0.12, right=0.97, top=0.83, bottom=0.12)

draw_panel(axes1[0], "user_type",  "User Type",  df)
draw_panel(axes1[1], "actor_type", "Actor Type", df)

fig1.suptitle(
    "Author Identity  ·  Test Set\n"
    "WHO posts matters most — Audience & politicians drive engagement",
    fontsize=13, fontweight="bold", y=0.98
)

out1 = f"{BASE}/2a_engagement_all_clusters/slide1_author_identity.png"
fig1.savefig(out1, dpi=150, bbox_inches="tight", facecolor="white")
print(f"Saved → {out1}")
plt.close(fig1)


# ── Slide 2: Content Features ────────────────────────────────────────────────
CONTENT = [
    ("sentiment",          "Sentiment"),
    ("dominant_emotion",   "Dominant Emotion"),
    ("rhetorical_style",   "Rhetorical Style"),
    ("label_type",         "Label Type"),
    ("label_consequences", "Label Consequences"),
    ("topic",              "Topic"),
    ("theme",              "Theme"),
]

fig2 = plt.figure(figsize=(18, 10))
gs = gridspec.GridSpec(2, 4, figure=fig2,
                       hspace=0.45, wspace=0.35,
                       left=0.07, right=0.98, top=0.84, bottom=0.08)

# Row 0: cols 0-2 (3 panels), row 1: cols 0-3 (4 panels)
positions = [
    gs[0, 0], gs[0, 1], gs[0, 2],
    gs[1, 0], gs[1, 1], gs[1, 2], gs[1, 3],
]

for pos, (key, title) in zip(positions, CONTENT):
    ax = fig2.add_subplot(pos)
    draw_panel(ax, key, title, df)

fig2.suptitle(
    "Content Features  ·  Test Set\n"
    "WHAT is said shows little consistent signal — distributions cluster near the overall median",
    fontsize=13, fontweight="bold", y=0.98
)

out2 = f"{BASE}/2a_engagement_all_clusters/slide2_content_features.png"
fig2.savefig(out2, dpi=150, bbox_inches="tight", facecolor="white")
print(f"Saved → {out2}")
plt.close(fig2)
