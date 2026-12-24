"""Grouped horizontal bar chart: content extraction F1 comparison.

Self-contained for Google Colab. Scores match Table tab:results-ext-compare.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# group, system, micro F1, macro F1, end-to-end F1. Order matches the manuscript table.
ROWS = [
    ("Our baselines", "MD", 0.3984, 0.4126, 0.3527),
    ("Our baselines", "PYXL", 0.6513, 0.6372, 0.5759),
    ("Our Agent", "Gemini XY_MMCG", 0.8567, 0.7879, 0.7278),
    ("Our Agent", "Gemini XY_DET", 0.8768, 0.8054, 0.7211),
    ("Our Agent", "Qwen XY_MM", 0.8663, 0.8179, 0.7585),
]

METRICS = ["Micro F1", "Macro F1", "End-to-end F1"]
METRIC_COLORS = ["#E3C7F2", "#F6E3A6", "#F4C5D4"]
METRIC_EDGES = ["#B48DCC", "#D2B56A", "#D494A8"]

centers = []
labels = []
y = 0.0
prev_group = None
for group, system, *_scores in ROWS:
    if prev_group is not None and group != prev_group:
        y += 0.55
    centers.append(y)
    labels.append(system)
    prev_group = group
    y += 1.15

centers = np.array(centers)
height = 0.30
offsets = [-height, 0.0, height]
best = [max(row[i] for row in ROWS) for i in range(2, 5)]

fig, ax = plt.subplots(figsize=(7.6, 5.4))
for metric_idx, (metric, color, edge, offset) in enumerate(
    zip(METRICS, METRIC_COLORS, METRIC_EDGES, offsets)
):
    values = [row[metric_idx + 2] for row in ROWS]
    bars = ax.barh(
        centers + offset,
        values,
        height=height,
        color=color,
        edgecolor=edge,
        linewidth=0.7,
        label=metric,
    )
    for bar, score in zip(bars, values):
        ax.text(
            score + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.4f}",
            va="center",
            ha="left",
            fontsize=7,
            fontweight="bold" if score == best[metric_idx] else "normal",
        )

ax.set_yticks(centers)
ax.set_yticklabels(labels)
ax.set_xlabel("Content extraction F1")
ax.set_xlim(0, 1.14)
ax.set_ylim(centers.min() - 0.55, centers.max() + 0.55)
ax.invert_yaxis()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.7)
ax.set_axisbelow(True)
ax.legend(
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.14),
    ncol=3,
    borderaxespad=0.0,
)

fig.tight_layout()
fig.subplots_adjust(bottom=0.18)

pdf_path = "fig_extraction_compare.pdf"
png_path = "fig_extraction_compare.png"
fig.savefig(pdf_path, bbox_inches="tight")
fig.savefig(png_path, dpi=200, bbox_inches="tight")
plt.show()

try:
    from google.colab import files

    files.download(pdf_path)
    files.download(png_path)
except ImportError:
    print(Path(pdf_path).resolve())
    print(Path(png_path).resolve())
