"""Horizontal bar chart: table detection F1 comparison at EoB=0.

Self-contained for Google Colab. Scores match Table tab:results-det-compare.
"""

from pathlib import Path

import matplotlib.pyplot as plt

# group, system, F1. Order matches the manuscript table.
ROWS = [
    ("Prior works", "SheetEncoder", 0.7890),
    ("Prior works", "VLM", 0.2584),
    ("Prior works", "TableSense", 0.7943),
    ("Our baselines", "MD", 0.6692),
    ("Our baselines", "PYXL", 0.6925),
    ("Our Agent", "Qwen XY_MMCG", 0.6556),
    ("Our Agent", "Qwen MM", 0.7644),
]

GROUP_COLORS = {
    "Prior works": "#C9D8F5",
    "Our baselines": "#F6D3C4",
    "Our Agent": "#C8E8D8",
}
GROUP_EDGES = {
    "Prior works": "#8FA8D6",
    "Our baselines": "#D7A48F",
    "Our Agent": "#8FCBB0",
}

# Draw top-to-bottom in table order, with a small gap between groups.
y_positions = []
labels = []
scores = []
colors = []
edges = []
y = 0.0
prev_group = None
for group, system, f1 in ROWS:
    if prev_group is not None and group != prev_group:
        y += 0.55
    y_positions.append(y)
    labels.append(system)
    scores.append(f1)
    colors.append(GROUP_COLORS[group])
    edges.append(GROUP_EDGES[group])
    prev_group = group
    y += 1.0

max_y = max(y_positions)

fig, ax = plt.subplots(figsize=(7.4, 4.8))
bars = ax.barh(
    y_positions,
    scores,
    color=colors,
    edgecolor=edges,
    linewidth=0.7,
    height=0.72,
)

best = max(scores)
for bar, score in zip(bars, scores):
    weight = "bold" if score == best else "normal"
    ax.text(
        score + 0.015,
        bar.get_y() + bar.get_height() / 2,
        f"{score:.4f}",
        va="center",
        ha="left",
        fontsize=8,
        fontweight=weight,
    )

ax.set_yticks(y_positions)
ax.set_yticklabels(labels)
ax.set_xlabel("Detection F1 (EoB = 0)")
ax.set_xlim(0, 1.12)
ax.set_ylim(-0.55, max_y + 0.55)
ax.invert_yaxis()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.7)
ax.set_axisbelow(True)

handles = [
    plt.Rectangle((0, 0), 1, 1, facecolor=GROUP_COLORS[group], edgecolor=GROUP_EDGES[group])
    for group in ("Prior works", "Our baselines", "Our Agent")
]
ax.legend(
    handles,
    ["Prior works", "Our baselines", "Our Agent"],
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.16),
    ncol=3,
    borderaxespad=0.0,
)

fig.tight_layout()
fig.subplots_adjust(bottom=0.20)

pdf_path = "fig_detection_compare.pdf"
png_path = "fig_detection_compare.png"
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
