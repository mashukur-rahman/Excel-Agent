"""Vertical bar chart: Gemini micro token efficiency.

Self-contained for Google Colab. Scores match Table tab:results-eff-compare.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# system, micro efficiency. Order matches the manuscript table.
ROWS = [
    ("MD", 0.0250),
    ("PYXL", 0.0467),
    ("XY_MMCG", 0.0522),
    ("DET", 0.1355),
]

SYSTEM_COLORS = {
    "MD": "#F4C7C3",
    "PYXL": "#C7D9F4",
    "XY_MMCG": "#F3E0A8",
    "DET": "#C9E6D8",
}
SYSTEM_EDGES = {
    "MD": "#D49A96",
    "PYXL": "#8EADD6",
    "XY_MMCG": "#D2B56A",
    "DET": "#8FCBB0",
}

labels = [row[0] for row in ROWS]
values = [row[1] for row in ROWS]
x = np.arange(len(ROWS))
colors = [SYSTEM_COLORS[name] for name in labels]
edges = [SYSTEM_EDGES[name] for name in labels]

fig, ax = plt.subplots(figsize=(6.4, 4.2))
bars = ax.bar(
    x,
    values,
    color=colors,
    edgecolor=edges,
    linewidth=0.7,
    width=0.68,
)

best = max(values)
ymax = max(values)
ax.set_ylim(0, ymax * 1.18)
for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + ymax * 0.03,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold" if value == best else "normal",
    )

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Micro efficiency")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.7)
ax.set_axisbelow(True)

handles = [
    plt.Rectangle((0, 0), 1, 1, facecolor=SYSTEM_COLORS[name], edgecolor=SYSTEM_EDGES[name])
    for name in labels
]
ax.legend(
    handles,
    labels,
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=4,
    borderaxespad=0.0,
)

fig.tight_layout()
fig.subplots_adjust(bottom=0.20)

pdf_path = "fig_efficiency_compare.pdf"
png_path = "fig_efficiency_compare.png"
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
