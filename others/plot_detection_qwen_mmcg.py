"""Grouped bar chart: Qwen XY_MMCG vs Qwen MMCG table detection."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

metrics = ["Precision", "Recall", "F1"]
xy_mmcg = [0.7224, 0.8852, 0.7956]
mmcg = [0.8471, 0.8852, 0.8657]

x = np.arange(len(metrics))
width = 0.36

fig, ax = plt.subplots(figsize=(6.2, 4.4))
bars_full = ax.bar(
    x - width / 2, xy_mmcg, width, label="XY_MMCG",
    color="#B7D7E8", edgecolor="#7AA8C2", linewidth=0.6,
)
bars_best = ax.bar(
    x + width / 2, mmcg, width, label="MMCG",
    color="#F6CDB8", edgecolor="#D7A48C", linewidth=0.6,
)

ax.set_ylabel("Score")
ax.set_ylim(0, 1.12)
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_title("Qwen table detection", pad=36)
ax.legend(
    frameon=False,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.01),
    ncol=2,
    borderaxespad=1.2,
)
ax.bar_label(bars_full, fmt="%.4f", padding=3, fontsize=8)
ax.bar_label(bars_best, fmt="%.4f", padding=3, fontsize=8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()
fig.subplots_adjust(top=0.74)
pdf_path = "fig_detection_qwen_mmcg.pdf"
png_path = "fig_detection_qwen_mmcg.png"
fig.savefig(pdf_path, bbox_inches="tight")
fig.savefig(png_path, dpi=200, bbox_inches="tight")
plt.show()

try:
    from google.colab import files
    files.download(pdf_path)
    files.download(png_path)
except ImportError:
    print(Path(pdf_path).resolve())
