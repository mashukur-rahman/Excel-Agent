"""Two extraction charts: Gemini micro and Qwen macro. Colab downloads a zip."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np

metrics = ["Precision", "Recall", "F1"]


def grouped_chart(title, ylabel, full_scores, best_scores, best_label, stem):
    x = np.arange(len(metrics))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    bars_full = ax.bar(
        x - width / 2, full_scores, width, label="XY_MMCG",
        color="#B7D7E8", edgecolor="#7AA8C2", linewidth=0.6,
    )
    bars_best = ax.bar(
        x + width / 2, best_scores, width, label=best_label,
        color="#F6CDB8", edgecolor="#D7A48C", linewidth=0.6,
    )

    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_title(title, pad=36)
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
    pdf_path = f"{stem}.pdf"
    png_path = f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    return [pdf_path, png_path]


outputs = []
# Best micro backbone: Gemini XY_MMCG vs Gemini XY_DET
outputs.extend(grouped_chart(
    "Gemini micro content extraction",
    "Micro score",
    [0.8933, 0.8229, 0.8567],
    [0.9004, 0.8545, 0.8768],
    "XY_DET",
    "fig_extraction_gemini_micro",
))
# Best macro backbone: Qwen XY_MMCG vs Qwen XY_MM
outputs.extend(grouped_chart(
    "Qwen macro content extraction",
    "Macro score",
    [0.8036, 0.7957, 0.7911],
    [0.8325, 0.8166, 0.8179],
    "XY_MM",
    "fig_extraction_qwen_macro",
))

plt.show()

zip_path = "extraction_charts.zip"
with ZipFile(zip_path, "w") as archive:
    for path in outputs:
        archive.write(path)

try:
    from google.colab import files
    files.download(zip_path)
except ImportError:
    for path in outputs + [zip_path]:
        print(Path(path).resolve())
