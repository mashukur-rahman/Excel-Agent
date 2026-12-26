"""Four correlation heatmaps: ablation components vs table-detection metrics.

Self-contained for Google Colab.
- All backbones (n=24): main Results
- Gemini / OpenAI / Qwen (n=8 each): Appendix

Each backbone-config run is a separate point. Scores are the 200-file
detection results (EoB <= 2).
"""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd

# backbone, config, precision, recall, F1
ROWS = [
    ("Gemini", "DET", 0.8110, 0.8443, 0.8273),
    ("Gemini", "AM", 0.8228, 0.8566, 0.8394),
    ("Gemini", "MM", 0.8103, 0.8402, 0.8249),
    ("Gemini", "MMCG", 0.8084, 0.8648, 0.8356),
    ("Gemini", "XY_DET", 0.6012, 0.8525, 0.7051),
    ("Gemini", "XY_AM", 0.5753, 0.8607, 0.6897),
    ("Gemini", "XY_MM", 0.5698, 0.8197, 0.6723),
    ("Gemini", "XY_MMCG", 0.6101, 0.8402, 0.7069),
    ("OpenAI", "DET", 0.6527, 0.6393, 0.6460),
    ("OpenAI", "AM", 0.6844, 0.6844, 0.6844),
    ("OpenAI", "MM", 0.6151, 0.6025, 0.6087),
    ("OpenAI", "MMCG", 0.6307, 0.6230, 0.6268),
    ("OpenAI", "XY_DET", 0.3470, 0.6926, 0.4624),
    ("OpenAI", "XY_AM", 0.3477, 0.6926, 0.4630),
    ("OpenAI", "XY_MM", 0.3020, 0.6844, 0.4191),
    ("OpenAI", "XY_MMCG", 0.3051, 0.6926, 0.4236),
    ("Qwen", "DET", 0.8367, 0.8402, 0.8384),
    ("Qwen", "AM", 0.8455, 0.8525, 0.8490),
    ("Qwen", "MM", 0.8199, 0.8770, 0.8475),
    ("Qwen", "MMCG", 0.8471, 0.8852, 0.8657),
    ("Qwen", "XY_DET", 0.6879, 0.8402, 0.7565),
    ("Qwen", "XY_AM", 0.7305, 0.8443, 0.7833),
    ("Qwen", "XY_MM", 0.7143, 0.8607, 0.7807),
    ("Qwen", "XY_MMCG", 0.7224, 0.8852, 0.7956),
]

COLS = ["xy_cut", "vision", "codegen", "precision", "recall", "f1"]
LABELS = ["XY-cut", "Vision", "Codegen", "Precision", "Recall", "F1"]


def ablation_flags(config):
    xy_cut = int(config.startswith("XY_"))
    variant = config[3:] if xy_cut else config
    vision = int(variant in ("MM", "MMCG"))
    codegen = int(variant in ("AM", "MMCG"))
    return xy_cut, vision, codegen


def load_table():
    records = []
    for backbone, config, precision, recall, f1 in ROWS:
        xy_cut, vision, codegen = ablation_flags(config)
        records.append(
            {
                "backbone": backbone,
                "config": config,
                "xy_cut": xy_cut,
                "vision": vision,
                "codegen": codegen,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return pd.DataFrame(records)


def save_heatmap(corr, title, stem):
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    values = corr.to_numpy()
    image = ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS, rotation=35, ha="right")
    ax.set_yticklabels(LABELS)
    ax.set_title(title, pad=10)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = 0.0 if abs(values[i, j]) < 0.005 else values[i, j]
            color = "white" if abs(value) >= 0.55 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color, fontsize=8)

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Pearson correlation")
    fig.tight_layout()

    pdf_path = f"{stem}.pdf"
    png_path = f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    return [png_path, pdf_path]


df = load_table()
outputs = []

panels = [
    (df, "Ablation components vs table detection\n(all backbones, n=24)",
     "fig_detection_ablation_corr"),
    (df[df["backbone"] == "Gemini"],
     "Ablation components vs table detection\n(Gemini, n=8)",
     "fig_detection_ablation_corr_gemini"),
    (df[df["backbone"] == "OpenAI"],
     "Ablation components vs table detection\n(OpenAI, n=8)",
     "fig_detection_ablation_corr_openai"),
    (df[df["backbone"] == "Qwen"],
     "Ablation components vs table detection\n(Qwen, n=8)",
     "fig_detection_ablation_corr_qwen"),
]

for group, title, stem in panels:
    corr = group[COLS].corr()
    print(f"\n{title}")
    print(corr.round(3).to_string())
    outputs.extend(save_heatmap(corr, title, stem))

plt.show()

zip_path = "fig_detection_ablation_corr.zip"
with ZipFile(zip_path, "w") as archive:
    for path in outputs:
        archive.write(path)

try:
    from google.colab import files
    files.download(zip_path)
except ImportError:
    for path in outputs + [zip_path]:
        print(Path(path).resolve())
