"""Eight correlation heatmaps: ablation components vs extraction metrics.

Self-contained for Google Colab.
- Micro: all backbones (n=24) for main Results; Gemini / OpenAI / Qwen (n=8) for Appendix
- Macro: same four panels

Each backbone-config run is a separate point. Scores are the 200-file
content-extraction results.
"""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd

# backbone, config, micro P/R/F1, macro P/R/F1
ROWS = [
    ("Gemini", "DET", 0.8567, 0.8823, 0.8693, 0.8127, 0.8069, 0.8054),
    ("Gemini", "AM", 0.8475, 0.8871, 0.8668, 0.8150, 0.8171, 0.8091),
    ("Gemini", "MM", 0.8564, 0.8875, 0.8717, 0.8226, 0.8181, 0.8142),
    ("Gemini", "MMCG", 0.8416, 0.8406, 0.8411, 0.8112, 0.8044, 0.8023),
    ("Gemini", "XY_DET", 0.9004, 0.8545, 0.8768, 0.8355, 0.7953, 0.8054),
    ("Gemini", "XY_AM", 0.8901, 0.8528, 0.8711, 0.8300, 0.7939, 0.8027),
    ("Gemini", "XY_MM", 0.8986, 0.8487, 0.8729, 0.8315, 0.7918, 0.8008),
    ("Gemini", "XY_MMCG", 0.8933, 0.8229, 0.8567, 0.8222, 0.7798, 0.7879),
    ("OpenAI", "DET", 0.8195, 0.7123, 0.7622, 0.8024, 0.7570, 0.7675),
    ("OpenAI", "AM", 0.7465, 0.6442, 0.6916, 0.6792, 0.6544, 0.6539),
    ("OpenAI", "MM", 0.8042, 0.5626, 0.6621, 0.7983, 0.7335, 0.7458),
    ("OpenAI", "MMCG", 0.7538, 0.5429, 0.6312, 0.7227, 0.6734, 0.6822),
    ("OpenAI", "XY_DET", 0.8158, 0.6483, 0.7225, 0.7810, 0.7203, 0.7379),
    ("OpenAI", "XY_AM", 0.6524, 0.5089, 0.5718, 0.6570, 0.6143, 0.6233),
    ("OpenAI", "XY_MM", 0.8580, 0.5417, 0.6641, 0.8148, 0.7174, 0.7429),
    ("OpenAI", "XY_MMCG", 0.7582, 0.4654, 0.5768, 0.8075, 0.7183, 0.7390),
    ("Qwen", "DET", 0.8078, 0.8498, 0.8282, 0.8168, 0.8241, 0.8151),
    ("Qwen", "AM", 0.7724, 0.8352, 0.8025, 0.7772, 0.8029, 0.7837),
    ("Qwen", "MM", 0.8216, 0.8302, 0.8259, 0.8075, 0.8061, 0.8017),
    ("Qwen", "MMCG", 0.8312, 0.8710, 0.8506, 0.8090, 0.8219, 0.8118),
    ("Qwen", "XY_DET", 0.8593, 0.8447, 0.8519, 0.8269, 0.8090, 0.8114),
    ("Qwen", "XY_AM", 0.8106, 0.8245, 0.8175, 0.7855, 0.7844, 0.7812),
    ("Qwen", "XY_MM", 0.8675, 0.8651, 0.8663, 0.8325, 0.8166, 0.8179),
    ("Qwen", "XY_MMCG", 0.8253, 0.8479, 0.8365, 0.8036, 0.7957, 0.7911),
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
    for backbone, config, micro_p, micro_r, micro_f1, macro_p, macro_r, macro_f1 in ROWS:
        xy_cut, vision, codegen = ablation_flags(config)
        records.append(
            {
                "backbone": backbone,
                "config": config,
                "xy_cut": xy_cut,
                "vision": vision,
                "codegen": codegen,
                "micro_precision": micro_p,
                "micro_recall": micro_r,
                "micro_f1": micro_f1,
                "macro_precision": macro_p,
                "macro_recall": macro_r,
                "macro_f1": macro_f1,
            }
        )
    return pd.DataFrame(records)


def metric_frame(df, prefix):
    out = df[["backbone", "xy_cut", "vision", "codegen"]].copy()
    out["precision"] = df[f"{prefix}_precision"]
    out["recall"] = df[f"{prefix}_recall"]
    out["f1"] = df[f"{prefix}_f1"]
    return out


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

for prefix, metric_name in (("micro", "micro"), ("macro", "macro")):
    frame = metric_frame(df, prefix)
    panels = [
        (frame, f"Ablation components vs {metric_name} extraction\n(all backbones, n=24)",
         f"fig_extraction_{metric_name}_ablation_corr"),
        (frame[frame["backbone"] == "Gemini"],
         f"Ablation components vs {metric_name} extraction\n(Gemini, n=8)",
         f"fig_extraction_{metric_name}_ablation_corr_gemini"),
        (frame[frame["backbone"] == "OpenAI"],
         f"Ablation components vs {metric_name} extraction\n(OpenAI, n=8)",
         f"fig_extraction_{metric_name}_ablation_corr_openai"),
        (frame[frame["backbone"] == "Qwen"],
         f"Ablation components vs {metric_name} extraction\n(Qwen, n=8)",
         f"fig_extraction_{metric_name}_ablation_corr_qwen"),
    ]
    for group, title, stem in panels:
        corr = group[COLS].corr()
        print(f"\n{title}")
        print(corr.round(3).to_string())
        outputs.extend(save_heatmap(corr, title, stem))

plt.show()

zip_path = "fig_extraction_ablation_corr.zip"
with ZipFile(zip_path, "w") as archive:
    for path in outputs:
        archive.write(path)

try:
    from google.colab import files
    files.download(zip_path)
except ImportError:
    for path in outputs + [zip_path]:
        print(Path(path).resolve())
