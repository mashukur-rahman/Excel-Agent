# AAISES

AAISES extracts tables from Excel workbooks and scores the saved runs. One agent file covers the three backbones and the eight ablation settings. Two baseline scripts run the single-pass MD and PYXL extractors. Two evaluator scripts recompute detection and extraction scores from the saved results.

## Folder structure

```text
.
├── model.py                 Agent and benchmark runner
├── baseline_md.py           Markdown single-pass baseline
├── baseline_pyxl.py         Raw openpyxl single-pass baseline
├── evaluation.py            Table-detection scores
├── json_evaluation.py       Content-extraction scores
├── harness/                 Scoring, ground-truth loading, and result paths
├── dataset/
│   ├── Excel/               200 benchmark workbooks
│   └── JSON/                200 matching ground-truth files
├── results/
│   ├── gemini/              Eight Gemini agent configurations
│   ├── qwen/                Eight Qwen agent configurations
│   ├── openai/              Eight OpenAI agent configurations
│   ├── baselines/           MD and PYXL runs for each backbone
│   ├── extra/openai6_AM/    Extra OpenAI AM run with gpt-6-luna
│   └── failures/            Failure logs from incomplete baseline runs
├── others/                  Manuscript sources, plots, earlier runners, and the working data copy
├── .env                     Local API keys
└── README.md
```

`dataset/Excel` and `dataset/JSON` are the 200-file benchmark set. Each workbook stem matches one JSON stem.

The current runners and evaluators read the same 200 files through `harness/utils/config.py`:

- workbooks: `others/data`
- ground truth: `others/ground_truth`

`others/data` also contains the larger source collection. The runner keeps only workbooks whose stem has a ground-truth JSON.

Each saved run writes one folder per workbook. The newest JSON in that folder is the file the evaluators read. A result JSON contains `Detection Performance`, `Used Token`, and `Data Integrity`.

## Setup

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
```

Windows:

```bash
.venv/Scripts/activate
pip install -r others/requirements.txt
```

macOS or Linux:

```bash
source .venv/bin/activate
pip install -r others/requirements.txt
```

Put the keys in `.env` at the repository root:

```bash
GOOGLE_API_KEY=your-google-key
QWEN_API_KEY=your-openrouter-key
```

`QWEN_API_KEY` is the OpenRouter key. It is used for Qwen, for the OpenAI agent and baselines, and for the Gemini configurations that were saved through OpenRouter. `OPENROUTER_API_KEY` is accepted as the same OpenRouter key.

`.env` is gitignored.

## Models

| Backbone | Model | Access |
| --- | --- | --- |
| Gemini | `gemini-3.1-flash-lite` | Google GenAI for `AM`, `MM`, `XY_AM`, and `XY_MM`. OpenRouter for `DET`, `MMCG`, `XY_DET`, and `XY_MMCG`. |
| Qwen | `qwen/qwen3.7-flash` | OpenRouter |
| OpenAI agent | `openai/gpt-4o-mini` | OpenRouter |
| OpenAI MD and PYXL | `openai/gpt-6-luna` | OpenRouter |

All calls use temperature 0.

## Ablation settings

The method name selects the backbone and the three switches.

| Token | XY-cut | Vision | Code generation |
| --- | --- | --- | --- |
| `DET` | off | off | off |
| `AM` | off | off | on |
| `MM` | off | on | off |
| `MMCG` | off | on | on |
| `XY_DET` | on | off | off |
| `XY_AM` | on | off | on |
| `XY_MM` | on | on | off |
| `XY_MMCG` | on | on | on |

Bare names such as `XY_MMCG` run Gemini. Prefix the same token with `QWEN_` or `OPENAI_` for the other backbones. `OPENAI` means OpenAI `AM`.

## Run the agent

Run commands from the repository root.

Score an existing configuration, or extract the full benchmark:

```bash
python model.py --method QWEN_XY_MMCG
python model.py --method XY_MMCG
python model.py --method OPENAI_MM
python model.py --method OPENAI
```

A workbook that already has a saved JSON is skipped. The published folders already contain the 24 agent runs, so these commands finish without new model calls.

Extract again:

```bash
python model.py --method QWEN_XY_MMCG --rerun
```

Run one workbook:

```bash
python model.py --method QWEN_XY_MMCG --file "dataset/Excel/VEnron2_VEnron2_9_1_Book1.xlsx"
```

The runner writes into the matching folder under `results/`, for example `results/qwen/XY_MMCG`. Failed workbooks are appended to `results/failures/<method>_failures.jsonl`. Batches of 4 files pause for 100 seconds. Change that with `--batch-size` and `--pause-seconds`.

## Run the baselines

```bash
python baseline_md.py --provider gemini --resume
python baseline_md.py --provider qwen --resume
python baseline_md.py --provider openai --resume

python baseline_pyxl.py --provider gemini --resume
python baseline_pyxl.py --provider qwen --resume
python baseline_pyxl.py --provider openai --resume
```

`--resume` skips workbooks that already have a result folder. Without `--resume`, the script extracts every benchmark workbook again.

| Provider | MD results | PYXL results |
| --- | --- | --- |
| `gemini` | `results/baselines/gemini/MD` | `results/baselines/gemini/PYXL` |
| `qwen` | `results/baselines/qwen/MD` | `results/baselines/qwen/PYXL` |
| `openai` | `results/baselines/openai/MD` | `results/baselines/openai/PYXL` |

## Check evaluation scores

Detection and extraction are separate commands. Both take the same `--method` name used by the runner.

Detection:

```bash
python evaluation.py --method QWEN_XY_MMCG
python evaluation.py --method XY_MMCG
python evaluation.py --method MD
python evaluation.py --method QWEN_MD
python evaluation.py --method OPENAI_PYXL
```

The printed detection fields are:

- `Precision`, `Recall`, `F1Score`: a predicted region matches a ground-truth region when the error of boundary is at most 2
- `Sheet Accuracy`: share of ground-truth tables whose matched region has error of boundary 0
- `True Tables`: number of ground-truth tables
- `Correctly Identified Table`: number of exact matches

Extraction:

```bash
python json_evaluation.py --method QWEN_XY_MMCG
python json_evaluation.py --method XY_MMCG
python json_evaluation.py --method MD
```

The headline extraction fields are:

- `micro_success_tables`: precision, recall, and F1 pooled over successfully matched tables
- `macro_per_table`: unweighted mean of per-table precision, recall, and F1
- `macro_per_response_end_to_end`: per-workbook F1, with a failed workbook scored as 0
- `match_rate`: share of workbooks with at least one successful table match

The same command also prints the inclusive micro score, the matched-response macro score, and the cell-mismatch count.

Evaluation method names:

| Run | `--method` |
| --- | --- |
| Gemini agent | `DET`, `AM`, `MM`, `MMCG`, `XY_DET`, `XY_AM`, `XY_MM`, `XY_MMCG` |
| Qwen agent | `QWEN_DET`, `QWEN_AM`, `QWEN_MM`, `QWEN_MMCG`, `QWEN_XY_DET`, `QWEN_XY_AM`, `QWEN_XY_MM`, `QWEN_XY_MMCG` |
| OpenAI agent | `OPENAI`, `OPENAI_MM`, `OPENAI_DET`, `OPENAI_MMCG`, `OPENAI_XY_AM`, `OPENAI_XY_MM`, `OPENAI_XY_DET`, `OPENAI_XY_MMCG` |
| Gemini baselines | `MD`, `PYXL` |
| Qwen baselines | `QWEN_MD`, `QWEN_PYXL` |
| OpenAI baselines | `OPENAI_MD`, `OPENAI_PYXL` |

## Harness

`harness/` contains the code that turns a saved response into the scored JSON and that the two evaluators use:

- `harness/metrics/tableEvaluation.py`: boundary matching, content comparison, and result writing
- `harness/utils/config.py`: repository paths and the method-to-folder map
- `harness/utils/benchFiles.py`: the 200-file benchmark list
- `harness/utils/groundTruth.py`: ground-truth loading

## Other files

`others/` keeps the manuscript text, result tables, plotting scripts, prompts, earlier model and runner copies, and the working copies of the data and ground truth. Those files are supporting material for the paper. The commands above are the ones needed to rerun a configuration or to recompute a score.
