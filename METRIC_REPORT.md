# Excel Extraction Agent — Benchmark Progress Report

**Dataset:** 199 workbooks (VEnron2 / TableSense-aligned)  
**Ground truth:** TableSense A1 regions + per-file JSON table contents (`ground_truth/`)  
**Aggregation:** latest response JSON per file under each `*_RUNS/` folder  
**Scripts:** `evaluation.py` (detection), `json_evaluation.py` (content); tokens from `Used Token`  
**Date of aggregation:** 2026-11-25 (re-run after GitHub pull; includes updated `MD_RUNS` + new `OPENAI_RUNS`)

---

## 1. Systems compared

| ID | Folder | XY-cut | Vision | Codegen | Role |
|----|--------|--------|--------|---------|------|
| **AM** | `AM_RUNS/` | ✗ | ✗ | ✓ | Gemini text-only agent + LLM codegen |
| **MM** | `MM_RUNS/` | ✗* | ✓ | ✗ | Gemini multimodal detection + deterministic extract |
| **XY_AM** | `XY_AM_RUNS/` | ✓ | ✗ | ✓ | XY-cut + AM |
| **XY_MM** | `XY_MM_RUNS/` | ✓ | ✓ | ✗ | XY-cut + MM |
| **MD** | `MD_RUNS/` | — | — | — | Baseline: full-sheet markdown → one LLM call |
| **OPENAI** | `OPENAI_RUNS/` | —† | —† | ✓† | Same agent family on OpenAI (`openai_am_AM_*` tags) |

\*Filenames under `MM_RUNS/` are tagged `xy_MM`; treat MM as the multimodal agent family stored in that folder. Ablation flags follow `test.py` method wiring.  
†OPENAI run tags indicate an AM-style OpenAI backend; report as cross-provider agent baseline, not a separate architecture.

---

## 2. Metrics (definitions)

### 2.1 Table detection
Predicted A1 regions vs TableSense GT. A prediction matches a GT box if **Error-of-Boundary (EoB) ≤ 2** (max absolute error over the four box edges). We report precision, recall, and F1 over all GT/pred tables (243 GT tables in this slice).

### 2.2 Content extraction (row-level)
After matching predicted tables to GT tables by column/content similarity:

- **Precision** = matching rows / predicted rows  
- **Recall** = matching rows / GT rows  
- **F1** = harmonic mean  

**Micro:** pool all rows across tables, then score (large tables dominate).  
**Macro (per table):** score each table, then average (each table equal weight).  
**End-to-end macro (per file):** failed / unmatched files count as zero.

Headline content number in tables below: **micro F1 on successfully matched tables**.

### 2.3 Token cost
From each response’s `Used Token` block (`Input Token`, `Output Token`, `Total`). We sum over the same latest-per-file set (199 files) and also report **mean tokens per workbook**. Costs are API token counts only (not USD); text vs multimodal / OpenAI pricing may differ.

---

## 3. Main results

### 3.1 Detection (region localization)

| Method | Precision | Recall | **F1** | Sheet Acc. | TP (EoB≤2) / GT |
|--------|----------:|-------:|-------:|-----------:|----------------:|
| **AM** | 0.822 | 0.856 | **0.839** | 0.728 | 177 / 243 |
| **MM** | 0.814 | 0.844 | **0.828** | 0.712 | 173 / 243 |
| **MD** (baseline) | 0.764 | 0.864 | **0.811** | 0.716 | 174 / 243 |
| XY_AM | 0.577 | 0.864 | 0.692 | 0.654 | 159 / 243 |
| **OPENAI** | 0.683 | 0.683 | **0.683** | 0.531 | 129 / 243 |
| XY_MM | 0.569 | 0.819 | 0.671 | 0.642 | 156 / 243 |

### 3.2 Content extraction (row-level)

| Method | Micro P | Micro R | **Micro F1** | Macro F1 (table) | Macro F1 (e2e file) | Match rate | Cell mismatches |
|--------|--------:|--------:|-------------:|-----------------:|--------------------:|-----------:|----------------:|
| **MM** | 0.863 | 0.891 | **0.877** | 0.818 | 0.751 | 0.935 | 6,212 |
| **XY_AM** | 0.897 | 0.857 | **0.876** | 0.806 | 0.715 | 0.900 | 6,449 |
| **XY_MM** | 0.904 | 0.851 | **0.876** | 0.803 | 0.731 | 0.920 | 6,452 |
| **AM** | 0.852 | 0.889 | **0.870** | 0.811 | 0.750 | 0.940 | 6,885 |
| **OPENAI** | 0.753 | 0.647 | **0.696** | 0.657 | 0.488 | 0.749 | 11,499 |
| **MD** (baseline) | 0.410 | 0.391 | **0.400** | 0.415 | 0.355 | 0.910 | 16,345 |

### 3.3 Token cost (199 files each)

| Method | Total in | Total out | **Total** | Avg tot / file | Avg in / file | Avg out / file |
|--------|---------:|----------:|----------:|---------------:|--------------:|---------------:|
| **AM** | 1,620,807 | 191,919 | **1,812,726** | **9,109** | 8,145 | 964 |
| **MM** | 1,931,421 | 38,887 | **1,970,308** | **9,901** | 9,706 | 195 |
| XY_AM | 1,959,635 | 219,007 | **2,178,642** | **10,948** | 9,847 | 1,101 |
| XY_MM | 2,438,740 | 114,721 | **2,553,461** | **12,832** | 12,255 | 577 |
| **MD** (baseline) | 1,347,030 | 1,819,174 | **3,166,204** | **15,911** | 6,769 | 9,142 |
| **OPENAI** | 5,672,863 | 726,595 | **6,399,458** | **32,158** | 28,507 | 3,651 |

**Efficiency snapshot (content micro F1 per 1k avg tokens / file):**  
AM 0.095 · MM 0.089 · XY_AM 0.080 · XY_MM 0.068 · MD 0.025 · OPENAI 0.022.

---

## 4. Takeaways for the manuscript

1. **Agent family still dominates the markdown baseline on content.**  
   Gemini agents sit at micro F1 ≈ **0.87–0.88** vs MD **0.40** (updated MD runs). Detection remains close (AM/MM ~0.83–0.84 vs MD 0.81), so the gap is extraction fidelity, not box finding alone.

2. **Updated MD is stronger than the previous MD snapshot, but still far behind on content.**  
   Content micro F1 rose ~0.35 → **0.40**, match rate improved, yet cell mismatches remain highest (16.3k). Token cost also rose sharply (~10.7k → **~15.9k** avg/file), driven by long outputs.

3. **OPENAI agent run underperforms Gemini AM/MM on this slice.**  
   Detection F1 **0.683**, content micro F1 **0.696**, match rate 0.75 — and it is by far the most expensive (**~32k** tok/file). Useful as a cross-provider reference, not as the best system.

4. **Detection is strongest without the current XY-cut setting.**  
   AM (0.839) and MM (0.828) beat XY_AM (0.692) and XY_MM (0.671). XY keeps high recall but loses precision.

5. **Vision (MM) vs text+codegen (AM) remains close; token profiles differ.**  
   Content: MM 0.877 vs AM 0.870. Cost: AM cheapest (~9.1k); MM ~9.9k with much lower output tokens.

6. **XY-cut raises cost; content micro F1 stays flat.**  
   XY_AM / XY_MM ≈11.0k / 12.8k tok/file with ~0.876 content F1 — a localization–cost trade-off, not a free accuracy win.

7. **Progress so far:**  
   Best quality/cost region is still **Gemini AM/MM**. MD and OPENAI widen the baseline set: MD shows one-shot linearization is insufficient for content; OPENAI shows provider choice matters under the same agent-style tagging.

---

## 5. Caveats (keep in paper / appendix)

- Same 199-file slice for all methods; scores use the **latest** JSON per file folder.  
- Content metrics require a successful GT↔pred table match; unmatched tables show up in match rate / e2e macro more than in micro-success F1.  
- Token totals are raw API counts (no USD); multimodal and OpenAI billing units are not normalized.  
- OPENAI folder tags are `openai_am_AM_*` (AM-style); do not interpret as a full XY/MM matrix on OpenAI.  
- Raw openpyxl baseline (`rawextract_benchmark.py`) is implemented but not in this aggregation (no `PYXL_RUNS` yet).

---

## 6. One-paragraph summary (paste-ready)

> On 199 TableSense-aligned workbooks, Gemini agent variants achieve table-detection F1 of 0.67–0.84 (best: AM 0.839; MM 0.828), ahead of an updated full-sheet markdown baseline (0.811) and an OpenAI AM-tagged agent run (0.683). On row-level content extraction, Gemini agents reach micro F1 ≈ 0.87–0.88 versus 0.40 for markdown and 0.70 for the OpenAI run. Token cost favors the Gemini agents as well: AM ≈ 9.1k and MM ≈ 9.9k tokens/file on average, versus ≈ 15.9k for markdown (output-heavy) and ≈ 32.2k for OpenAI. XY-cut variants remain more expensive and weaker on detection F1 while leaving content micro F1 essentially unchanged, reinforcing a localization–cost–extraction trade-off rather than a uniform gain.
