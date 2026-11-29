# Cross-Provider Transfer Analysis: Why OpenAI AM Underperforms Gemini AM — and Why That Does Not Indict the Architecture

**Slice:** 199 TableSense-aligned workbooks (same files for both runs)  
**Systems:** Gemini AM (`AM_RUNS/`, `gemini-3.1-flash-lite`) vs OpenAI AM (`OPENAI_RUNS/`, `openai_am_AM_*`, model from `OPENAI_MODEL`)  
**Wiring:** identical AM ablation — no XY-cut, no vision, LLM detection + LLM codegen  
**Primary metrics:** detection F1 with Error-of-Boundary (EoB) ≤ 2; row-level content micro F1  
**Aggregation date aligned with:** `METRIC_REPORT.md` (2026-11-25)

This note is manuscript-oriented: it states what fails, why it fails, and how to frame the result so it supports — rather than undermines — the claim of a **generalized agentic extraction architecture**.

---

## 1. Executive claim (paste-ready)

> Under a fixed AM agent graph (overview → on-demand peek → `submit_tables` → repair → codegen → validate), swapping the backbone LLM from Gemini Flash-Lite to an OpenAI chat model preserves the control flow and I/O contract but not the accuracy. OpenAI AM loses primarily on **table-boundary localization** (especially truncated `data_end_row` and inclusion of title/banner rows), which the EoB≤2 matcher treats as hard misses, and secondarily on **content fidelity** even when a box roughly matches. Token use rises ~3.5× while quality falls. This pattern is **model-capacity / instruction-following variance inside a provider-agnostic pipeline**, not evidence that the architecture is Gemini-specific. Schema generality (arbitrary Excel layouts) is orthogonal to backbone invariance (equal scores on every vendor model).

---

## 2. Experimental controls (same design, different backbone)

| Factor | Gemini AM | OpenAI AM | Matched? |
|--------|-----------|-----------|----------|
| Agent graph | detect → codegen → execute → validate | same | ✓ |
| XY-cut | off | off | ✓ |
| Vision / sheet maps / peek PNGs | off | off | ✓ |
| Codegen | on | on | ✓ |
| Output contract | title → list of row dicts; A1 regions from detection | same | ✓ |
| Evaluation harness | latest JSON per file; EoB≤2; row match | same | ✓ |
| File set | 199 workbooks | same 199 | ✓ |
| Backbone LLM | `gemini-3.1-flash-lite` | `OPENAI_MODEL` (run tags `openai_am_AM_*`; comments default `gpt-4o-mini`) | ✗ (intentional) |

Only the chat-model provider changes. Tools (`peek_region`, `submit_tables`), prompts’ structural rules, and the JSON/A1 evaluation path are shared. Therefore score gaps attribute to **how well each model executes the same procedure**, not to a different system design.

---

## 3. Quantitative gap

### 3.1 Headline metrics (`METRIC_REPORT.md`)

| Metric | Gemini AM | OpenAI AM | Δ |
|--------|----------:|----------:|--:|
| Detection F1 | **0.839** | **0.683** | −0.156 |
| Detection precision / recall | 0.822 / 0.856 | 0.683 / 0.683 | — |
| TP (EoB≤2) / GT tables | **177 / 243** | **129 / 243** | −48 TP |
| Sheet accuracy | 0.728 | 0.531 | −0.197 |
| Content micro F1 | **0.870** | **0.696** | −0.174 |
| Content match rate | 0.940 | 0.749 | −0.191 |
| Cell mismatches | 6,885 | 11,499 | +4,614 |
| Avg tokens / file | **9,109** | **32,158** | ×3.5 |
| Avg input / output per file | 8,145 / 964 | 28,507 / 3,651 | ×3.5 / ×3.8 |

OpenAI is both **weaker** and **more expensive** on this slice. That combination is characteristic of a less reliable tool-using / codegen model under a long agent loop, not of a missing architectural module that only Gemini can run.

### 3.2 Pairwise file-level picture

On the 199 shared files:

- Detection F1: OpenAI **worse on 40**, better on 7, tied on 152.
- Files where Gemini gets ≥1 EoB-correct table and OpenAI gets **zero**: **44**.
- Files with Sheet Accuracy = 0: Gemini **44**, OpenAI **79**.
- Empty prediction sets: **0** for both — OpenAI almost always emits *some* region; it often emits the **wrong extent**.

So the failure mode is not “OpenAI cannot call tools / cannot produce regions.” It is “OpenAI’s proposed bounds and extracted grids match GT less often.”

---

## 4. Where OpenAI fails (failure taxonomy)

We inspect the **44 files** where Gemini obtains at least one correct table (EoB≤2) and OpenAI obtains none, and also measure end-row error over all 243 GT tables.

### 4.1 Truncated bottom edge (`data_end_row` too small) — dominant structural miss

**Definition.** Predicted box shares start row/cols with GT (within ~2) but ends **more than 2 rows early**.

**Frequency.** On **38 / 243** GT tables, OpenAI’s best-matching prediction ends >2 rows short of GT (mean shortfall ≈ **49** rows, median **27**, max **218**).

**Why the metric zeros out.** Matching requires EoB ≤ 2 on all four edges. Ending at row 51 when GT ends at 100 yields EoB ≥ 49 → **TP = 0**, even if headers and many rows are correct.

**Concrete examples**

| Workbook | GT region | OpenAI prediction | Failure |
|----------|-----------|-------------------|---------|
| `…_1023_1_cas group name` | `A1:G100` | `A1:G51` | Ends at ~overview window |
| `…_123_10_Active_Inactive Booklist_1024` | `A4:H91` | `A4:H51` | Same |
| `…_1295_1_AEC Volumes` | `A3:B181` | `A3:B58` | Severe early stop |
| `…_120_10_dec 21 unofficialized` | `A1:F349` | `A1:F131` | Long sheet truncated |
| `…_370_1_SoCalRetroBill` | `A1:C101` | `A1:C62` | Early stop near peek scale |
| `…_1040_1_SpendingSpree` | `A4:C242` | `A4:C233` | Near-miss still >2 rows |

Several truncations land near **row 50–60**, i.e. the **compact overview / peek window** (`OVERVIEW_MAX_ROWS = 50`, `PEEK_MAX_ROWS = 60`). The overview already states the full span `rows=<r0>-<r1>` and instructs the model not to peek the entire tail. Gemini more often trusts that span and sets `data_end_row` to the region end. OpenAI more often **anchors the end to the visible prefix**.

This is an **LLM planning / instruction-following** failure on a known hard step (extent estimation under partial observation), not a missing stage in the graph.

### 4.2 Inclusive top edge (title / banner absorbed into the table)

**Definition.** Prediction starts **above** the GT leaf/header band (often at `A1`) while the bottom is roughly correct.

**Frequency.** **24** GT tables where OpenAI’s best box starts >2 rows above GT.

**Examples**

| Workbook | GT | OpenAI | Issue |
|----------|----|--------|-------|
| `…_1211_1_Price_quotes` | `A4:C41` | `A1:C41` | Title rows included |
| `…_195_10_05_09_01ON` | `A4:F21` | `A1:F21` | Same |
| `…_233_1_11_7__01 prices` | `A5:D11` | `A1:D11` | Same |

The detection prompt already separates **banner → `table_title`** from **header band → `header_rows`**. Gemini follows that split more reliably. OpenAI more often merges decorative rows into the A1 region. Again: same rule, weaker compliance.

### 4.3 Over-segmentation (one table → several predicted boxes)

**Examples:** `…_237_10_PGEsample071101` (`A4:L80` → `A4:L16` + `A43:L56`); `…_1013_1_NETCO Test Issues_0118` (extra fragment); `…_479_1_EnPower Roles` (main block + leftover stub).

Section labels or sparse mid-sheet rows are mistaken for new tables. That hurts precision and can destroy EoB matches to the single GT box.

### 4.4 Near-miss boundaries (EoB just over threshold)

Many remaining misses are small shifts (start one–two rows early, end one row short). Individually they look minor; under **EoB ≤ 2** they still count as incorrect identifications for sheet-level “correct table” counts. Manuscript text should note that **strict localization metrics amplify small extent errors**, especially for long tables.

### 4.5 Content extraction failures (even when detection roughly works)

Condition on files where **both** systems get ≥1 TP (n = **111**):

| | Gemini AM | OpenAI AM |
|--|----------:|----------:|
| Mean overall row-match % | **78.6** | **54.1** |
| Files where OpenAI row-match < Gemini | **44 / 111** | |
| Files where OpenAI > Gemini | 4 / 111 | |
| “No overlapping columns” table-level errors | 11 | **23** |

So detection is not the whole story. After a usable box, OpenAI’s **codegen / header assembly** still yields more column-key divergence and fewer matching rows. Typical symptoms consistent with the logs:

- Wrong or incomplete header joins (`Group > Leaf` contract).
- Placeholders / renamed keys that fail the overlap check against GT.
- Extracting only the prefix of a long region when `data_end_row` was already short (detection error cascading into content).

Content micro F1 in the main table (0.870 → 0.696) therefore reflects **both** fewer matched tables and **weaker extraction on matched tables**.

### 4.6 Cost–quality inversion

OpenAI uses ~**3.5×** input and ~**3.8×** output tokens. Higher spend does not buy better bounds; it correlates with longer tool transcripts and more verbose codegen while accuracy falls. For the manuscript: the architecture does not “require” Gemini’s token profile; the OpenAI backbone simply exercises the same loop less efficiently.

---

## 5. Why it fails (causal account)

Order the causes from mechanism → metric → model:

1. **Partial observation is intentional (token efficiency).**  
   The overview shows a prefix of each region and the full numeric span. Peeks are capped. This is a design choice for cost. It **requires** the LLM to set `data_end_row` from span metadata + structure, not from dumping every cell. Gemini does this more often; OpenAI under-commits to the stated span.

2. **Extent estimation is the hardest detection subtask.**  
   Headers are local; the last data row is global within the region. Models that latch onto the last *seen* nonempty preview row systematically under-extend. That is a known agent failure mode under summarization, not a spreadsheet-schema bug.

3. **EoB ≤ 2 is a harsh lens for under-extension.**  
   A 20-row truncation on a 100-row table is a complete detection miss. Papers should state that localization F1 here penalizes incomplete tails severely — which is appropriate for TableSense-style region scoring, but it means **provider gaps look larger on detection F1 than a softer IoU might**.

4. **Codegen amplifies backbone differences.**  
   AM deliberately uses LLM-written `extract_all`. A weaker codegen model produces wrong keys and partial grids. That is the price of the AM ablation (vs MM’s deterministic extractor). It is expected that AM is **more backbone-sensitive** than a pure deterministic-extract variant.

5. **No evidence of API lock-in.**  
   OpenAI completes the graph: regions are predicted, tokens are logged, JSON is scored. Failures are **wrong parameters inside the same schema** (`data_end_row`, `header_rows`, generated code), not refusal to use tools or inability to emit the contract.

---

## 6. Why this is not a problem of the design choice

### 6.1 Separate two notions of “general”

| Claim | Meaning | Supported by this study? |
|-------|---------|---------------------------|
| **Schema / file generality** | One agent handles arbitrary messy Excel layouts without per-template parsers | **Yes** — same graph on 199 diverse VEnron2/TableSense sheets |
| **Backbone / provider invariance** | Every LLM yields equal F1 under that graph | **No** — and this should not be the claim |

The architecture paper’s contribution is the **procedure and interfaces** (region hypotheses, tool-mediated inspection, structured submit, optional codegen, validation). Cross-provider runs test **transfer**, not the definition of generality.

### 6.2 What would count as a bad design (and what we do *not* see)

A design problem would look like:

- Tools or prompts that only one vendor’s API can express.
- Control flow that diverges by provider (different graphs for Gemini vs OpenAI).
- Output contracts that only one model family can satisfy.
- Systematic empty outputs / crashes on OpenAI while Gemini runs.

Observed instead:

- Identical AM wiring and evaluation.
- Non-empty region predictions on OpenAI.
- Failures concentrated in **numeric bounds and codegen quality**.
- Gemini superior on the same tasks the prompts already specify.

That is **component quality variance**, analogous to swapping a smaller code model into the same agent framework.

### 6.3 Architecture vs trainable / swappable module

In agent terms:

- **Architecture (ours):** state, tools, stop conditions, repair hooks, schemas.  
- **Module (vendor LLM):** proposes detections and code.

Criticizing the architecture because one module scores lower is a category error unless the architecture *prevents* stronger modules or *prevents* deterministic hardening. Neither is true: any OpenAI/Gemini/Anthropic chat model that supports tool calling can sit in `init_chat_model`; repair can still clamp `data_end_row` from the sheet.

### 6.4 Positive reading for the manuscript

The OpenAI run **strengthens** the paper if framed as:

1. **Sensitivity analysis.** Accuracy tracks backbone skill on detection extent and codegen.  
2. **Failure-mode analysis.** Errors are interpretable (truncated tails, banners-in-box, column-key drift) — useful for ablations.  
3. **Motivation for hybrid design.** Deterministic extent completion (last nonempty cell in region) and/or MM-style deterministic extract reduce backbone dependence — future work / ablation, not a rewrite of the claim.  
4. **Honest baseline.** Avoid implying “agent = provider-agnostic accuracy.” State “agent = provider-agnostic *method*.”

### 6.5 Recommended manuscript wording

**Do say:**

- “We evaluate cross-provider transfer of the AM agent by replacing the Gemini backbone with an OpenAI chat model under identical tools and decoding temperature.”
- “Transfer is imperfect: OpenAI AM drops detection F1 from 0.839 to 0.683 and content micro F1 from 0.870 to 0.696, while using ~3.5× tokens.”
- “Manual and automatic audit shows the dominant detection error is under-estimated `data_end_row` (and occasional inclusion of title rows), which EoB≤2 counts as mismatches; content errors persist even on matched boxes via weaker codegen.”
- “These results indicate backbone-dependent execution quality inside a fixed agent architecture, not schema-specific engineering or vendor lock-in of the pipeline.”

**Do not say:**

- “The architecture only works with Gemini.”
- “OpenAI proves the method is not general.”
- “Provider independence of accuracy is a design goal we achieved.”

---

## 7. Implications for revisions and ablations (optional, for Discussion)

If reviewers press on provider robustness, the productive responses are empirical, not rhetorical:

1. **Deterministic end-row repair** after `submit_tables`: set `data_end_row` to the last nonempty cell in the submitted column span (within the XY/sheet region). This directly targets the dominant OpenAI failure without changing the agent interface.  
2. **Report AM vs MM under OpenAI** if budget allows: MM (deterministic extract) should be less codegen-sensitive; residual gap would isolate detection.  
3. **Softer localization metrics** (e.g., IoU or EoB histograms) in the appendix so readers see near-misses vs catastrophic truncations.  
4. **Name the OpenAI model explicitly** in the camera-ready (`OPENAI_MODEL` value used for `OPENAI_RUNS`) so the comparison is reproducible.

None of these change the core claim that the **agent graph is a general method for arbitrary Excel schemas**.

---

## 8. One-paragraph Discussion insert (paste-ready)

> **Cross-provider transfer.** Replacing the Gemini backbone with an OpenAI model under the same AM agent (no XY-cut, no vision, tool-based detection, LLM codegen) yields a clear accuracy and cost regression: detection F1 0.839→0.683, content micro F1 0.870→0.696, and ~3.5× tokens per workbook. An audit of pairwise misses shows that OpenAI usually still emits table regions, but frequently truncates `data_end_row` (38/243 GT boxes end more than two rows early; median shortfall 27 rows) or absorbs title rows into the predicted A1 range—errors that the EoB≤2 criterion counts as complete localization failures. Even among files where both systems obtain a true-positive box, OpenAI’s mean row-match remains lower (≈54% vs ≈79%), consistent with weaker codegen and header naming. We interpret this as backbone-dependent execution of a provider-agnostic architecture rather than evidence that the method is Gemini-specific: the control flow, tools, and output contract are unchanged, and failures concentrate on extent estimation and code synthesis—the LLM-operated steps—while schema-level generality (one pipeline over diverse spreadsheets) is preserved. Stronger backbones or deterministic extent/extract repairs are expected to narrow the gap without altering the agent’s interfaces.

---

## 9. Appendix: quick evidence checklist for authors

- [x] Same 199 files, same AM flags, same harness.  
- [x] OpenAI does not fail to predict regions (0 empty-pred files).  
- [x] 44 files: Gemini TP > 0, OpenAI TP = 0.  
- [x] Truncation and banner-inclusion documented with A1 examples.  
- [x] Content gap remains after conditioning on mutual TP.  
- [x] Token inflation without accuracy gain.  
- [x] Framing: method general; scores backbone-sensitive.  

**File locations:** `AM_RUNS/`, `OPENAI_RUNS/`, summary tables in `METRIC_REPORT.md`.
