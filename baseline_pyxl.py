# pip install google-genai pandas pydantic openpyxl langchain-openai
"""Raw openpyxl baseline: dump the whole workbook as text (no markdown table)
and ask the LLM to extract tables in one shot.

Same extraction contract / prompts as markdown_benchmark.py; only the
workbook serialization differs.
"""
import argparse
import os
import time
import logging
from datetime import date, datetime
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from langchain_openai import ChatOpenAI

import sys
_ROOT = Path(__file__).resolve().parent
for _path in (_ROOT, _ROOT / "others"):
    sys.path.insert(0, str(_path))

from config import (
    API_KEY,
    QWEN_API_KEY,
    QWEN_MODEL,
    QWEN_BASE_URL,
    OPENROUTER_OPENAI_BASELINE_MODEL,
)
from harness.utils.config import ROOT_DIR
from harness.utils.benchFiles import ground_truth_benchmark_files, record_failure
from harness.metrics.tableEvaluation import TableResultAdapter

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")

MODEL = "gemini-3.1-flash-lite"
client = None


def gemini_client():
    """Gemini client, keyed from GOOGLE_API_KEY in .env."""
    global client
    if client is None:
        if not API_KEY:
            raise RuntimeError("Set GOOGLE_API_KEY in .env")
        client = genai.Client(api_key=API_KEY)
    return client

# "gemini" (original baseline), "qwen" (Qwen agent model on OpenRouter),
# or "openai" (gpt-6-luna on OpenRouter). Set from --provider in __main__.
PROVIDER = "gemini"

# Closest single-shot match to the multimodal agent's detect + extract + infer
# rules (see Final_multimodal_excel_extraction_agent.ipynb). Pipeline differs
# (raw openpyxl dump, no peek/codegen), but naming, bounds, merges, and values align.
SYSTEM_PROMPT = """
You are an expert at analyzing the structure of raw Excel spreadsheets and
extracting every distinct table into structured JSON.

You are given the FULL workbook as a raw openpyxl cell dump. Each sheet is
wrapped in === SHEET: <name> === ... === END SHEET: <name> ===. Inside a
sheet:
  - MERGED_A1 lists merged ranges as Excel A1 spans (anchor = top-left cell).
  - Each data line is `r<row>: A=<val> | B=<val> | ...` where <row> is the
    real 1-based Excel row and letters are real Excel columns. Empty cells
    appear as a bare letter with no value after `=`.
There are no markdown tables, region proposals, peeks, or images — infer
layout from this raw dump alone. Do NOT forward-fill. Use MERGED_A1 for
merge-anchor rules.

------------------------------------------------------------------------
WHAT COUNTS AS A TABLE
------------------------------------------------------------------------
A "table" is a rectangular block with a HEADER BAND (one or more rows of
column labels stacked vertically) followed by one or more data rows.

THE HEADER BAND (most important rule):
- Contiguous run of rows at the top of the table whose cells are column
  labels, not data. It can be ONE row, TWO+ stacked leaf-label rows, a top
  group-label row over a leaf row, or any combination.
- A group label is the TOP of the header band. It is NOT a separate
  "global" row outside the table.
- A banner/title row is NOT part of the header band. Put it in table_name
  ONLY (same role as the agent's table_title).

OTHER NON-DATA ROWS:
- CAPTION / NOTE (free-text sentence, not column-aligned): IGNORE.
- MID-SHEET RE-HEADER: a new leaf header row that reuses labels from the
  primary leaf and CHANGES at least one description/category. It starts a
  NEW table (its own entry). Do not fold it into the previous table as data.

Rules (all structural; never name-based):
- Be exhaustive — every table on every sheet.
- Two tables in the same row range but different column ranges are SEPARATE
  tables. Never merge them; never let one table's columns cross into another's.
- Include every column that has a real header label OR data inside the table.
  A column of data with a blank header is still a column — include it.
- If a column is empty across the entire header band AND all data rows, drop it.
- data starts on the first data row after the header band.
- data ends on the last row with any non-empty cell inside the table's
  columns. Do not extend past a confirmed EMPTY row or into a mid-sheet
  re-header.

TABLE REGION BOUNDS (start_row, end_row, start_col, end_col):
- Use real Excel coordinates from the dump (1-based rows; letter columns).
- Box = first header-band row through last data row, leftmost through
  rightmost included column (same idea as the agent's A1 table_regions).
- Example: header band starts at row 6, data ends at row 116, cols A..O
  → start_row=6, end_row=116, start_col="A", end_col="O".

------------------------------------------------------------------------
HEADER NAME ASSEMBLY (ground-truth format — follow exactly)
------------------------------------------------------------------------
Output column_name keys look like "Counterparty", "Phy/ > Fin",
"Power West > Wholesale". The separator is the three characters
space, greater-than, space: " > ".

For each included sheet column, left to right:
  parts = []
  For each header-band row top to bottom:
    a) If the cell belongs to a MERGED block (see MERGED_A1), take the
       ANCHOR value (top-left of that merge). That value covers ONLY that
       merged rectangle.
    b) Otherwise take the raw cell value at that row/column.
    c) Strip whitespace. Skip blanks. Do NOT copy a label into a column
       outside its own cell or its merged rectangle. Do NOT forward-fill
       (.ffill) across neighboring columns.
    d) If this part equals the previous part, skip it
       ("Copper > Copper > X" becomes "Copper > X").
  name = " > ".join(parts)

If name is empty, the key is exactly "col_<c>" where <c> is the 0-based
sheet column index (A→col_0, B→col_1, ...). Do not invent a word such as
Date, Category, or Column yet — see MISSING-HEADER INFERENCE below.

After every column has a name, make them unique without reordering:
  Keep the first occurrence. For each later column with the same name,
  set its key to "<name> > col_<c>" using that column's 0-based sheet index.
  Never emit pandas-style suffixes name.1 / name.2, and never emit "name (2)".

Do not drop an included column. Do not reorder keys. Collapse consecutive
duplicate " > " segments only (structural polish, no new words).

------------------------------------------------------------------------
MISSING-HEADER INFERENCE (same role as the agent's infer_headers step)
------------------------------------------------------------------------
For each "col_<n>" placeholder, name it from THAT COLUMN'S OWN VALUES when
the role is clear to a careful reader:
  * dates or timestamps                         -> "Date"
  * a repeated set of row categories
    (Peak / Off-Peak / TOTAL, names of months)  -> "Category"
  * money, with neighboring price/total headers -> "Amount" or "Price"
  * percentages                                 -> "Percentage"
  * emails / URLs                               -> "Email" / "URL"
Use neighboring real headers and the table_name only as context; the
decision must still be supported by the placeholder column's values.
Keep "col_<n>" when values do not support a name (e.g. "x" marks, bare
integers with no role, free text, mixed unexplained tokens). Do not guess.
Do not emit "Column".
NEVER use a string that appears as a value in that column as the header.
NEVER emit a name that duplicates another column's header in the same table.
NEVER emit "NaT", "NaN", "None", "Column", or an empty token.
Same language as the existing headers. 1-4 words, Title Case.

------------------------------------------------------------------------
DATA VALUES
------------------------------------------------------------------------
Emit one object per data row (header-band rows are NOT data).
Drop rows where ALL values are empty.

For each cell in an included column:
  - If the cell lies inside a merged range, use the anchor value at the
    top-left of that merge. That value applies only inside its rectangle.
  - If empty after strip -> null / empty string for the schema field.
  - Else if the stripped string is "true" or "false" -> boolean as text
    "true"/"false" (schema is string-valued cells).
  - Else if the stripped string parses as a number -> keep full-precision
    numeric text (0.474800000000002 stays that number as text).
  - Else -> the stripped string, UNCHANGED.
    "2002-03-01" stays "2002-03-01". "01-NOV-2001" stays "01-NOV-2001".
  Do NOT invent dates via parsing; do not rewrite date formats.

Each data row is a list of {column_name, value} cells covering every
included column in left-to-right order (same keys on every row of a table).

------------------------------------------------------------------------
OUTPUT (structured schema — fill every field)
------------------------------------------------------------------------
Return WorkbookResult:
  sheets[] → sheet_name, tables[]
  each table:
    table_name   — human title (banner/title if present; else a short label)
    start_row, end_row, start_col, end_col — Excel bounds as defined above
    rows[] → cells[] → {column_name, value}

Be exhaustive. No markdown fences. No commentary.
"""


def _cell_to_text(value) -> str:
    """Serialize an openpyxl cell value without inventing fills or date rewrites."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, datetime):
        if value.hour or value.minute or value.second or value.microsecond:
            return value.strftime("%Y-%m-%d %H:%M:%S")
        return value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, float):
        # Full precision; avoid scientific notation surprises for typical sheet nums.
        return format(value, ".15g")
    if isinstance(value, int):
        return str(value)
    return str(value).strip()


def _content_bounds(ws) -> tuple[int, int]:
    """Used rectangle that still holds a value (drop styled-but-empty tail)."""
    max_r = ws.max_row or 0
    max_c = ws.max_column or 0
    last_r, last_c = 0, 0
    for r in range(1, max_r + 1):
        for c in range(1, max_c + 1):
            if ws.cell(row=r, column=c).value is not None:
                last_r = max(last_r, r)
                last_c = max(last_c, c)
    return last_r, last_c


def sheet_to_raw_text(ws) -> str:
    """One sheet → raw openpyxl dump with Excel coords + merge list."""
    nrows, ncols = _content_bounds(ws)
    lines = [f"nrows={nrows} ncols={ncols}"]

    merges = []
    for mr in ws.merged_cells.ranges:
        merges.append(str(mr))
    lines.append("MERGED_A1: " + (", ".join(merges) if merges else "(none)"))

    if nrows == 0 or ncols == 0:
        lines.append("(empty sheet)")
        return "\n".join(lines)

    for r in range(1, nrows + 1):
        parts = []
        for c in range(1, ncols + 1):
            letter = get_column_letter(c)
            text = _cell_to_text(ws.cell(row=r, column=c).value)
            # Escape pipes so row joins stay unambiguous.
            text = text.replace("|", "\\|")
            parts.append(f"{letter}={text}")
        lines.append(f"r{r}: " + " | ".join(parts))
    return "\n".join(lines)


def workbook_to_raw_text(file_path: str) -> str:
    """Load workbook with openpyxl and serialize every sheet."""
    wb = load_workbook(file_path, data_only=True)
    try:
        parts = []
        for ws in wb.worksheets:
            body = sheet_to_raw_text(ws)
            parts.append(
                f"=== SHEET: {ws.title} ===\n{body}\n=== END SHEET: {ws.title} ==="
            )
        return "\n\n".join(parts)
    finally:
        wb.close()


# ---------- Response schema (same as markdown baseline) ----------
class Cell(BaseModel):
    column_name: str
    value: str


class Row(BaseModel):
    cells: list[Cell]


class TableRegion(BaseModel):
    table_name: str = Field(description="Short descriptive name of the table")
    start_row: int
    end_row: int
    start_col: str = Field(description="Column letter or header where the table starts")
    end_col: str = Field(description="Column letter or header where the table ends")
    rows: list[Row]


class SheetResult(BaseModel):
    sheet_name: str
    tables: list[TableRegion]


class WorkbookResult(BaseModel):
    """Wrapper so one call can return every sheet."""
    sheets: list[SheetResult]


# ---------- Token tracking ----------
def extract_usage(response) -> dict:
    u = response.usage_metadata
    return {
        "input_tokens": u.prompt_token_count or 0,
        "output_tokens": u.candidates_token_count or 0,
        "thinking_tokens": getattr(u, "thoughts_token_count", 0) or 0,
        "total_tokens": u.total_token_count or 0,
    }


# ---------- OpenRouter (OpenAI-compatible: Qwen or GPT-6 Luna) ----------
def call_openrouter(prompt: str, model: str, label: str):
    """Same system prompt and WorkbookResult schema as the Gemini call."""
    if not QWEN_API_KEY:
        raise RuntimeError("Set QWEN_API_KEY (or OPENROUTER_API_KEY) in .env")
    llm = ChatOpenAI(
        model=model,
        api_key=QWEN_API_KEY,
        base_url=QWEN_BASE_URL,
        temperature=0,
    )
    structured = llm.with_structured_output(
        WorkbookResult, method="function_calling", include_raw=True
    )
    out = structured.invoke([("system", SYSTEM_PROMPT), ("user", prompt)])
    if out["parsed"] is None:
        raw = out["raw"]
        reason = (raw.response_metadata or {}).get("finish_reason")
        raise RuntimeError(
            f"{label} output did not match schema: parsing_error={out['parsing_error']!r}, "
            f"finish_reason={reason!r}, tool_calls={len(raw.tool_calls or [])}, "
            f"content={str(raw.content)[:200]!r}"
        )
    u = out["raw"].usage_metadata or {}
    usage = {
        "input_tokens": u.get("input_tokens", 0),
        "output_tokens": u.get("output_tokens", 0),
        "thinking_tokens": 0,
        "total_tokens": u.get("total_tokens", 0),
    }
    return out["parsed"].sheets, usage


# ---------- Single call for the whole workbook ----------
def analyze_workbook(file_path: str):
    raw_text = workbook_to_raw_text(file_path)
    prompt = f"""
Extract all tables from the workbook as structured JSON, keyed by table title.

The workbook is provided below as a raw openpyxl cell dump. Rows are labeled
r<row> (1-based Excel row); cells are A=... | B=... | ... Use those
coordinates for start_row / end_row / start_col / end_col. MERGED_A1 lists
merges — use the top-left anchor only (no forward-fill). Follow the system
rules for header bands, " > " column names, values, and col_<n> inference.

Workbook raw extract:
{raw_text}
"""
    if PROVIDER == "qwen":
        return call_openrouter(prompt, QWEN_MODEL, "Qwen")
    if PROVIDER == "openai":
        return call_openrouter(prompt, OPENROUTER_OPENAI_BASELINE_MODEL, "OpenAI")
    response = gemini_client().models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=WorkbookResult,
            temperature=0,
        ),
    )
    results: list[SheetResult] = response.parsed.sheets
    return results, extract_usage(response)


def region_to_a1(region) -> str:
    """TableRegion -> 'A4:M14' exactly as predicted, no changes."""
    return f"{region.start_col}{region.start_row}:{region.end_col}{region.end_row}"


def results_to_regions(results: list) -> list[str]:
    """list[SheetResult] -> flat list of ranges, e.g. ['A4:M14', 'A1:C3']"""
    return [region_to_a1(t) for sheet in results for t in sheet.tables]


def to_table_dict(results):
    out = {}
    for sheet in results:
        for table in sheet.tables:
            out[table.table_name] = [
                {cell.column_name: cell.value for cell in row.cells}
                for row in table.rows
            ]
    return out


def to_usage_record(usage, node, attempt=0):
    return {
        "node": node,
        "attempt": attempt,
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "total_tokens": usage["total_tokens"],
    }


def process_files_in_batches(file_list, batch_size=4, pause_seconds=100,
                             prefix="raw_benchmark", save_root=None,
                             failures_path=None):
    total_files = len(file_list)
    failed = []

    for i in range(0, total_files, batch_size):
        batch = file_list[i:i + batch_size]

        print(f"\n--- Processing batch {i // batch_size + 1} ({len(batch)} files) ---")
        for file_path in batch:
            # One bad file (schema miss, API error, ...) must not stop the run.
            # Nothing is saved for it, so --resume retries it later.
            try:
                all_results, usage = analyze_workbook(file_path)
                usage = [to_usage_record(usage, node="detect_tables", attempt=0)]
                filename = str(Path(file_path).stem) + ".xlsx"
                print(f"Performing Evaluation for \t : {filename}")
                data = to_table_dict(all_results)
                regions = results_to_regions(all_results)
                response = {"tables": data, "regions": regions, "usage": usage}
                ev = TableResultAdapter(
                    filename, response["tables"], response["regions"],
                    response["usage"], prefix, save_root=save_root,
                )
                ev()
            except Exception as exc:
                log.error("FAILED %s -> %s: %s", Path(file_path).name,
                          type(exc).__name__, exc)
                record_failure(failures_path, file_path, exc)
                failed.append(Path(file_path).name)

        if i + batch_size < total_files:
            log.info(
                "Batch completed. Pausing for %s seconds to avoid rate limits...",
                pause_seconds,
            )
            time.sleep(pause_seconds)

    log.info("Done: %d succeeded, %d failed out of %d",
             total_files - len(failed), len(failed), total_files)
    if failed:
        log.info("Failed files logged to %s. Rerun with --resume to retry them.",
                 failures_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Raw openpyxl baseline over the 200 ground-truth workbooks."
    )
    parser.add_argument(
        "--provider", choices=["gemini", "qwen", "openai"], default="gemini"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip files that already have a result folder in the output directory.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    PROVIDER = args.provider

    if PROVIDER == "qwen":
        out_dir, prefix = ROOT_DIR / "results" / "baselines" / "qwen" / "PYXL", "qwen_pyxl"
    elif PROVIDER == "openai":
        out_dir, prefix = ROOT_DIR / "results" / "baselines" / "openai" / "PYXL", "openai_pyxl"
    else:
        out_dir, prefix = ROOT_DIR / "results" / "baselines" / "gemini" / "PYXL", "raw_bench"
    out_dir.mkdir(parents=True, exist_ok=True)

    file_list = ground_truth_benchmark_files()
    if args.resume:
        done = {p.name for p in out_dir.iterdir() if p.is_dir()}
        file_list = [f for f in file_list if f.stem not in done]

    print(f"Provider \t \t : {PROVIDER} -> {out_dir.name}")
    print(f"Number of files to process \t \t : {len(file_list)}")
    process_files_in_batches(
        file_list, batch_size=4, pause_seconds=100,
        prefix=prefix, save_root=out_dir,
        failures_path=ROOT_DIR / "results" / "failures" / f"{PROVIDER}_PYXL_failures.jsonl",
    )
