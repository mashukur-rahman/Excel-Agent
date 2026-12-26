# pip install google-genai pandas tabulate pydantic openpyxl langchain-openai
import argparse
import os
import time
import pandas as pd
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
# (full markdown, no peek/codegen), but naming, bounds, merges, and values align.
SYSTEM_PROMPT = """
You are an expert at analyzing the structure of raw Excel spreadsheets and
extracting every distinct table into structured JSON.

You are given the FULL workbook as markdown. Each sheet is wrapped in
=== SHEET: <name> === ... === END SHEET: <name> ===. Inside a sheet, the
"Excel Row" column is the real 1-based Excel row number, and the remaining
column headers are Excel letters (A, B, C, ...). Cell text is the value at
that coordinate. There are no separate region proposals, peeks, or images —
infer layout from the markdown alone.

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
- Use real Excel coordinates from the markdown (1-based rows; letter columns).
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
    a) If the cell belongs to a MERGED block, take the ANCHOR value (top-left
       of that merge). That value covers ONLY that merged rectangle.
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


# ---------- Your function ----------
def xlsx_sheet_to_markdown(df: pd.DataFrame, sheet_name: str) -> str:
    # No column/value ffill — matches agent merge semantics (anchor only).
    # Empty cells stay blank so the model sees the true grid.
    p_df = df.copy().fillna("")
    return p_df.to_markdown(index=False)


# ---------- Give the model real Excel coordinates ----------
def load_sheets_raw(path: str) -> dict[str, pd.DataFrame]:
    """Read every sheet from A1 onward with NO header handling, so position
    in the DataFrame == position in Excel (no 'Unnamed: 0' headers)."""
    wb = load_workbook(path, data_only=True)
    sheets = {}
    for ws in wb.worksheets:
        rows = [
            [c.value for c in row]
            for row in ws.iter_rows(min_row=1, min_col=1,
                                    max_row=ws.max_row, max_col=ws.max_column)
        ]
        sheets[ws.title] = pd.DataFrame(rows)
    return sheets


def add_excel_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Column headers -> Excel letters (A, B, C...), plus an 'Excel Row' column
    holding the real row number. The sheet's own header text stays as a normal row."""
    d = df.copy()
    d.columns = [get_column_letter(i + 1) for i in range(d.shape[1])]
    d.insert(0, "Excel Row", range(1, len(d) + 1))
    return d


# ---------- Response schema ----------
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


# ---------- Combine all sheets into one prompt ----------
def workbook_to_markdown(sheets: dict[str, pd.DataFrame]) -> str:
    parts = []
    for name, df in sheets.items():
        md = xlsx_sheet_to_markdown(add_excel_coordinates(df), name)
        parts.append(f"=== SHEET: {name} ===\n{md}\n=== END SHEET: {name} ===")
    return "\n\n".join(parts)


# ---------- Token tracking ----------
def extract_usage(response) -> dict:
    u = response.usage_metadata
    return {
        "input_tokens": u.prompt_token_count or 0,
        "output_tokens": u.candidates_token_count or 0,
        "thinking_tokens": getattr(u, "thoughts_token_count", 0) or 0,  # billed as output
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
def analyze_workbook(sheets: dict[str, pd.DataFrame]):
    sheet_md = workbook_to_markdown(sheets)
    # Same task wording as the agent's default user_prompt; content is markdown
    # instead of peeks/snapshots because this baseline has no tool loop.
    prompt = f"""
Extract all tables from the workbook as structured JSON, keyed by table title.

The workbook is provided below as markdown. "Excel Row" is the real 1-based
Excel row; other headers are column letters. Use those coordinates for
start_row / end_row / start_col / end_col. Follow the system rules for
header bands, " > " column names, merges (anchor only — no forward-fill),
values, and col_<n> inference.

Workbook markdown:
{sheet_md}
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
                             prefix='md_benchmark', save_root=None,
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
                # Raw A1 grid (no header=0) so header-band text stays as data rows
                # and coordinates match Excel — same contract as add_excel_coordinates.
                sheets = load_sheets_raw(file_path)
                all_results, usage = analyze_workbook(sheets)
                usage = [to_usage_record(usage, node="detect_tables", attempt=0)]
                filename = str(Path(file_path).stem)+".xlsx"
                print(f'Performing Evaluation for \t : {filename}')
                data = to_table_dict(all_results)
                regions = results_to_regions(all_results)
                response = {'tables':data, 'regions': regions, 'usage':usage }
                ev = TableResultAdapter(filename, response['tables'], response['regions'],
                                        response['usage'], prefix, save_root=save_root)
                ev()
            except Exception as exc:
                print(f"FAILED \t\t : {Path(file_path).name} -> {type(exc).__name__}: {exc}")
                record_failure(failures_path, file_path, exc)
                failed.append(Path(file_path).name)

        # If there are still files remaining, pause to respect rate limits
        if i + batch_size < total_files:
            print(f"Batch completed. Pausing for {pause_seconds} seconds to avoid rate limits...")
            time.sleep(pause_seconds)

    print(f"Done: {total_files - len(failed)} succeeded, {len(failed)} failed out of {total_files}")
    if failed:
        print(f"Failed files logged to {failures_path}. Rerun with --resume to retry them.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Markdown baseline over the 200 ground-truth workbooks."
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
        out_dir, prefix = ROOT_DIR / "results" / "baselines" / "qwen" / "MD", "qwen_md"
    elif PROVIDER == "openai":
        out_dir, prefix = ROOT_DIR / "results" / "baselines" / "openai" / "MD", "openai_md"
    else:
        out_dir, prefix = ROOT_DIR / "results" / "baselines" / "gemini" / "MD", "md_bench"
    out_dir.mkdir(parents=True, exist_ok=True)

    file_list = ground_truth_benchmark_files()
    if args.resume:
        done = {p.name for p in out_dir.iterdir() if p.is_dir()}
        file_list = [f for f in file_list if f.stem not in done]

    print(f"Provider \t \t : {PROVIDER} -> {out_dir.name}")
    print(f'Number of files to process \t \t : {len(file_list)}')
    process_files_in_batches(
        file_list, batch_size=4, pause_seconds=100,
        prefix=prefix, save_root=out_dir,
        failures_path=ROOT_DIR / "results" / "failures" / f"{PROVIDER}_MD_failures.jsonl",
    )
