# -*- coding: utf-8 -*-
"""Excel Extraction Agent.

Extracts all tables from a messy Excel workbook into structured JSON using:
- Adaptive inspection (peek-on-demand) to keep token usage low
- LLM table detection (tool-calling loop) with structural repair
  (group headers, mid-sheet re-headers, full width)
- Code generation → execute → validate → retry for deterministic extraction
- Merge-aware extraction (fills merged cells before reading)
"""

import os
import re
import json
import signal
import logging
import tempfile
from collections import Counter
from typing import TypedDict

from config import API_KEY

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from langgraph.graph import StateGraph, END
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)
log.disabled = True


class AgentState(TypedDict):
    file_path: str
    user_prompt: str
    target_schema: dict
    inspection: dict | None
    detected_tables: list[dict] | None
    global_header_rows: dict | None   # sheet name → list of group-header row indices
    generated_code: str | None
    result: dict | None
    errors: list[str]
    attempt: int
    success: bool
    token_usage: list[dict]

def _extract_usage(response, node_name: str, state: AgentState) -> dict:
    """Pull token usage from an LLM response, tagged with node + attempt."""
    usage = {}
    # LangChain exposes usage metadata here
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        usage = {
            "node": node_name,
            "attempt": state.get("attempt", 0),
            "input_tokens": response.usage_metadata.get("input_tokens", 0),
            "output_tokens": response.usage_metadata.get("output_tokens", 0),
            "total_tokens": response.usage_metadata.get("total_tokens", 0),
        }
    elif hasattr(response, "response_metadata") and response.response_metadata:
        # fallback — Gemini sometimes puts it here
        meta = response.response_metadata.get("usage_metadata", {})
        usage = {
            "node": node_name,
            "attempt": state.get("attempt", 0),
            "input_tokens": meta.get("prompt_token_count", 0),
            "output_tokens": meta.get("candidates_token_count", 0),
            "total_tokens": meta.get("total_token_count", 0),
        }

    log.info(
        "[%s] Tokens — input: %d, output: %d, total: %d",
        node_name,
        usage.get("input_tokens", 0),
        usage.get("output_tokens", 0),
        usage.get("total_tokens", 0),
    )
    return usage


def invoke_and_track(llm, prompt, node_name: str, state: AgentState) -> tuple[str, list[dict]]:
    """Invoke LLM and track token usage per node."""
    response = llm.invoke(prompt)
    usage = _extract_usage(response, node_name, state)
    return response.content, usage

# ── Config ────────────────────────────────────────────────────────────────
OVERVIEW_MAX_ROWS = 50
OVERVIEW_FIRSTCELL_LEN = 40
PEEK_MAX_ROWS = 60
PEEK_MAX_COLS = 60
MAX_PEEK_CELLS = 4000
MAX_INSPECT_ROUNDS = 30

ROW_GAP = 0     # how many consecutive empty rows are tolerated WITHIN a table
COL_GAP = 0     # how many consecutive empty cols are tolerated WITHIN a table
MIN_CELLS = 4   # minimum non-empty cells for a leaf to count as a real table
MAX_CUT_DEPTH = 40  # safety cap on recursion


# ── Workbook cache ───────────────────────────────────────────────────────
class WorkbookCache:
    """Reads each sheet once (header=None) and serves cheap in-memory slices."""
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.xl = pd.ExcelFile(file_path)
        self.sheet_names = list(self.xl.sheet_names)
        self._dfs: dict[str, pd.DataFrame] = {}

    def df(self, sheet: str) -> pd.DataFrame:
        if sheet not in self._dfs:
            self._dfs[sheet] = pd.read_excel(
                self.file_path, sheet_name=sheet, header=None
            )
        return self._dfs[sheet]


def _cell_str(val) -> str:
    return "" if pd.isna(val) else str(val).strip()


def build_nonempty_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean grid: True where the cell has real content."""
    vals = df.values
    nrows, ncols = vals.shape
    mask = np.zeros((nrows, ncols), dtype=bool)
    for i in range(nrows):
        for j in range(ncols):
            v = vals[i, j]
            if not pd.isna(v) and str(v).strip() != "":
                mask[i, j] = True
    return mask


# ── 1D projection segmentation ──────────────────────────────────────────
def segments_from_projection(present: np.ndarray, gap: int = 0) -> list[tuple[int, int]]:
    """
    Given a 1D boolean array (True = this row/col has content somewhere in
    the current region), returns contiguous (start, end) index segments,
    splitting wherever there's a run of `False` longer than `gap`.

    gap=0 -> ANY empty row/col causes a split (strictest, matches "track
    data coming after empty columns").
    """
    idxs = np.where(present)[0]
    if len(idxs) == 0:
        return []
    segments = []
    start = prev = idxs[0]
    for i in idxs[1:]:
        if i - prev - 1 > gap:   # more than `gap` empty rows/cols between them
            segments.append((start, prev))
            start = i
        prev = i
    segments.append((start, prev))
    return segments


# ── Recursive X-Y cut table detection ────────────────────────────────────
def xy_cut(
    mask: np.ndarray,
    r0: int, r1: int, c0: int, c1: int,
    row_gap: int = ROW_GAP,
    col_gap: int = COL_GAP,
    min_cells: int = MIN_CELLS,
    depth: int = 0,
) -> list[dict]:
    """
    Recursively splits the region [r0:r1, c0:c1] by scanning for empty
    column gaps first (horizontal scan -> splits side-by-side tables),
    then within each resulting slice scans for empty row gaps (vertical
    scan -> splits stacked tables). Repeats until neither cut is possible,
    which is when a slice is a single table (a leaf).

    Re-running both cuts at every recursion level (rather than once
    globally) is what correctly separates tables that overlap in row-range
    but not column-range, or vice versa.
    """
    if depth > MAX_CUT_DEPTH or r0 > r1 or c0 > c1:
        return []

    sub = mask[r0:r1 + 1, c0:c1 + 1]
    if sub.sum() < min_cells:
        return []

    # --- horizontal scan: does any column gap split this region left/right? ---
    col_present = sub.any(axis=0)
    col_segments = segments_from_projection(col_present, gap=col_gap)

    if len(col_segments) > 1:
        regions = []
        for cs, ce in col_segments:
            regions.extend(
                xy_cut(mask, r0, r1, c0 + cs, c0 + ce,
                       row_gap, col_gap, min_cells, depth + 1)
            )
        return regions

    # --- vertical scan: does any row gap split this region top/bottom? ---
    row_present = sub.any(axis=1)
    row_segments = segments_from_projection(row_present, gap=row_gap)

    if len(row_segments) > 1:
        regions = []
        for rs, re in row_segments:
            regions.extend(
                xy_cut(mask, r0 + rs, r0 + re, c0, c1,
                       row_gap, col_gap, min_cells, depth + 1)
            )
        return regions

    # --- leaf: no further cuts possible in either direction -> one table ---
    ys, xs = np.where(sub)
    tr0, tr1 = r0 + int(ys.min()), r0 + int(ys.max())
    tc0, tc1 = c0 + int(xs.min()), c0 + int(xs.max())
    return [{
        "row_range": (tr0, tr1),
        "col_range": (tc0, tc1),
        "n_cells": int(sub.sum()),
    }]


def detect_table_regions(
    df: pd.DataFrame,
    row_gap: int = ROW_GAP,
    col_gap: int = COL_GAP,
    min_cells: int = MIN_CELLS,
) -> list[dict]:
    """Entry point: runs recursive X-Y cut over the whole sheet."""
    mask = build_nonempty_mask(df)
    if not mask.any():
        return []
    nrows, ncols = mask.shape
    regions = xy_cut(mask, 0, nrows - 1, 0, ncols - 1, row_gap, col_gap, min_cells)
    # reading order: top-to-bottom, then left-to-right
    regions.sort(key=lambda r: (r["row_range"][0], r["col_range"][0]))
    return regions


# ── Compact 2D-aware overview ────────────────────────────────────────────
def build_overview(cache: WorkbookCache) -> str:
    """
    Compact structural map of the workbook. Each sheet is first split into
    table regions via recursive X-Y cut, then a per-row compact map is
    emitted, scoped to each region's own row/col bounds.
    """
    lines: list[str] = [
        "OVERVIEW FORMAT: per sheet, one or more REGION blocks are shown.",
        "Each region is a detected table's bounding box: rows=<r0>-<r1> cols=<c0>-<c1>.",
        "Within a region: r<row>: n=<non_empty_in_region> span=<col_clusters> | <first_non_empty_text>",
        "col_clusters is a comma-separated list of 'c0-c1' runs.",
        "Empty rows within a region are shown as 'r<a>-<b>: EMPTY'. Rows/cols are 0-indexed.",
    ]

    for sheet in cache.sheet_names:
        df = cache.df(sheet)
        nrows, ncols = df.shape
        lines.append(f'\n=== Sheet "{sheet}" shape={nrows}x{ncols} ===')

        regions = detect_table_regions(df)
        if not regions:
            lines.append("(no non-empty regions detected)")
            continue

        mask = build_nonempty_mask(df)

        for ridx, region in enumerate(regions):
            r0, r1 = region["row_range"]
            c0, c1 = region["col_range"]
            lines.append(
                f'--- region {ridx}: rows={r0}-{r1} cols={c0}-{c1} '
                f'(n_cells={region["n_cells"]}) ---'
            )

            region_h = r1 - r0 + 1
            shown_rows = min(region_h, OVERVIEW_MAX_ROWS)
            empty_start: int | None = None

            for offset in range(shown_rows):
                i = r0 + offset
                row_mask = mask[i, c0:c1 + 1]
                nonempty = int(row_mask.sum())

                if nonempty == 0:
                    empty_start = i if empty_start is None else empty_start
                    continue
                if empty_start is not None:
                    span = (f"r{empty_start}" if empty_start == i - 1
                            else f"r{empty_start}-{i - 1}")
                    lines.append(f"{span}: EMPTY")
                    empty_start = None

                col_positions = [c0 + j for j, m in enumerate(row_mask) if m]
                clusters = []
                start = prev = col_positions[0]
                for cpos in col_positions[1:]:
                    if cpos - prev > 1:
                        clusters.append((start, prev))
                        start = cpos
                    prev = cpos
                clusters.append((start, prev))
                span_str = ",".join(f"{a}-{b}" for a, b in clusters)

                first_col = col_positions[0]
                preview = _cell_str(df.iat[i, first_col])[:OVERVIEW_FIRSTCELL_LEN]
                lines.append(f"r{i}: n={nonempty} span={span_str} | {preview!r}")

            if empty_start is not None:
                last_i = r0 + shown_rows - 1
                span = (f"r{empty_start}" if empty_start == last_i
                        else f"r{empty_start}-{last_i}")
                lines.append(f"{span}: EMPTY")

            if region_h > shown_rows:
                lines.append(
                    f"... {region_h - shown_rows} more rows in this region "
                    f"not shown (use peek_region to inspect)."
                )

    return "\n".join(lines)





def _format_region(df: pd.DataFrame, r0: int, r1: int, c0: int, c1: int) -> str:
    lines = []
    for i in range(r0, r1 + 1):
        vals = [_cell_str(df.iat[i, j]) for j in range(c0, c1 + 1)]
        lines.append(f"r{i}: {json.dumps(vals, ensure_ascii=False)}")
    return "\n".join(lines)

def inspect_node(state: AgentState) -> dict:
    log.info("── INSPECT ──────────────────────────────")
    xl = pd.ExcelFile(state["file_path"])
    log.info("Sheets found: %s", xl.sheet_names)
    return {
        "inspection": {"sheet_names": list(xl.sheet_names)},
        "attempt": 0,
        "errors": [],
        "success": False,
    }


def clean_code(raw) -> str:
    # Handle cases where LLM returns a list of content blocks
    if isinstance(raw, list):
        raw = " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in raw
        )
    raw = str(raw)  # final safety cast
    raw = re.sub(r"```(?:python)?", "", raw)
    raw = re.sub(r"```", "", raw)
    return raw.strip()

_DETECT_SYSTEM_PROMPT = """
You are an expert at analyzing the structure of raw Excel spreadsheets.
Your ONLY job is to identify where each distinct table starts and ends,
INCLUDING its exact column boundaries — not just its rows.

The overview you are given is already split into REGION blocks per sheet:

    --- region <i>: rows=<r0>-<r1> cols=<c0>-<c1> (n_cells=<n>) ---
    r<row>: n=<non_empty> span=<col_clusters> | <first_non_empty_text>

Each region is a candidate table's bounding box, already isolated by empty-row/
empty-column gaps using a 2D layout scan (NOT a naive per-row scan). This means:

- Two tables that sit in the SAME row range but different column ranges will
  appear as SEPARATE region blocks (e.g. region 0: rows=4-9 cols=1-6, region 1:
  rows=4-9 cols=16-24). These are DIFFERENT tables. Never merge them into one
  table entry, and never let one table's header_cols or data rows extend into
  another region's column range, even though the row numbers overlap.
- Within a single region, the `span=<col_clusters>` on each row shows one or more
  `c0-c1` runs. Multiple runs on the same row mean that row has an internal gap
  WITHIN this table (e.g. a spacer column) — this is still one table, do not
  split on this alone.
- A region is a starting hypothesis, not gospel: a region can occasionally
  contain a title/banner row plus one table below it (title rows have very low
  n and don't repeat), or in rare cases two tables that touch with no empty
  row/col between them. Use peek_region to confirm before trusting a region's
  boundaries blindly, especially near its top (titles/headers) and its left/
  right edges (true column extent).

To keep token usage low, you are NOT given every cell up front. Inspect
additional cell values ON DEMAND with the peek_region tool, and ONLY for rows/
columns you cannot resolve from the overview. When peeking to confirm a table's
column extent, peek ONLY within that region's own col range (plus a small
margin), never the full sheet width — peeking wider defeats the purpose of the
region split and risks you visually blending two tables back together.

A "table" is a rectangular block of related data with a header row (column
names) and one or more data rows below it, CONFINED to one region's column
range. Tables can be separated by:
- Empty rows or columns (already reflected as separate regions where possible)
- A title/label row before the header
- A different set of column names starting mid-sheet
- Keyword rows like "Total", "Section 2", etc.

CLASSIFY EACH NON-DATA ROW CAREFULLY — this is the most common source of errors:
- TITLE / BANNER: one descriptive phrase (often a single merged cell spanning
  most of the region's width, or narrower than the table below it). Put this in
  table_title ONLY. Never put it in global_header_rows or header_row.
- CAPTION / NOTE: a free-text sentence not aligned to columns. IGNORE entirely.
- GROUP HEADER: short labels that sit above GROUPS of leaf columns, within the
  SAME region as the table they belong to. These MUST go in global_header_rows.
  Tell-tale: the leaf header_row below repeats the same names across columns;
  those repeats are only unique once combined with the group labels above.
- LEAF COLUMN NAMES: the row of actual column names -> header_row.

WORKFLOW:
1. Read the overview, region by region.
2. Use peek_region to inspect only the ambiguous rows/columns (headers, titles,
   boundaries) — bounded to one region's col range at a time.
3. When confident about every table, call submit_tables EXACTLY ONCE.

All row/column indices are 0-indexed and must match the overview. Row and
column indices are PER SHEET (not relative to the region).

submit_tables schema:
- global_header_rows: list[int]
  * GROUP HEADER rows only (as defined above). Prefer rows shared across tables
    IN THE SAME REGION. Do not assume a group-header row found in one region
    applies to a different region, even on the same sheet, unless you have
    confirmed via peek that the same row also has group labels over that
    region's columns.
  * Do NOT put title, banner, or caption rows here.
  * Do NOT put a table's leaf header_row here.
  * If no group headers exist, return [].
- tables: list of objects, each:
  {
    "sheet": "Sheet1",
    "table_title": "Sales Data",
    "header_row": 2,
    "data_start_row": 3,
    "data_end_row": 15,
    "col_start": 1,
    "col_end": 7,
    "header_cols": [1, 2, 3, 4, 5, 6, 7],
    "notes": "why these boundaries; which region this came from"
  }

  col_start/col_end are MANDATORY and must equal min(header_cols)/max(header_cols).
  They must stay within the source region's own cols=<c0>-<c1> bounds (small,
  peek-confirmed adjustments are fine, e.g. trimming a blank edge column, but
  col_start/col_end must never cross into a DIFFERENT region's column range).

Rules:
- Be exhaustive — do not miss any table on any sheet or any region.
- One region normally produces exactly one table. If a region clearly contains
  a title row followed by a genuinely separate mid-region re-header (see below),
  it may produce more than one table — but never fewer than the number of
  visually distinct header rows you can confirm via peek.
- Never let two tables from different regions share overlapping column ranges
  in your output, even if their row ranges overlap — this is the #1 failure
  mode to avoid.
- If unsure about row boundaries, prefer wider row bounds; but column bounds
  must stay tightly inside the source region — never widen col_start/col_end
  to "be safe."
- Never put a group-header label into table_title.
- Never list a table's header_row inside global_header_rows.
- If the leaf header_row repeats names, you MUST include the group-header
  row(s) above it in global_header_rows.
- A group label spanning a merged range appears only in its first (top-left)
  column in the overview; covered columns look blank — treat the whole span as
  that label, but only up to the region's own col_end.
- MID-SHEET RE-HEADER: after some data (often after an empty gap), a NEW leaf
  header row that reuses many labels from the previous leaf row but CHANGES at
  least one description/category label is a SEPARATE table. Give it its own
  entry with that row as header_row. It may share the same group-header rows
  and the same col_start/col_end if it is still within the same region. Do NOT
  fold it into the previous table as data.
- WIDTH: header_cols must cover the FULL table width — every leaf column
  through the last non-empty leaf label (including every repeated metric under
  every group) — but must stop at the region's col_end. Peek far enough right
  within the region to see the last leaf label, never past it into another
  region's columns.
"""


_DETECT_SYSTEM_PROMPT += """

DETERMINING data_end_row (this is the most common source of errors — follow
this rule precisely):
- data_end_row is the LAST row, within this table's region, that has any
  non-empty cell inside the table's own col_start-col_end range.
- Do NOT stop early because a row's preview text looks like a summary,
  footnote, or is sparse (e.g. only one populated cell). If that row's
  non-empty cell(s) fall within col_start-col_end and there is no fully-EMPTY
  row (per the overview) between it and the previous data row, it IS still
  part of this table's data (e.g. a "Subtotal" or "Total" row is normally the
  LAST data row of the table, not a new table and not excluded).
- Do NOT extend data_end_row past a row the overview marks EMPTY, and do NOT
  extend it past the region's own rows=<r0>-<r1> upper bound.
- Do NOT extend data_end_row into a MID-SHEET RE-HEADER row (a new leaf header
  row per the rule above) — that row starts a new table instead.
- If the overview shows "... N more rows in this region not shown", you MUST
  peek_region the remainder of that region before finalizing data_end_row —
  never guess or truncate a table just because the overview view was cut off.
- Before calling submit_tables, for EACH table re-check: does the region's own
  stated rows=<r0>-<r1> upper bound (r1) match data_end_row, OR is there a
  confirmed EMPTY row / re-header row strictly between data_end_row and r1
  that justifies stopping earlier? If neither is true, you have stopped too
  early — extend data_end_row and re-verify via peek_region if uncertain.
"""

def _row_nonempty_labels(df: pd.DataFrame, row_idx: int, cols: list[int] | None = None) -> list[str]:
    """Return stripped string labels for cells in a row (empty string if blank)."""
    if row_idx < 0 or row_idx >= len(df):
        return []
    row = df.iloc[row_idx]
    if cols is None:
        cols = list(range(len(row)))
    out = []
    for c in cols:
        if c < 0 or c >= len(row):
            out.append("")
        else:
            out.append(_cell_str(row.iloc[c]))
    return out


def _last_occupied_col(df: pd.DataFrame, row_idx: int) -> int:
    """Rightmost column index with a non-empty cell on this row, or -1."""
    if row_idx < 0 or row_idx >= len(df):
        return -1
    last = -1
    for c, val in enumerate(df.iloc[row_idx]):
        if _cell_str(val) or (not pd.isna(val) and str(val).strip() != ""):
            last = c
    return last


def _as_global_row_list(global_header_rows) -> list[int]:
    """Normalize dict-or-list global headers to a flat list of row indices."""
    if isinstance(global_header_rows, dict):
        rows: set[int] = set()
        for v in global_header_rows.values():
            rows.update(int(r) for r in (v or []))
        return sorted(rows)
    return [int(r) for r in (global_header_rows or [])]


def _globals_for_sheet(global_header_rows, sheet: str) -> list[int]:
    if isinstance(global_header_rows, dict):
        return [int(r) for r in (global_header_rows.get(sheet) or [])]
    return [int(r) for r in (global_header_rows or [])]


def _clamp_detection_bounds(cache: WorkbookCache, tables: list[dict], global_header_rows) -> tuple[list[dict], list[int] | dict]:
    """Clamp row/col indices to each sheet's actual pandas shape.

    openpyxl max_row/max_column often include empty trailing cells that pandas
    drops, so an LLM (or overview) can report data_end_row past df.shape[0]-1
    and cause IndexError: positional indexers are out-of-bounds at execute time.
    """
    was_dict = isinstance(global_header_rows, dict)
    flat_globals = _as_global_row_list(global_header_rows)

    sheets_used = {t.get("sheet") for t in (tables or []) if t.get("sheet")}
    if not sheets_used:
        sheets_used = set(cache.sheet_names)

    max_row_by_sheet = {s: cache.df(s).shape[0] - 1 for s in sheets_used if s in cache.sheet_names}

    clamped_flat: list[int] = []
    for gr in flat_globals:
        if any(0 <= gr <= max_row_by_sheet.get(s, -1) for s in sheets_used):
            clamped_flat.append(gr)
        else:
            log.warning("Dropping out-of-bounds global_header_row %d", gr)

    out: list[dict] = []
    for table in tables or []:
        t = dict(table)
        sheet = t.get("sheet")
        if sheet not in cache.sheet_names:
            out.append(t)
            continue
        nrows, ncols = cache.df(sheet).shape
        max_r, max_c = nrows - 1, ncols - 1

        def _clamp_row(key: str, default: int) -> int:
            raw = t.get(key, default)
            try:
                v = int(raw)
            except (TypeError, ValueError):
                v = default
            return max(0, min(v, max_r))

        header_row = _clamp_row("header_row", 0)
        data_start = _clamp_row("data_start_row", header_row + 1)
        data_end = _clamp_row("data_end_row", data_start)
        if data_start < header_row + 1:
            data_start = min(header_row + 1, max_r)
        if data_end < data_start:
            data_end = data_start

        cols = t.get("header_cols")
        if isinstance(cols, list) and cols:
            cols = sorted({int(c) for c in cols if 0 <= int(c) <= max_c})
        if not cols:
            cols = list(range(0, max_c + 1))

        if (
            header_row != t.get("header_row")
            or data_start != t.get("data_start_row")
            or data_end != t.get("data_end_row")
            or cols != t.get("header_cols")
        ):
            log.info(
                "Clamped bounds for %r on '%s': header=%s data=%s..%s cols=0..%s "
                "(sheet shape %sx%s)",
                t.get("table_title"), sheet, header_row, data_start, data_end,
                cols[-1] if cols else -1, nrows, ncols,
            )

        t["header_row"] = header_row
        t["data_start_row"] = data_start
        t["data_end_row"] = data_end
        t["header_cols"] = cols
        out.append(t)

    if was_dict:
        localized = {}
        for sheet, rows in global_header_rows.items():
            max_r = max_row_by_sheet.get(sheet, -1)
            localized[sheet] = sorted({int(r) for r in (rows or []) if 0 <= int(r) <= max_r})
        # ensure every used sheet has an entry
        for sheet in sheets_used:
            localized.setdefault(sheet, [])
        return out, localized
    return out, clamped_flat


def _expand_header_cols(cache: WorkbookCache, tables: list[dict], global_header_rows) -> list[dict]:
    """Widen each table's header_cols to the sheet-inferred full width.

    Width is derived dynamically from whatever is actually present:
      - leaf header_row non-empty cells
      - that sheet's global header row anchors
      - any non-empty cell in the table's data row range
    No column-name vocabulary. Result is always clamped to df.shape[1].
    """
    out: list[dict] = []
    for table in tables or []:
        t = dict(table)
        sheet = t.get("sheet")
        if sheet not in cache.sheet_names:
            out.append(t)
            continue
        df = cache.df(sheet)
        header_row = int(t.get("header_row", -1))
        if header_row < 0 or header_row >= len(df):
            out.append(t)
            continue

        data_start = int(t.get("data_start_row", header_row + 1))
        data_end = int(t.get("data_end_row", data_start))
        data_start = max(0, min(data_start, len(df) - 1))
        data_end = max(data_start, min(data_end, len(df) - 1))

        last = _last_occupied_col(df, header_row)

        for gr in _globals_for_sheet(global_header_rows, sheet):
            last = max(last, _last_occupied_col(df, gr))

        for r in range(data_start, data_end + 1):
            last = max(last, _last_occupied_col(df, r))

        if last < 0:
            out.append(t)
            continue

        last = min(last, df.shape[1] - 1)
        new_cols = list(range(0, last + 1))
        old = t.get("header_cols")
        if old != new_cols:
            log.info(
                "Expanding header_cols for %r on '%s': %s → 0..%d (%d cols)",
                t.get("table_title"), sheet,
                f"{len(old)} cols" if isinstance(old, list) else old,
                last, len(new_cols),
            )
        t["header_cols"] = new_cols
        out.append(t)
    return out


def _has_duplicate_labels(labels: list[str]) -> bool:
    nonempty = [x for x in labels if x]
    return len(nonempty) != len(set(nonempty))


def _looks_like_title_or_caption(labels: list[str]) -> bool:
    """One long phrase (or a sentence) rather than short column-group labels."""
    nonempty = [x for x in labels if x]
    if not nonempty:
        return False
    if len(nonempty) == 1:
        text = nonempty[0]
        return len(text) > 25 or " " in text and len(text.split()) >= 3
    # caption-like: few cells, at least one is sentence-ish
    if len(nonempty) <= 2:
        return any(len(x) > 30 or (":" in x and len(x) > 15) for x in nonempty)
    return False


def _looks_like_group_header(group_labels: list[str], leaf_labels: list[str]) -> bool:
    """Sparse short labels over a denser leaf row — typical grouped header."""
    g_nonempty = [x for x in group_labels if x]
    l_nonempty = [x for x in leaf_labels if x]
    if not g_nonempty or not l_nonempty:
        return False
    if _looks_like_title_or_caption(group_labels):
        return False
    # group rows are usually sparser than the leaf row
    if len(g_nonempty) >= len(l_nonempty):
        return False
    # short labels (region / metric group names), not long sentences
    if any(len(x) > 40 for x in g_nonempty):
        return False
    return True


def _cell_is_number(val) -> bool:
    if pd.isna(val):
        return False
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return True
    s = str(val).strip().replace(",", ".")
    if not s:
        return False
    try:
        float(s)
        return True
    except ValueError:
        return False


def _looks_like_mid_sheet_reheader(
    df: pd.DataFrame, row_idx: int, cols: list[int], primary_leaf: list[str],
) -> bool:
    """True if this row is a new leaf header rather than data.

    Structural signals only (no column-name vocabulary):
    - reuses ≥2 labels from the primary leaf (shared metric/descriptor names)
    - almost entirely non-numeric (data rows have many numbers)
    - differs from the primary leaf somewhere
    """
    if row_idx < 0 or row_idx >= len(df):
        return False
    labels = _row_nonempty_labels(df, row_idx, cols)
    nonempty = [x for x in labels if x]
    if len(nonempty) < 3:
        return False

    primary_set = {x.lower() for x in primary_leaf if x}
    if not primary_set:
        return False
    overlap = sum(1 for x in nonempty if x.lower() in primary_set)
    if overlap < 2:
        return False

    numeric = sum(
        1 for c in cols
        if c < df.shape[1] and _cell_is_number(df.iat[row_idx, c])
    )
    if numeric >= 2:
        return False

    if [x.lower() for x in labels] == [x.lower() for x in primary_leaf]:
        return False
    return True


def _section_title_from_leaf(leaf_labels: list[str], primary_leaf: list[str]) -> str | None:
    """Pick a section title from a re-header leaf without a hardcoded vocab.

    Prefer the first label that is NOT among the primary leaf's repeated labels
    (those repeats are usually the shared metrics). Fall back to the first label
    that differs from the primary leaf at the same position.
    """
    counts = Counter(x.lower() for x in primary_leaf if x)
    repeating = {lab for lab, n in counts.items() if n >= 2}
    for lab in leaf_labels:
        if lab and lab.lower() not in repeating:
            return lab
    for a, b in zip(leaf_labels, primary_leaf):
        if a and a.lower() != (b or "").lower():
            return a
    return next((x for x in leaf_labels if x), None)


def _split_mid_sheet_reheaders(cache: WorkbookCache, tables: list[dict]) -> list[dict]:
    """Split a table when a mid-range row is a new leaf header."""
    out: list[dict] = []
    for table in tables or []:
        t = dict(table)
        sheet = t.get("sheet")
        if sheet not in cache.sheet_names:
            out.append(t)
            continue
        df = cache.df(sheet)
        header_row = int(t.get("header_row", -1))
        data_start = int(t.get("data_start_row", header_row + 1))
        data_end = int(t.get("data_end_row", data_start))
        cols = t.get("header_cols")
        if not isinstance(cols, list) or not cols:
            cols = list(range(df.shape[1]))
        else:
            cols = [int(c) for c in cols]

        primary_leaf = _row_nonempty_labels(df, header_row, cols)
        scan_end = len(df) - 1
        splits: list[int] = []
        for r in range(data_start, scan_end + 1):
            if _looks_like_mid_sheet_reheader(df, r, cols, primary_leaf):
                splits.append(r)

        if not splits:
            out.append(t)
            continue

        log.info(
            "Splitting table %r on '%s' at mid-sheet re-header row(s) %s",
            t.get("table_title"), sheet, splits,
        )

        boundaries = [header_row] + splits
        for i, h in enumerate(boundaries):
            next_h = boundaries[i + 1] if i + 1 < len(boundaries) else None
            if next_h is not None:
                seg_end = next_h - 1
                while seg_end > h and not any(_row_nonempty_labels(df, seg_end, cols)):
                    seg_end -= 1
            else:
                seg_end = max(data_end, scan_end)
                while seg_end > h and not any(_row_nonempty_labels(df, seg_end, cols)):
                    seg_end -= 1

            seg_data_start = h + 1
            if seg_data_start > seg_end:
                continue

            leaf_labels = _row_nonempty_labels(df, h, cols)
            if i == 0:
                title = t.get("table_title")
            else:
                title = _section_title_from_leaf(leaf_labels, primary_leaf) or f"Section {i + 1}"

            seg = {
                **t,
                "header_row": h,
                "data_start_row": seg_data_start,
                "data_end_row": seg_end,
                "table_title": title or t.get("table_title") or f"Table {i + 1}",
                "notes": (t.get("notes") or "") + (
                    f" | split at mid-sheet re-header r{h}" if i > 0 else ""
                ),
            }
            out.append(seg)
    return out


def _localize_global_headers(
    cache: WorkbookCache, tables: list[dict], global_header_rows: list[int],
) -> dict[str, list[int]]:
    """Map group-header rows onto each sheet independently.

    A workbook-wide flat list overfits multi-sheet files where sheets differ.
    For each sheet, keep only candidate rows that sit ABOVE that sheet's earliest
    table header_row and are in-bounds for that sheet.
    """
    candidates = [int(r) for r in (global_header_rows or [])]
    per_sheet: dict[str, list[int]] = {}
    tables_by_sheet: dict[str, list[dict]] = {}
    for t in tables or []:
        sheet = t.get("sheet")
        if not sheet:
            continue
        tables_by_sheet.setdefault(sheet, []).append(t)

    for sheet, sheet_tables in tables_by_sheet.items():
        if sheet not in cache.sheet_names:
            per_sheet[sheet] = []
            continue
        max_r = cache.df(sheet).shape[0] - 1
        earliest_header = min(int(t.get("header_row", 0)) for t in sheet_tables)
        rows = sorted({
            r for r in candidates
            if 0 <= r <= max_r and r < earliest_header
        })
        per_sheet[sheet] = rows
    return per_sheet


def _repair_detection(cache: WorkbookCache, tables: list[dict], global_header_rows) -> tuple[list[dict], dict, bool]:
    """Safety net: split mid-sheet re-headers; promote missing group headers;
    expand/clamp bounds; localize globals per sheet.

    Returns (tables, global_header_rows_by_sheet, still_has_duplicates).
    """
    tables = _split_mid_sheet_reheaders(cache, tables)
    globals_set = set(_as_global_row_list(global_header_rows))
    repaired_tables: list[dict] = []
    still_dup = False

    for table in tables or []:
        t = dict(table)
        sheet = t.get("sheet")
        if sheet not in cache.sheet_names:
            repaired_tables.append(t)
            continue
        df = cache.df(sheet)
        header_row = int(t.get("header_row", -1))
        cols = t.get("header_cols")
        if not isinstance(cols, list) or not cols:
            cols = list(range(df.shape[1]))
        else:
            cols = [int(c) for c in cols]

        leaf = _row_nonempty_labels(df, header_row, cols)
        if not _has_duplicate_labels(leaf):
            repaired_tables.append(t)
            continue

        log.info(
            "Leaf header_row %d on '%s' has duplicate labels %s — repairing.",
            header_row, sheet, [x for x in leaf if x],
        )

        # Scan up to 4 rows above the leaf for group headers / a real title.
        candidate_groups: list[int] = []
        title_candidate: str | None = None
        for r in range(header_row - 1, max(-1, header_row - 5), -1):
            labels = _row_nonempty_labels(df, r, cols)
            if not any(labels):
                continue
            if _looks_like_title_or_caption(labels):
                if title_candidate is None:
                    title_candidate = next(x for x in labels if x)
                continue
            if _looks_like_group_header(labels, leaf):
                candidate_groups.append(r)

        candidate_groups.sort()  # top → bottom
        for r in candidate_groups:
            globals_set.add(r)

        # If table_title is actually a group label, replace with banner title.
        current_title = str(t.get("table_title") or "").strip()
        group_texts: set[str] = set()
        for r in candidate_groups:
            group_texts.update(x for x in _row_nonempty_labels(df, r, cols) if x)
        if current_title in group_texts and title_candidate:
            log.info("Fixing table_title %r → %r", current_title, title_candidate)
            t["table_title"] = title_candidate
        elif (not current_title or current_title in group_texts) and title_candidate:
            t["table_title"] = title_candidate

        if not candidate_groups and not any(r < header_row for r in globals_set):
            still_dup = True
        elif _has_duplicate_labels(leaf) and not candidate_groups and not globals_set:
            still_dup = True

        repaired_tables.append(t)

    for t in repaired_tables:
        sheet = t.get("sheet")
        if sheet not in cache.sheet_names:
            continue
        df = cache.df(sheet)
        header_row = int(t.get("header_row", -1))
        cols = t.get("header_cols") or list(range(df.shape[1]))
        cols = [int(c) for c in cols]
        leaf = _row_nonempty_labels(df, header_row, cols)
        if _has_duplicate_labels(leaf):
            covering = [r for r in globals_set if r < header_row]
            if not covering:
                still_dup = True

    repaired_globals = sorted(globals_set)
    repaired_tables, repaired_globals = _clamp_detection_bounds(
        cache, repaired_tables, repaired_globals,
    )
    repaired_tables = _expand_header_cols(cache, repaired_tables, repaired_globals)
    repaired_tables, repaired_globals = _clamp_detection_bounds(
        cache, repaired_tables, repaired_globals,
    )
    # Always return per-sheet map for codegen (general multi-sheet case).
    if isinstance(repaired_globals, dict):
        per_sheet = repaired_globals
    else:
        per_sheet = _localize_global_headers(cache, repaired_tables, repaired_globals)
    return repaired_tables, per_sheet, still_dup

def _force_submit(llm, submit_tables, messages, captured, usages, state, reason: str) -> None:
    """Force the model to finalize by binding ONLY submit_tables with a required
    tool choice. Used when rounds/peek-budget are exhausted or the model never
    submitted on its own, so detection always returns its best determination."""
    log.info("Forcing submit_tables (%s).", reason)
    prompt = messages + [HumanMessage(content=(
        "You must finalize now. Based on everything you have inspected so far, "
        "call submit_tables with your best determination of ALL tables and any "
        "global header rows. Do not request more data."
    ))]
    try:
        forced = llm.bind_tools([submit_tables], tool_choice="any")
        response = forced.invoke(prompt)
    except Exception as exc:
        log.warning("Forced submit invocation failed: %s", exc)
        return
    usages.append(_extract_usage(response, "detect_tables", state))
    for tc in getattr(response, "tool_calls", None) or []:
        if tc.get("name") == "submit_tables":
            try:
                submit_tables.invoke(tc.get("args", {}) or {})
            except Exception as exc:
                log.warning("Forced submit args invalid: %s", exc)

def detect_tables_node(state: AgentState, llm) -> dict:
    log.info("── DETECT TABLES (adaptive) ─────────────")

    cache = WorkbookCache(state["file_path"])
    overview = build_overview(cache)

    budget = {"cells": 0}
    captured: dict = {}

    @tool
    def peek_region(
        sheet: str,
        row_start: int,
        row_end: int,
        col_start: int = 0,
        col_end: int | None = None,
    ) -> str:
        """Return the actual cell values for a bounded, 0-indexed inclusive region
        of a sheet, as compact `r<i>: [values]` lines. Use this to inspect headers,
        titles, or table boundaries you cannot resolve from the overview."""
        if sheet not in cache.sheet_names:
            return f"ERROR: unknown sheet '{sheet}'. Available: {cache.sheet_names}"
        df = cache.df(sheet)
        nrows, ncols = df.shape
        r0 = max(0, int(row_start))
        r1 = min(nrows - 1, int(row_end))
        c0 = max(0, int(col_start))
        c1 = (ncols - 1) if col_end is None else min(ncols - 1, int(col_end))
        if r1 < r0 or c1 < c0:
            return "ERROR: empty range after clamping to sheet bounds."
        r1 = min(r1, r0 + PEEK_MAX_ROWS - 1)
        c1 = min(c1, c0 + PEEK_MAX_COLS - 1)
        cells = (r1 - r0 + 1) * (c1 - c0 + 1)
        if budget["cells"] + cells > MAX_PEEK_CELLS:
            return (
                f"ERROR: peek budget exceeded ({budget['cells']}/{MAX_PEEK_CELLS} "
                "cells used). Submit your answer now with submit_tables."
            )
        budget["cells"] += cells
        log.info(
            "peek %s r%d-%d c%d-%d (%d cells, budget %d/%d)",
            sheet, r0, r1, c0, c1, cells, budget["cells"], MAX_PEEK_CELLS,
        )
        return (
            f'sheet "{sheet}" rows {r0}-{r1} cols {c0}-{c1}:\n'
            + _format_region(df, r0, r1, c0, c1)
        )

    @tool
    def submit_tables(global_header_rows: list[int], tables: list[dict]) -> str:
        """Submit the final detected layout once every table is identified.
        global_header_rows: row indices that globally label columns for all tables
        (empty list if none). tables: list of table boundary objects."""
        captured["global_header_rows"] = global_header_rows or []
        captured["tables"] = tables or []
        return "submitted"

    tools_by_name = {"peek_region": peek_region, "submit_tables": submit_tables}
    llm_tools = llm.bind_tools([peek_region, submit_tables])

    messages = [
        SystemMessage(content=_DETECT_SYSTEM_PROMPT),
        HumanMessage(content=f"WORKBOOK OVERVIEW:\n{overview}"),
    ]
    usages: list[dict] = []

    for rnd in range(MAX_INSPECT_ROUNDS):
        # Reserve the final round (or a spent peek budget) for a forced submit,
        # so the model can never run out of turns still peeking.
        if rnd == MAX_INSPECT_ROUNDS - 1 or budget["cells"] >= MAX_PEEK_CELLS:
            reason = "peek budget exhausted" if budget["cells"] >= MAX_PEEK_CELLS \
                else "final round reached"
            _force_submit(llm, submit_tables, messages, captured, usages, state, reason)
            break

        response = llm_tools.invoke(messages)
        usages.append(_extract_usage(response, "detect_tables", state))
        messages.append(response)

        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            messages.append(HumanMessage(content=(
                "Call submit_tables now if you have identified all tables, "
                "otherwise use peek_region to inspect the parts you are unsure about."
            )))
            continue

        submitted = False
        for tc in tool_calls:
            name = tc.get("name")
            args = tc.get("args", {}) or {}
            fn = tools_by_name.get(name)
            if fn is None:
                messages.append(ToolMessage(
                    content=f"ERROR: unknown tool '{name}'.", tool_call_id=tc["id"]
                ))
                continue
            try:
                out = fn.invoke(args)
            except Exception as exc:  # bad args → let the model correct itself
                out = f"ERROR calling {name}: {type(exc).__name__}: {exc}"
            messages.append(ToolMessage(content=str(out), tool_call_id=tc["id"]))
            if name == "submit_tables" and captured:
                submitted = True

        if submitted:
            break

    # If submit_tables was still never captured, do one last forced submit
    # (no free-text JSON parsing — a tool-calling model should answer via the tool).
    if "tables" not in captured:
        _force_submit(
            llm, submit_tables, messages, captured, usages, state,
            "no submission after loop",
        )

    detected = captured.get("tables") or []
    global_header_rows = captured.get("global_header_rows") or []

    # Safety net: repair missing group headers / misused titles when the leaf
    # header_row has duplicate labels (the Survey failure mode).
    detected, global_header_rows, still_dup = _repair_detection(
        cache, detected, global_header_rows,
    )
    if still_dup:
        log.warning(
            "Leaf headers still have unresolved duplicates after repair; "
            "forcing a corrective submit_tables."
        )
        messages.append(HumanMessage(content=(
            "Your previous submission is incomplete: at least one table's "
            "header_row has DUPLICATE column names. You MUST put the group-header "
            "row(s) ABOVE that leaf row into global_header_rows, and put the banner "
            "title (not a group label) into table_title. Call submit_tables again now."
        )))
        _force_submit(
            llm, submit_tables, messages, captured, usages, state,
            "duplicate leaf headers",
        )
        detected = captured.get("tables") or detected
        global_header_rows = captured.get("global_header_rows") or global_header_rows
        detected, global_header_rows, still_dup = _repair_detection(
            cache, detected, global_header_rows,
        )
        if still_dup:
            log.warning("Duplicates remain even after corrective submit.")

    if not detected:
        log.warning("Detection produced no tables even after forced submit.")

    log.info(
        "Detected %d table(s); global_header_rows=%s; %d peek cell(s) across %d round(s).",
        len(detected or []), global_header_rows, budget["cells"], len(usages),
    )

    return {
        "detected_tables": detected or [],
        "global_header_rows": global_header_rows or {},
        "token_usage": state.get("token_usage", []) + usages,
    }

def generate_code_node(state: AgentState, llm) -> dict:
    attempt = state.get("attempt", 0) + 1
    log.info("── GENERATE CODE (attempt %d) ───────────", attempt)

    # Tell the codegen the real pandas shapes so it never indexes past them.
    sheet_shapes: dict[str, list[int]] = {}
    try:
        cache = WorkbookCache(state["file_path"])
        for s in cache.sheet_names:
            sheet_shapes[s] = list(cache.df(s).shape)
    except Exception as exc:
        log.warning("Could not read sheet shapes for codegen: %s", exc)

    prompt = f"""
You are an Excel extraction code generator.

TASK:
{state["user_prompt"]}

TARGET OUTPUT FORMAT:
{json.dumps(state["target_schema"], indent=2)}

SHEET SHAPES (nrows, ncols) as pandas reads them — NEVER index outside these:
{json.dumps(sheet_shapes, indent=2)}

GLOBAL HEADER ROWS BY SHEET (sheet name → group-header row indices for THAT sheet):
{json.dumps(state.get("global_header_rows") or {}, indent=2)}

DETECTED TABLES:
{json.dumps(state["detected_tables"], indent=2)}

PREVIOUS CODE (if any):
{state.get("generated_code") or "N/A"}

ERRORS (if any):
{json.dumps(state.get("errors", []), indent=2)}

Requirements:
- Return ONLY Python code. No markdown. No explanations.
- Define exactly: def extract_all(file_path: str) -> dict
- Use pandas only (already imported as pd).
- Use the table_title as the dict key.
- Output: {{"Table Title": [{{"col": "val"}}]}}
- Drop rows where all values are empty.
- CRITICAL — Building column names from group headers + leaf header:
    * GLOBAL HEADER ROWS BY SHEET maps each sheet to its group-header row indices.
      For each table, look up ONLY that table's sheet (empty list if absent).
    * For each detected table, build column names by combining:
        Step 1: Read that sheet's global header rows from the full sheet (header=None).
                Forward-fill empty cells horizontally in each row (.ffill()).
        Step 2: Read the table's own header_row (also from full sheet, header=None).
                Forward-fill empty cells horizontally.
        Step 3: For each column index in header_cols, concatenate non-empty values
                from global rows (top to bottom) + table header row, using " > ".
                Skip blanks. If a value equals the previous segment, do not duplicate it.
        Step 4: Slice data rows data_start_row..data_end_row separately from headers.
    * Example: globals give "RegionA" then "Zone1" for a column, leaf gives "Price"
               → "RegionA > Zone1 > Price".
    * Columns whose leaf label is unique across the header band may keep just that label.
    * After building names, ensure uniqueness; if a duplicate remains, append " > col_<i>".
      NEVER use pandas suffixes like name.1, name.2 as final names.
    * WIDTH: use EVERY index in header_cols / every leaf-labeled column — do not stop
      after the first group of repeated metrics.
- BOUNDS SAFETY: clamp all row/col indices to raw.shape before iloc/iat.
- Prefer .ffill() over deprecated fillna(method=...).
- No file writes. No network calls. Deterministic.
"""

    raw, usage = invoke_and_track(llm, prompt, "generate_code", state)

    if isinstance(raw, list):
        raw = " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in raw
        )

    code = clean_code(str(raw))
    log.info("Generated %d lines of code.", code.count("\n") + 1)

    return {
        "generated_code": code,
        "attempt": attempt,
        "token_usage": state.get("token_usage", []) + [usage],
    }

_SAFE_MODULES = {"pandas", "pd", "openpyxl", "re", "math", "json", "collections"}
_BLOCKED_MODULES = {"os", "sys", "subprocess", "shutil", "socket", "importlib", "builtins"}
EXEC_TIMEOUT_SECONDS = 10


def _timeout_handler(signum, frame):
    raise TimeoutError("Code execution exceeded timeout.")


def materialize_unmerged(file_path: str) -> str:
    """Write a copy of the workbook where every merged cell block is filled with
    its anchor (top-left) value, and return the new file path.

    Excel stores a merged block's value only in its anchor cell, so pandas returns
    NaN for the rest of the block. Filling the block makes vertically-merged label
    columns (e.g. a category merged down several rows) carry their value on every
    row. This is used ONLY for extraction — detection still reads the original file,
    so global-header detection is unaffected. The generated code's horizontal
    forward-fill for header rows stays correct because filling is idempotent there.
    Values are read with data_only=True, matching pandas' own read semantics.
    """
    wb = load_workbook(file_path, data_only=True)
    try:
        for ws in wb.worksheets:
            for rng in list(ws.merged_cells.ranges):  # copy — unmerge mutates the set
                anchor = ws.cell(row=rng.min_row, column=rng.min_col).value
                ws.unmerge_cells(str(rng))
                for r in range(rng.min_row, rng.max_row + 1):
                    for c in range(rng.min_col, rng.max_col + 1):
                        ws.cell(row=r, column=c).value = anchor
        fd, tmp_path = tempfile.mkstemp(suffix=".xlsx", prefix="unmerged_")
        os.close(fd)
        wb.save(tmp_path)
    finally:
        wb.close()
    return tmp_path


def execute_code_node(state: AgentState) -> dict:
    log.info("── EXECUTE CODE ─────────────────────────")
    code = state["generated_code"]

    # Rudimentary static safety check
    for bad in _BLOCKED_MODULES:
        pattern = rf"\b(import\s+{bad}|from\s+{bad}\s+import)\b"
        if re.search(pattern, code):
            msg = f"Safety violation: use of blocked module '{bad}' detected."
            log.warning(msg)
            return {"result": None, "errors": [msg]}

    namespace = {"pd": pd, "__builtins__": {"print": print, "len": len,
                                             "range": range, "enumerate": enumerate,
                                             "zip": zip, "str": str, "int": int,
                                             "float": float, "list": list, "dict": dict,
                                             "set": set, "tuple": tuple, "bool": bool,
                                             "isinstance": isinstance, "type": type,
                                             "hasattr": hasattr, "getattr": getattr,
                                             "max": max, "min": min, "sum": sum,
                                             "abs": abs, "round": round,
                                             "__import__": __import__}}

    # Set execution timeout (Unix only; Windows / non-main threads have no SIGALRM)
    try:
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(EXEC_TIMEOUT_SECONDS)
    except (AttributeError, OSError, ValueError):
        pass

    # Run extraction against a merge-filled copy so vertically-merged cells carry
    # their value on every row. Detection already ran on the original file.
    working_path = materialize_unmerged(state["file_path"])

    try:
        exec(code, namespace)  # noqa: S102
        extract_all = namespace.get("extract_all")
        if extract_all is None:
            raise NameError("extract_all() function not defined in generated code.")
        result = extract_all(working_path)
        log.info("Execution succeeded. Tables returned: %s", list(result.keys()))
        return {"result": result, "errors": []}
    except Exception as exc:
        msg = f"Execution error: {type(exc).__name__}: {exc}"
        log.warning(msg)
        return {"result": None, "errors": [msg]}
    finally:
        try:
            signal.alarm(0)
        except (AttributeError, OSError, ValueError):
            pass
        try:
            os.remove(working_path)
        except OSError:
            pass

def validate_output(result: dict | None, schema: dict) -> tuple[bool, list[str]]:
    errors: list[str] = []

    if result is None:
        return False, ["Result is None — execution likely failed."]

    if not isinstance(result, dict):
        return False, [f"Result must be a dict, got {type(result).__name__}."]

    min_tables = schema.get("min_tables", 1)
    min_rows = schema.get("min_rows_per_table", 1)
    required_keys = schema.get("required_keys", [])

    if len(result) < min_tables:
        errors.append(f"Expected at least {min_tables} table(s), got {len(result)}.")

    for title, rows in result.items():
        if not isinstance(rows, list):
            errors.append(f"Table '{title}': value must be a list, got {type(rows).__name__}.")
            continue

        if len(rows) < min_rows:
            errors.append(f"Table '{title}': expected ≥{min_rows} row(s), got {len(rows)}.")

        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                errors.append(f"Table '{title}', row {i}: must be a dict.")
                continue
            if not row:
                errors.append(f"Table '{title}', row {i}: empty dict.")
                continue
            for key in required_keys:
                if key not in row:
                    errors.append(f"Table '{title}', row {i}: missing required key '{key}'.")

    return len(errors) == 0, errors


def validate_node(state: AgentState) -> dict:
    log.info("── VALIDATE ─────────────────────────────")
    ok, errors = validate_output(state["result"], state["target_schema"])
    if ok:
        log.info("Validation PASSED.")
    else:
        log.warning("Validation FAILED: %s", errors)
    return {"success": ok, "errors": errors}

MAX_ATTEMPTS = 5


def should_retry(state: AgentState) -> str:
    if state["success"]:
        log.info("✓ Success after %d attempt(s).", state["attempt"])
        return "end"
    if state["attempt"] >= MAX_ATTEMPTS:
        log.warning("✗ Max attempts (%d) reached without success.", MAX_ATTEMPTS)
        return "end"
    log.info("↺ Retrying… (attempt %d/%d)", state["attempt"], MAX_ATTEMPTS)
    return "generate_code"


def build_graph(llm):
    graph = StateGraph(AgentState)

    graph.add_node("inspect", inspect_node)
    graph.add_node("detect_tables", lambda s: detect_tables_node(s, llm))
    graph.add_node("generate_code", lambda s: generate_code_node(s, llm))
    graph.add_node("execute_code", execute_code_node)
    graph.add_node("validate", validate_node)

    graph.set_entry_point("inspect")
    graph.add_edge("inspect", "detect_tables")
    graph.add_edge("detect_tables", "generate_code")
    graph.add_edge("generate_code", "execute_code")
    graph.add_edge("execute_code", "validate")
    graph.add_conditional_edges(
        "validate",
        should_retry,
        {
            "generate_code": "generate_code",
            "end": END,
        },
    )

    return graph.compile()

def _table_to_a1_region(table: dict) -> str | None:
    """Convert a detected table's 0-based bounds to an Excel A1 range.

    Box = first header_row .. data_end_row, min(header_cols) .. max(header_cols).
    Example: {"header_rows": [5], "data_end_row": 115, "header_cols": [0..14]}
    → "A6:O116".
    """
    hr = [int(r) for r in (table.get("header_rows") or [])]
    cols = [int(c) for c in (table.get("header_cols") or [])]
    if not hr or not cols:
        return None
    try:
        r0 = min(hr)
        r1 = int(table.get("data_end_row", max(hr)))
        c0, c1 = min(cols), max(cols)
    except (TypeError, ValueError):
        return None
    if r1 < r0 or c1 < c0:
        return None
    return (f"{get_column_letter(c0 + 1)}{r0 + 1}:"
            f"{get_column_letter(c1 + 1)}{r1 + 1}")


def _tables_to_a1_regions(tables: list[dict] | None) -> list[str]:
    """Final post-repair regions as TableSense-style A1 strings."""
    out = []
    for t in tables or []:
        a1 = _table_to_a1_region(t)
        if a1 and a1 not in out:
            out.append(a1)
    return out

def run_agent(
    file_path: str,
    user_prompt: str = "Extract all tables as JSON objects keyed by table title.",
    target_schema: dict | None = None,
) -> dict:
    """
    Run the extraction agent on an Excel workbook.

    Parameters
    ----------
    file_path      : Path to the .xlsx workbook.
    user_prompt    : Natural-language description of what to extract.
    target_schema  : Validation constraints (min_tables, min_rows_per_table, required_keys).

    Returns
    -------
    The final AgentState dict.
    """
    if target_schema is None:
        target_schema = {
            "format": {"Table Title": [{"key": "value"}]},
            "min_tables": 1,
            "min_rows_per_table": 1,
        }

    llm = init_chat_model(
        model="gemini-3.1-flash-lite",
        model_provider="google_genai",
        temperature=0,
        google_api_key = API_KEY,
        #google_api_key="AIzaSyAAujAXtxvFWpgTPYlit7ZkXfyOyLtC2dQ",
        
    )

    app = build_graph(llm)

    final_state = app.invoke({
        "file_path": file_path,
        "user_prompt": user_prompt,
        "target_schema": target_schema,
        "inspection": None,
        "global_header_rows": {},
        "generated_code": None,
        "result": None,
        "errors": [],
        "attempt": 0,
        "success": False,
        "token_usage": [],
    })
    final_state["output"] = {
        "tables": final_state.get("result"),
        "table_regions": {},
    }

    return final_state