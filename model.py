# -*- coding: utf-8 -*-
"""Excel extraction agent.

Run one backbone and one ablation the same way evaluation selects a method:

    python model.py --method QWEN_XY_MMCG
    python model.py --method XY_MMCG
    python model.py --method OPENAI_MM

Bare names (MMCG, XY_AM, ...) are Gemini. QWEN_ and OPENAI_ prefixes select
those backbones. OPENAI means OpenAI AM. Ablation tokens set the switches:
XY turns on XY-cut; AM and MMCG turn on code generation; MM and MMCG turn on
vision.

Existing result folders are left in place. Pass --rerun to extract a workbook
again. Use --file for a single workbook.

# Multimodal Excel extraction agent

Generalized pipeline for an arbitrary Excel schema.

1. **XY-cut** proposes table regions from empty-row and empty-column gaps.
   Toggle with `USE_XY_CUT` in the config cell (ablation: `False` → one content bbox per sheet).
2. **Detection agent** reads a compact overview plus a color sheet map. When a boundary is ambiguous it calls `peek_region`. The tool result contains the cell text, a style summary (bold, fill, merges), and a **snapshot of that same window**. Row and column gutters on the image are the real 0-based indices. Values come from the text. The image is only for layout: bold, borders, fills, alignment, magenta merge outlines.
   Toggle with `USE_VISION` (ablation: `False` → text+style only; no sheet maps, peek snapshots, or codegen header images).
3. A snapshot is part of the tool result. A `submit_tables` issued in the same turn as a new peek is rejected, so the model has to look at the image before it commits.
4. **Repair** clamps bounds, grows columns to the containing region, and keeps a column that is covered by a merge **inside that region**.
5. **Code generation** receives the detected `header_rows` (top to bottom), the merge map, and a snapshot of each header band. Toggle with `USE_CODEGEN` (ablation: `False` → deterministic extractor from detection params; no LLM code). A label covers its own cell, or the whole merged rectangle. Parts are joined top to bottom with ` > `. A duplicate name keeps the first column and suffixes the later ones with ` > col_<sheet column>`.
6. **Execution** runs that function on `read_sheet`, the same grid the detector indexed. A cell inside a merge takes the anchor value. Datetimes become `YYYY-MM-DD` (or `YYYY-MM-DD HH:MM:SS`). Numbers stay full-precision numbers. Empty cells are null.
7. **Header inference** names a column that has no header, using that column's own values. If the values do not support a name, the key stays `col_<sheet column>` (0-based).
8. **Validate**, then retry code generation only (detection is not repeated).

`run_agent` returns full agent state. The public payload is `state["output"]`:
`{"tables": <extracted JSON>, "table_regions": ["C119:O135", "A6:O116", ...]}`
(A1 ranges from each table's header band through `data_end_row`, full `header_cols` width).
`state["result"]` is still just the tables dict (used by validation).
`state["detected_tables"]` keeps the detailed detection objects.

Run the cells top to bottom. Set `FILE` in the last cell.
"""

# !pip -q install langgraph langchain langchain-google-genai openpyxl pandas numpy pillow matplotlib

# ── Cell 2: imports, state, usage ─────────────────────────────────────────
import os, io, re, json, math, base64, signal, inspect, logging, warnings
from collections import Counter
from datetime import date, datetime
from typing import TypedDict

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_OTHERS = _ROOT / "others"
for _path in (_ROOT, _OTHERS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from config import API_KEY

# Backbone selected by --method. Gemini AM/MM/XY_AM/XY_MM call Google directly.
# Gemini DET/MMCG/XY_DET/XY_MMCG keep the published OpenRouter routing.
PROVIDER = "gemini"
USE_OPENAI_TOOL_PROTOCOL = False
GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_BASE_URL = None
GEMINI_API_KEY = None
import config
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from openpyxl import load_workbook
from openpyxl.utils import column_index_from_string, get_column_letter
from openpyxl.styles.colors import COLOR_INDEX
from langgraph.graph import StateGraph, END
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

warnings.filterwarnings("ignore", module="openpyxl")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)
log.disabled = True



USE_XY_CUT = True
USE_VISION = False
USE_CODEGEN = False
# ── Cell 3: config ────────────────────────────────────────────────────────
# Ablation switches — flip these for experiments; pipeline stays intact.
# False → no empty-row/col splits; each sheet is one content bounding box.
# USE_XY_CUT = SET_XY_CUT
# # False → text+style only (no sheet maps, peek snapshots, or codegen header images).
# USE_VISION = SET_VISION
# # True  -> LLM writes extract_all() then exec (current core path).
# # False -> deterministic extractor uses detection params only (ablation).
# USE_CODEGEN = SET_CODEGEN





class AgentState(TypedDict):
    file_path: str
    user_prompt: str
    target_schema: dict
    inspection: dict | None
    detected_tables: list[dict] | None
    generated_code: str | None
    result: dict | None
    errors: list[str]
    attempt: int
    success: bool
    token_usage: list[dict]
    output: dict | None  # {"tables": result, "table_regions": ["A1:D10", ...]}


def _extract_usage(response, node_name: str, state: AgentState) -> dict:
    usage = {"node": node_name, "attempt": state.get("attempt", 0),
             "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    if response is not None and hasattr(response, "usage_metadata") and response.usage_metadata:
        usage.update({
            "input_tokens": response.usage_metadata.get("input_tokens", 0),
            "output_tokens": response.usage_metadata.get("output_tokens", 0),
            "total_tokens": response.usage_metadata.get("total_tokens", 0),
        })
    elif response is not None and hasattr(response, "response_metadata") and response.response_metadata:
        meta = response.response_metadata.get("usage_metadata", {})
        usage.update({
            "input_tokens": meta.get("prompt_token_count", 0),
            "output_tokens": meta.get("candidates_token_count", 0),
            "total_tokens": meta.get("total_token_count", 0),
        })
    log.info("[%s] Tokens — in:%d out:%d total:%d", node_name,
             usage["input_tokens"], usage["output_tokens"], usage["total_tokens"])
    return usage


def invoke_and_track(llm, prompt, node_name, state):
    response = llm.invoke(prompt)
    usage = _extract_usage(response, node_name, state)
    return response.content, usage

# ── Cell 3: config ────────────────────────────────────────────────────────
# Ablation switches — flip these for experiments; pipeline stays intact.
# False → no empty-row/col splits; each sheet is one content bounding box.
USE_XY_CUT = True
# False → text+style only (no sheet maps, peek snapshots, or codegen header images).
USE_VISION = True
# True  -> LLM writes extract_all() then exec (current core path).
# False -> deterministic extractor uses detection params only (ablation).
USE_CODEGEN = True

OVERVIEW_MAX_ROWS = 50
OVERVIEW_FIRSTCELL_LEN = 40
PEEK_MAX_ROWS = 60
PEEK_MAX_COLS = 60
MAX_PEEK_CELLS = 4000
MAX_INSPECT_ROUNDS = 30

ROW_GAP = 0
COL_GAP = 0
MIN_CELLS = 4
MAX_CUT_DEPTH = 40

IMG_MAX_W, IMG_MAX_H = 768, 768
GMAP_MAX_W, GMAP_MAX_H = 768, 768
GMAP_BAND_ROWS = 300
MAX_GMAP_BANDS = 3
MAX_PEEK_IMAGES = 15
KEEP_LAST_IMAGE_MSGS = 2
CODEGEN_MAX_HEADER_SNAPSHOTS = 4
INFER_MAX_TABLES = 8
INFER_MAX_SAMPLES_PER_COL = 25

# ── Cell 4: workbook cache + X-Y cut ──────────────────────────────────────
class WorkbookCache:
    """One coordinate system for the whole pipeline.
    df(sheet) is the openpyxl display-string grid: the same strings Excel
    shows, with trailing empty rows and columns removed so a styled-but-empty
    tail cannot inflate the sheet. Snapshots, peeks, and extraction share it.
    """

    def __init__(self, file_path: str):
        self.file_path = file_path
        xl = pd.ExcelFile(file_path)
        try:
            self.sheet_names = list(xl.sheet_names)
        finally:
            xl.close()
        self._dfs: dict[str, pd.DataFrame] = {}
        self._display: dict[str, list[list[str]]] = {}
        self._shape: dict[str, tuple[int, int]] = {}

    def df(self, sheet: str) -> pd.DataFrame:
        """Value grid. Same coordinates as the rendered snapshots."""
        if sheet not in self._dfs:
            grid = self.display(sheet)
            self._dfs[sheet] = pd.DataFrame(grid) if grid else pd.DataFrame()
        return self._dfs[sheet]

    def shape(self, sheet: str) -> tuple[int, int]:
        if sheet not in self._shape:
            self._load_display(sheet)
        return self._shape[sheet]

    def display(self, sheet: str) -> list[list[str]]:
        """Row-major list of the strings Excel shows for each cell."""
        if sheet not in self._display:
            self._load_display(sheet)
        return self._display[sheet]

    def _load_display(self, sheet: str):
        wb = load_workbook(self.file_path, data_only=True)
        ws = wb[sheet]
        nrows = ws.max_row or 0
        ncols = ws.max_column or 0
        grid = [["" for _ in range(ncols)] for _ in range(nrows)]
        for i in range(1, nrows + 1):
            for j in range(1, ncols + 1):
                cell = ws.cell(row=i, column=j)
                grid[i - 1][j - 1] = _gt_value_string(cell)
        wb.close()
        # openpyxl max_row/max_column follow the used range, including cells
        # that are styled but empty. Keep only the rectangle that holds a value.
        while grid and not any(cell for cell in grid[-1]):
            grid.pop()
        if grid:
            width = 0
            for row in grid:
                for j, cell in enumerate(row):
                    if cell:
                        width = max(width, j + 1)
            grid = [row[:width] for row in grid] if width else []
        self._display[sheet] = grid
        self._shape[sheet] = (len(grid), len(grid[0]) if grid else 0)


# ── Excel display formatting (dates, numbers, %, currency) ────────────────
from openpyxl.utils.datetime import from_excel as _from_excel  # noqa: E402

_MONTHS = ["January", "February", "March", "April", "May", "June",
           "July", "August", "September", "October", "November", "December"]
_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _tokenize_date_format(fmt: str) -> list[str]:
    """Break an Excel number_format string into formatting tokens, respecting
    quoted literals and [bracketed] sections. Returns tokens like 'yyyy',
    'mmm', '/', ' ', 'mm', etc. Good enough for the great majority of
    date/time formats users create; unknown tokens pass through as literals.
    """
    tokens, i, n = [], 0, len(fmt)
    while i < n:
        ch = fmt[i]
        if ch == '"':                      # quoted literal
            j = fmt.find('"', i + 1)
            if j == -1:
                tokens.append(fmt[i:]); break
            tokens.append(fmt[i + 1:j]); i = j + 1
        elif ch == '[':                    # [Red] [$-409] [h] etc.
            j = fmt.find(']', i + 1)
            if j == -1:
                tokens.append(fmt[i:]); break
            tokens.append(fmt[i:j + 1]); i = j + 1
        elif ch == '\\':                   # escaped next char
            if i + 1 < n:
                tokens.append(fmt[i + 1]); i += 2
            else:
                tokens.append(ch); i += 1
        else:
            tokens.append(ch); i += 1
    # Collapse runs of the same repeated char into tokens: yyyy, mm, dd, hh, ss, etc.
    collapsed = []
    buf = ""
    for t in tokens:
        if len(t) == 1 and t.isalpha():
            if buf and buf[0] == t:
                buf += t
            else:
                if buf:
                    collapsed.append(buf)
                buf = t
        else:
            if buf:
                collapsed.append(buf); buf = ""
            collapsed.append(t)
    if buf:
        collapsed.append(buf)
    return collapsed


def _format_date_with_style(dt, fmt: str) -> str:
    toks = _tokenize_date_format(fmt)
    out = []
    for t in toks:
        lt = t.lower()
        if lt.startswith("["):
            # Color/condition/locale sections: drop from the display.
            continue
        if not lt:
            continue
        if set(lt) == {"y"} and lt[0] == "y":
            out.append(str(dt.year) if len(lt) >= 4 else f"{dt.year % 100:02d}" if len(lt) == 2 else str(dt.year % 100))
        elif set(lt) == {"m"}:
            if len(lt) == 1:
                out.append(str(dt.month))
            elif len(lt) == 2:
                out.append(f"{dt.month:02d}")
            elif len(lt) == 3:
                out.append(_MONTHS[dt.month - 1][:3])
            elif len(lt) == 4:
                out.append(_MONTHS[dt.month - 1])
            else:
                out.append(_MONTHS[dt.month - 1][:3])
        elif set(lt) == {"d"}:
            if len(lt) == 1:
                out.append(str(dt.day))
            elif len(lt) == 2:
                out.append(f"{dt.day:02d}")
            elif len(lt) == 3:
                out.append(_DAYS[dt.weekday()][:3])
            else:
                out.append(_DAYS[dt.weekday()])
        elif set(lt) == {"h"}:
            h = dt.hour % 12 or 12
            out.append(str(h) if len(lt) == 1 else f"{h:02d}")
        elif set(lt) == {"s"}:
            out.append(str(dt.second) if len(lt) == 1 else f"{dt.second:02d}")
        elif lt == "am/pm":
            out.append("AM" if dt.hour < 12 else "PM")
        elif lt == "a/p":
            out.append("A" if dt.hour < 12 else "P")
        elif lt == "general":
            out.append(str(dt))
        elif lt in ("_", "-"):
            pass
        else:
            out.append(t)
    s = "".join(out)
    # Excel uses m for both month and minute; disambiguate minute if m
    # directly follows an h token — a rare conflict. For simplicity and
    # typical US/EU date formats we accept the month interpretation.
    return s.strip() or str(dt)


def _format_number_with_style(v, fmt: str) -> str:
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, int):
        # Integer with no format → as-is.
        return str(v)
    if not isinstance(v, float):
        return str(v)
    lt = fmt.lower()
    if "%" in lt:
        m = re.search(r"0\.(0+)", fmt)
        decimals = len(m.group(1)) if m else 0
        return f"{v * 100:.{decimals}f}%"
    if any(c in fmt for c in ("$", "€", "£", "¥")):
        sym = next(c for c in ("$", "€", "£", "¥") if c in fmt)
        m = re.search(r"0\.(0+)", fmt)
        decimals = len(m.group(1)) if m else 2
        return f"{sym}{v:,.{decimals}f}"
    m = re.search(r"0\.(0+)", fmt)
    decimals = len(m.group(1)) if m else None
    if decimals is None:
        if v.is_integer():
            return str(int(v))
        return f"{v:g}"
    return f"{v:.{decimals}f}"


def _gt_value_string(cell) -> str:
    """Serialize a cell the way the ground-truth JSON does.

    Datetimes are ISO dates, numbers keep full precision, text is unchanged.
    Excel's display format is for the snapshot only.
    """
    if cell is None or cell.value is None:
        return ""
    v = cell.value
    if isinstance(v, datetime):
        if v.hour or v.minute or v.second or v.microsecond:
            return v.strftime("%Y-%m-%d %H:%M:%S")
        return v.strftime("%Y-%m-%d")
    if isinstance(v, date):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return ""
        if v.is_integer():
            return str(int(v))
        return repr(v)
    s = str(v).strip()
    if s in ("nan", "NaN", "NaT", "None"):
        return ""
    return s


def _excel_display_string(cell) -> str:
    """Return the string Excel visually shows for this cell, using the cell's
    number_format. Dates become their formatted display; numbers honor
    their pattern; text comes through as-is. Never emits NaT/NaN."""
    if cell is None or cell.value is None:
        return ""
    v = cell.value
    fmt = (cell.number_format or "").strip()
    lf = fmt.lower()

    # Date-like values (openpyxl already turns Excel dates into datetime/date)
    if isinstance(v, (datetime, date)):
        if fmt in ("", "General", "general"):
            # Default: mimic Excel's default date display; keep ISO without T.
            if isinstance(v, datetime) and (v.hour or v.minute or v.second):
                return v.strftime("%Y-%m-%d %H:%M:%S")
            return v.strftime("%Y-%m-%d")
        return _format_date_with_style(v if isinstance(v, datetime) else datetime(v.year, v.month, v.day), fmt)

    # Numbers with patterns
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if fmt in ("", "General", "general"):
            return str(v) if isinstance(v, int) else (str(int(v)) if float(v).is_integer() else f"{v:g}")
        return _format_number_with_style(v, fmt)

    # Everything else
    s = str(v)
    if s in ("nan", "NaN", "NaT", "None"):
        return ""
    return s


def _cell_str(val) -> str:
    if val is None:
        return ""
    s = str(val)
    if s in ("nan", "NaN", "NaT", "None"):
        return ""
    return s.strip()


def build_nonempty_mask(df: pd.DataFrame) -> np.ndarray:
    vals = df.values
    nrows, ncols = vals.shape
    mask = np.zeros((nrows, ncols), dtype=bool)
    for i in range(nrows):
        for j in range(ncols):
            v = vals[i, j]
            if not pd.isna(v) and str(v).strip() != "" and str(v) not in ("nan", "NaT"):
                mask[i, j] = True
    return mask


def segments_from_projection(present: np.ndarray, gap: int = 0):
    idxs = np.where(present)[0]
    if len(idxs) == 0:
        return []
    segs, start, prev = [], idxs[0], idxs[0]
    for i in idxs[1:]:
        if i - prev - 1 > gap:
            segs.append((start, prev))
            start = i
        prev = i
    segs.append((start, prev))
    return segs


def xy_cut(mask, r0, r1, c0, c1, row_gap=ROW_GAP, col_gap=COL_GAP,
           min_cells=MIN_CELLS, depth=0):
    if depth > MAX_CUT_DEPTH or r0 > r1 or c0 > c1:
        return []
    sub = mask[r0:r1 + 1, c0:c1 + 1]
    if sub.sum() < min_cells:
        return []
    col_segs = segments_from_projection(sub.any(axis=0), gap=col_gap)
    if len(col_segs) > 1:
        out = []
        for cs, ce in col_segs:
            out.extend(xy_cut(mask, r0, r1, c0 + cs, c0 + ce,
                              row_gap, col_gap, min_cells, depth + 1))
        return out
    row_segs = segments_from_projection(sub.any(axis=1), gap=row_gap)
    if len(row_segs) > 1:
        out = []
        for rs, re in row_segs:
            out.extend(xy_cut(mask, r0 + rs, r0 + re, c0, c1,
                              row_gap, col_gap, min_cells, depth + 1))
        return out
    ys, xs = np.where(sub)
    return [{
        "row_range": (r0 + int(ys.min()), r0 + int(ys.max())),
        "col_range": (c0 + int(xs.min()), c0 + int(xs.max())),
        "n_cells": int(sub.sum()),
    }]


def detect_table_regions(df, row_gap=ROW_GAP, col_gap=COL_GAP, min_cells=MIN_CELLS):
    """Propose table bounding boxes for overview / sheet-map / repair.

    Ablation: when USE_XY_CUT is False, skip recursive empty-gap splits and
    return a single region = the sheet's non-empty content bounding box.
    Overview, vision maps, and grow-to-region repair all call this, so one
    flag ablates XY-cut across the whole pipeline.
    """
    mask = build_nonempty_mask(df)
    if not mask.any():
        return []
    if not USE_XY_CUT:
        ys, xs = np.where(mask)
        return [{
            "row_range": (int(ys.min()), int(ys.max())),
            "col_range": (int(xs.min()), int(xs.max())),
            "n_cells": int(mask.sum()),
        }]
    nrows, ncols = mask.shape
    regions = xy_cut(mask, 0, nrows - 1, 0, ncols - 1, row_gap, col_gap, min_cells)
    regions.sort(key=lambda r: (r["row_range"][0], r["col_range"][0]))
    return regions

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
                    f"not shown. rows={r0}-{r1} is still the full span. "
                    f"Peek only if a header or a real new table boundary is ambiguous."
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
    try:
        names = list(xl.sheet_names)
    finally:
        xl.close()
    log.info("Sheets found: %s", names)
    return {
        "inspection": {"sheet_names": names},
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

# ── Cell 6: detection system prompt ───────────────────────────────────────
_DETECT_SYSTEM_PROMPT = """
You are an expert at analyzing the structure of raw Excel spreadsheets.
Your ONLY job is to identify where each distinct table starts and ends,
INCLUDING its exact column boundaries and the FULL header band.

The overview you are given is split into REGION blocks per sheet:

    --- region <i>: rows=<r0>-<r1> cols=<c0>-<c1> (n_cells=<n>) ---
    r<row>: n=<non_empty> span=<col_clusters> | <first_non_empty_text>

Each region is a candidate table's bounding box, isolated by empty-row/empty-column
gaps using a 2D layout scan. Key facts:

- Two tables in the SAME row range but different column ranges appear as SEPARATE
  region blocks. Never merge them; never let one table's cols cross into another's.
- A region is a starting hypothesis. It can contain a title/banner above the
  header band, or (rarely) two tables touching with no empty gap. Peek to confirm.

A "table" is a rectangular block with a HEADER BAND (one or more rows of column
labels stacked vertically) followed by one or more data rows, CONFINED to one
region's column range.

THE HEADER BAND (most important rule):
- The header band is a CONTIGUOUS run of rows at the top of the table whose cells
  are column labels, not data. It can be ONE row, TWO+ stacked rows of leaf
  labels, a top group-label row over a leaf row, or any combination.
- ALL header-band rows go in `header_rows`, in TOP-TO-BOTTOM ORDER.
- A group label is the TOP of the header band. It is NOT a separate "global" row.
- A banner/title row is NOT part of the header band. Put it in `table_title` ONLY.

OTHER NON-DATA ROWS:
- CAPTION / NOTE (free-text sentence, not column-aligned): IGNORE.
- MID-SHEET RE-HEADER: a new leaf header row that reuses labels from the
  primary leaf and CHANGES at least one description/category. It starts a NEW
  table (its own entry). Do not fold it into the previous table as data.

WORKFLOW:
1. Read the overview, region by region.
2. Use peek_region on each candidate header band + a few data rows to confirm:
   how many header rows there are; whether a group label is a MERGED cell;
   whether there are empty spacer columns; where the last data row is.
   A rendered SNAPSHOT accompanies each peek; use it together with the
   `style:` line and cell values (take indices/values from text, not pixels).
3. When confident about every table, call submit_tables EXACTLY ONCE.

All row/column indices are 0-indexed, PER SHEET (not relative to the region).

submit_tables schema (list of table objects, each):
  {
    "sheet": "<sheet name>",
    "table_title": "<human title>",
    "header_rows": [<r_top>, <r_mid>, ..., <r_leaf>],
    "data_start_row": <int>,
    "data_end_row": <int>,
    "header_cols": [<c>, ...],
    "notes": "<which region; why these bounds>"
  }

Rules (all structural; never name-based):
- Be exhaustive — every table, every region.
- header_rows is a LIST. NEVER collapse to one row. NEVER put a banner in it.
- header_cols must be the FULL table width: every column with a real header
  label OR data inside the region. A column of data with a blank header is
  still a column — include it. Later, its name is inferred from its values,
  or it stays col_<index> if the values are not enough. If a column is empty
  across the entire header band AND all data rows, drop it.
- Column names are built afterwards, not by you. A group label is joined to
  the leaf under it with " > " (for example "Power West > Wholesale"). It
  covers its own cell and, if merged, the whole merged rectangle. It does
  not spill into neighboring columns outside that rectangle.
- data_start_row = first data row.
- data_end_row = last row within the region with any non-empty cell inside
  header_cols. Do not extend past a confirmed EMPTY row, past the region's own
  upper bound, or into a mid-sheet re-header.
- If the overview says "... N more rows not shown", peek the remainder before
  finalizing data_end_row.

VISUAL INPUTS (multimodal):
- SHEET MAP per sheet: color-coded thumbnail. Colored boxes R<i> match the
  overview region indices.
- SNAPSHOT is attached to the peek_region tool result itself (not a later
  message). Gutters are absolute 0-indexed labels. Merged blocks have a
  MAGENTA outline. Take every value and every index from the TEXT. Use the
  image only for bold, borders, fills, alignment, and merge spans.
"""

# ── Cell 7: vision layer ──────────────────────────────────────────────────
GUT_L, GUT_T = 36, 18
GRID = (222, 222, 222)
BORDER = (30, 30, 30)
MERGE = (233, 30, 99)
REGION_COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48),
                 (145, 30, 180), (70, 240, 240), (240, 50, 230), (128, 128, 0)]
KIND_COLORS = {1: (70, 70, 70), 2: (70, 110, 200), 3: (0, 0, 0)}
_THEME = ["FFFFFF", "000000", "E7E6E6", "44546A", "4472C4",
          "ED7D31", "A5A5A5", "FFC000", "5B9BD5", "70AD47"]
_FONT_CACHE = {}


def _font(size, bold=False):
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    names = (["DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "arialbd.ttf"] if bold
             else ["DejaVuSans.ttf", "LiberationSans-Regular.ttf", "arial.ttf"])
    font = None
    for n in names:
        try:
            font = ImageFont.truetype(n, size); break
        except OSError:
            continue
    if font is None:
        try:
            import matplotlib.font_manager as fm
            font = ImageFont.truetype(
                fm.findfont("DejaVu Sans:bold" if bold else "DejaVu Sans"), size)
        except Exception:
            try:
                font = ImageFont.load_default(size=size)
            except TypeError:
                font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _hex_rgb(h):
    h = h[-6:]
    return tuple(int(h[k:k + 2], 16) for k in (0, 2, 4))


def _apply_tint(rgb, tint):
    if not tint:
        return rgb
    out = [(c * (1 + tint) if tint < 0 else c + (255 - c) * tint) for c in rgb]
    return tuple(max(0, min(255, int(v))) for v in out)


def _color_to_rgb(color):
    if color is None:
        return None
    try:
        t = color.type
        if t == "rgb" and isinstance(color.rgb, str) and len(color.rgb) >= 6:
            return _hex_rgb(color.rgb)
        if t == "theme":
            idx = int(color.theme)
            if idx < len(_THEME):
                return _apply_tint(_hex_rgb(_THEME[idx]), color.tint or 0)
        if t == "indexed":
            idx = int(color.indexed)
            if idx < 64 and idx < len(COLOR_INDEX):
                return _hex_rgb(COLOR_INDEX[idx])
    except Exception:
        return None
    return None


def _cell_of(ws, r, c):
    return ws._cells.get((r + 1, c + 1))


def _fmt_value(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else f"{v:.6g}"
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, date):
        return v.isoformat()
    return re.sub(r"\s+", " ", str(v)).strip()


def _is_num(v):
    return isinstance(v, (int, float, datetime, date)) and not isinstance(v, bool)


class StyleCache:
    def __init__(self, file_path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.wb = load_workbook(file_path, data_only=True)
        self._sty = {}
        self._merged = {}
        self._widths = {}

    def ws(self, sheet):
        return self.wb[sheet]

    def merged(self, sheet):
        if sheet not in self._merged:
            self._merged[sheet] = [
                (m.min_row - 1, m.min_col - 1, m.max_row - 1, m.max_col - 1)
                for m in self.ws(sheet).merged_cells.ranges]
        return self._merged[sheet]

    def col_widths(self, sheet):
        if sheet in self._widths:
            return self._widths[sheet]
        w = {}
        for key, dim in self.ws(sheet).column_dimensions.items():
            try:
                lo = dim.min or column_index_from_string(key)
                hi = dim.max or lo
                width = 2 if dim.hidden else (dim.width or 9)
            except Exception:
                continue
            for c in range(lo, min(hi, 512) + 1):
                w[c - 1] = width
        self._widths[sheet] = w
        return w

    def style(self, sheet, cell):
        if cell is None:
            return (None, False, None, 0, (False, False, False, False))
        key = (sheet, cell.style_id)
        if key not in self._sty:
            fill = None
            try:
                if cell.fill is not None and cell.fill.fill_type == "solid":
                    fill = _color_to_rgb(cell.fill.fgColor)
                    if fill == (255, 255, 255):
                        fill = None
            except Exception:
                fill = None
            try:
                bold = bool(cell.font and cell.font.b)
            except Exception:
                bold = False
            try:
                al = cell.alignment
                halign = al.horizontal if al else None
                indent = int(al.indent or 0) if al else 0
            except Exception:
                halign, indent = None, 0
            try:
                b = cell.border
                bd = tuple(bool(s is not None and s.style)
                           for s in (b.left, b.top, b.right, b.bottom))
            except Exception:
                bd = (False, False, False, False)
            self._sty[key] = (fill, bold, halign, indent, bd)
        return self._sty[key]


def _lum(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _rng(a, b, p):
    return f"{p}{a}" if a == b else f"{p}{a}-{b}"


def _compress(ints, cap=30):
    if not ints:
        return ""
    ints = sorted(set(ints))
    out, start, prev = [], ints[0], ints[0]
    for i in ints[1:]:
        if i == prev + 1:
            prev = i; continue
        out.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = i
    out.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(out[:cap]) + ("…" if len(out) > cap else "")


def style_summary(sc, sheet, r0, r1, c0, c1):
    ws = sc.ws(sheet)
    merged = [m for m in sc.merged(sheet)
              if not (m[2] < r0 or m[0] > r1 or m[3] < c0 or m[1] > c1)]
    parts = []
    if merged:
        txt = ",".join(f"{_rng(a, b, 'r')}:{_rng(c, d, 'c')}"
                       for a, c, b, d in merged[:25])
        parts.append(f"merged=[{txt}{'…' if len(merged) > 25 else ''}]")
    bold_rows, fill_rows = [], []
    width = c1 - c0 + 1
    for r in range(r0, r1 + 1):
        ne = nb = nf = 0
        for c in range(c0, c1 + 1):
            cell = _cell_of(ws, r, c)
            if cell is None:
                continue
            fill, bold = sc.style(sheet, cell)[:2]
            if fill:
                nf += 1
            if cell.value not in (None, ""):
                ne += 1
                nb += int(bold)
        if ne and nb / ne >= 0.6:
            bold_rows.append(r)
        if nf >= max(2, 0.5 * width):
            fill_rows.append(r)
    if bold_rows:
        parts.append(f"bold_rows=[{_compress(bold_rows)}]")
    if fill_rows:
        parts.append(f"filled_rows=[{_compress(fill_rows)}]")
    return "style: " + ("; ".join(parts) if parts else "plain (no merges/bold/fills)")


def _draw_gutter_labels(d, xs, ys, c0, r0):
    gf = _font(9)
    d.rectangle([0, 0, xs[-1], GUT_T - 1], fill=(240, 240, 240))
    d.rectangle([0, 0, GUT_L - 1, ys[-1]], fill=(240, 240, 240))
    last = -10
    for j in range(len(xs) - 1):
        lab = str(c0 + j)
        w = d.textlength(lab, font=gf)
        x = (xs[j] + xs[j + 1]) / 2 - w / 2
        if x > last + 2:
            d.text((x, 3), lab, fill=(60, 60, 60), font=gf)
            last = x + w
    last = -10
    for i in range(len(ys) - 1):
        lab = str(r0 + i)
        y = (ys[i] + ys[i + 1]) / 2 - 5
        if y > last + 1:
            w = d.textlength(lab, font=gf)
            d.text((GUT_L - 4 - w, y), lab, fill=(60, 60, 60), font=gf)
            last = y + 10


def render_region_png(sc, sheet, r0, r1, c0, c1):
    ws = sc.ws(sheet)
    nr, nc = r1 - r0 + 1, c1 - c0 + 1
    avail_w, avail_h = IMG_MAX_W - GUT_L, IMG_MAX_H - GUT_T
    wmap = sc.col_widths(sheet)
    chars = [min(40, max(3, wmap.get(c, 9))) for c in range(c0, c1 + 1)]
    ppc = min(7.0, avail_w / sum(chars))
    xs = [float(GUT_L)]
    for ch in chars:
        xs.append(xs[-1] + ch * ppc)
    rh = max(4.0, min(24.0, avail_h / nr))
    ys = [GUT_T + i * rh for i in range(nr + 1)]
    W, H = int(round(xs[-1])) + 1, int(round(ys[-1])) + 1
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    fs = int(max(6, min(12, rh - 5)))
    can_text = rh >= 11

    merges = [m for m in sc.merged(sheet)
              if not (m[2] < r0 or m[0] > r1 or m[3] < c0 or m[1] > c1)]
    covered = set()
    for a, c, b, e in merges:
        for r in range(max(a, r0), min(b, r1) + 1):
            for cc in range(max(c, c0), min(e, c1) + 1):
                covered.add((r, cc))

    def draw_content(box, cell, sty):
        x0, y0, x1, y1 = box
        fill, bold, halign, indent, _ = sty
        v = cell.value if cell is not None else None
        s = _fmt_value(v)
        if not s:
            return
        bw = x1 - x0
        if not can_text or bw < 16:
            col = KIND_COLORS[2 if _is_num(v) else (3 if bold else 1)]
            ym = (y0 + y1) / 2
            d.rectangle([x0 + 2, ym - 1, max(x0 + 3, x1 - 2), ym + 1], fill=col)
            return
        max_chars = max(1, int((bw - 4) / (fs * 0.58)))
        if len(s) > max_chars:
            s = s[:max(1, max_chars - 1)] + "…"
        f = _font(fs, bold)
        tw = d.textlength(s, font=f)
        if halign in ("center", "centerContinuous"):
            tx = x0 + (bw - tw) / 2
        elif halign == "right" or (halign is None and _is_num(v)):
            tx = x1 - 2 - tw
        else:
            tx = x0 + 2 + indent * 6
        tcol = (255, 255, 255) if (fill and _lum(fill) < 110) else (0, 0, 0)
        d.text((tx, y0 + (y1 - y0 - fs) / 2 - 1), s, fill=tcol, font=f)

    for i in range(nr):
        for j in range(nc):
            r, c = r0 + i, c0 + j
            if (r, c) in covered:
                continue
            cell = _cell_of(ws, r, c)
            sty = sc.style(sheet, cell)
            x0, x1, y0, y1 = int(xs[j]), int(xs[j + 1]), int(ys[i]), int(ys[i + 1])
            if sty[0]:
                d.rectangle([x0, y0, x1, y1], fill=sty[0])
            d.rectangle([x0, y0, x1, y1], outline=GRID)
            bl, bt, br, bb = sty[4]
            if bl: d.line([(x0, y0), (x0, y1)], fill=BORDER, width=2)
            if bt: d.line([(x0, y0), (x1, y0)], fill=BORDER, width=2)
            if br: d.line([(x1, y0), (x1, y1)], fill=BORDER, width=2)
            if bb: d.line([(x0, y1), (x1, y1)], fill=BORDER, width=2)
            draw_content((x0, y0, x1, y1), cell, sty)

    for a, c, b, e in merges:
        ra, rb = max(a, r0) - r0, min(b, r1) - r0
        ca, cb = max(c, c0) - c0, min(e, c1) - c0
        x0, x1, y0, y1 = int(xs[ca]), int(xs[cb + 1]), int(ys[ra]), int(ys[rb + 1])
        anchor = _cell_of(ws, a, c)
        sty = sc.style(sheet, anchor)
        d.rectangle([x0, y0, x1, y1], fill=sty[0] or (255, 255, 255))
        d.rectangle([x0, y0, x1, y1], outline=MERGE, width=2)
        if a >= r0 and c >= c0:
            draw_content((x0, y0, x1, y1), anchor, sty)

    _draw_gutter_labels(d, xs, ys, c0, r0)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _sheet_blended(sc, sheet, df):
    nrows, ncols = df.shape
    fill = np.full((nrows, ncols, 3), 255, np.uint8)
    kind = np.zeros((nrows, ncols), np.uint8)
    ws = sc.ws(sheet)
    for (r1_, c1_), cell in list(ws._cells.items()):
        r, c = r1_ - 1, c1_ - 1
        if r >= nrows or c >= ncols:
            continue
        sty = sc.style(sheet, cell)
        if sty[0]:
            fill[r, c] = sty[0]
        if _fmt_value(cell.value):
            kind[r, c] = 2 if _is_num(cell.value) else (3 if sty[1] else 1)
    for a, c, b, e in sc.merged(sheet):
        if a < nrows and c < ncols:
            fa = fill[a, c].copy()
            fill[a:min(b, nrows - 1) + 1, c:min(e, ncols - 1) + 1] = fa
    out = fill.astype(np.float32)
    for k, col in KIND_COLORS.items():
        m = kind == k
        out[m] = 0.35 * out[m] + 0.65 * np.array(col, np.float32)
    return out


def _pool(a, fy, fx):
    if fy == 1 and fx == 1:
        return a
    h, w, _ = a.shape
    ph, pw = math.ceil(h / fy), math.ceil(w / fx)
    pad = np.full((ph * fy, pw * fx, 3), 255, np.float32)
    pad[:h, :w] = a
    blk = pad.reshape(ph, fy, pw, fx, 3)
    return 0.4 * blk.mean(axis=(1, 3)) + 0.6 * blk.min(axis=(1, 3))


def _nice_step(px_per_unit, min_px):
    for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000):
        if s * px_per_unit >= min_px:
            return s
    return 10000


def render_sheet_map_png(blended, regions, r_start, r_end):
    nrows_b = r_end - r_start + 1
    ncols = blended.shape[1]
    avail_w, avail_h = GMAP_MAX_W - GUT_L, GMAP_MAX_H - GUT_T
    fy = max(1, math.ceil(nrows_b / (avail_h / 2)))
    fx = max(1, math.ceil(ncols / (avail_w / 2)))
    pooled = _pool(blended[r_start:r_end + 1], fy, fx)
    ph, pw = pooled.shape[:2]
    cw = min(22.0, avail_w / pw)
    ch = min(12.0, avail_h / ph)
    mw, mh = max(1, int(pw * cw)), max(1, int(ph * ch))
    mapimg = Image.fromarray(np.clip(pooled, 0, 255).astype(np.uint8)).resize((mw, mh), Image.NEAREST)
    canvas = Image.new("RGB", (GUT_L + mw + 1, GUT_T + mh + 1), (255, 255, 255))
    canvas.paste(mapimg, (GUT_L, GUT_T))
    d = ImageDraw.Draw(canvas)
    sx, sy = mw / ncols, mh / nrows_b
    gf = _font(9)
    d.rectangle([0, 0, canvas.width, GUT_T - 1], fill=(240, 240, 240))
    d.rectangle([0, 0, GUT_L - 1, canvas.height], fill=(240, 240, 240))
    for c in range(0, ncols, _nice_step(sx, 28)):
        d.text((GUT_L + c * sx + 1, 3), str(c), fill=(60, 60, 60), font=gf)
    for r in range(0, nrows_b, _nice_step(sy, 14)):
        lab = str(r_start + r)
        d.text((GUT_L - 4 - d.textlength(lab, font=gf), GUT_T + r * sy), lab,
               fill=(60, 60, 60), font=gf)
    tf = _font(10, True)
    for k, reg in enumerate(regions):
        a, b = reg["row_range"]; c, e = reg["col_range"]
        if b < r_start or a > r_end:
            continue
        a, b = max(a, r_start) - r_start, min(b, r_end) - r_start
        x0, x1 = GUT_L + c * sx, GUT_L + (e + 1) * sx
        y0, y1 = GUT_T + a * sy, GUT_T + (b + 1) * sy
        col = REGION_COLORS[k % len(REGION_COLORS)]
        d.rectangle([x0, y0, x1, y1], outline=col, width=2)
        tag = f"R{k}"
        tw = d.textlength(tag, font=tf)
        ty = max(GUT_T, y0 - 12)
        d.rectangle([x0, ty, x0 + tw + 4, ty + 12], fill=col)
        d.text((x0 + 2, ty), tag, fill=(255, 255, 255), font=tf)
    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _img_block(png):
    return {"type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def build_first_message(cache, sc, overview):
    content = [{"type": "text", "text": f"WORKBOOK OVERVIEW:\n{overview}"}]
    # Ablation: USE_VISION=False -> overview text only (no color sheet maps).
    if not USE_VISION:
        return HumanMessage(content=content)
    for sheet in cache.sheet_names:
        df = cache.df(sheet)
        if df.empty:
            continue
        regions = detect_table_regions(df)
        if not regions:
            continue
        try:
            blended = _sheet_blended(sc, sheet, df)
            nrows = df.shape[0]
            bands = [(a, min(a + GMAP_BAND_ROWS, nrows) - 1)
                     for a in range(0, nrows, GMAP_BAND_ROWS)][:MAX_GMAP_BANDS]
            for a, b in bands:
                content.append({"type": "text",
                                "text": f'SHEET MAP "{sheet}" rows {a}-{b} of {nrows} '
                                        f'(boxes R<i> = overview regions):'})
                content.append(_img_block(render_sheet_map_png(blended, regions, a, b)))
        except Exception as exc:
            log.warning("Sheet map failed for '%s': %s", sheet, exc)
    return HumanMessage(content=content)


def _render_peek(sc, sheet, r0, r1, c0, c1, img_budget):
    """Style line plus an optional PNG of this exact window.

    Ablation: USE_VISION=False → keep style text, attach no snapshot.
    """
    text = "\n" + style_summary(sc, sheet, r0, r1, c0, c1)
    if not USE_VISION:
        return text + "\n(vision ablation: snapshot disabled; text+style only)", None
    if img_budget["n"] >= MAX_PEEK_IMAGES:
        return text + "\n(snapshot budget exhausted: text only)", None
    try:
        png = render_region_png(sc, sheet, r0, r1, c0, c1)
    except Exception as exc:
        log.warning("Snapshot failed (%s r%d-%d c%d-%d): %s", sheet, r0, r1, c0, c1, exc)
        return text + "\n(snapshot unavailable)", None
    img_budget["n"] += 1
    text += (
        "\nSNAPSHOT is attached to this tool result. Gutters are absolute "
        "0-indexed row and column labels. Magenta outline = merged block. "
        "Read values and indices from the text above. Use the image only to "
        "judge bold, borders, fills, alignment, and which columns a label spans."
    )
    return text, png


def _tool_content(text, png=None):
    content = [{"type": "text", "text": text}]
    if png:
        content.append(_img_block(png))
    return content


def _peek_image_message(png):
    """User-role wrapper for a peek snapshot on OpenAI-compatible APIs.

    OpenAI forbids image blocks on role=tool, so Qwen and OpenAI receive the
    snapshot as a following HumanMessage. Gemini keeps the image on the tool result.
    """
    return HumanMessage(content=[
        {"type": "text", "text": (
            "PEEK SNAPSHOT for the peek_region tool result above. "
            "Gutters are absolute 0-indexed row/col labels. "
            "Magenta outline = merged block. "
            "Take every value and index from the tool text; use the image "
            "only for bold, borders, fills, alignment, and merge spans."
        )},
        _img_block(png),
    ])


def make_image_message(items):
    content = [{"type": "text",
                "text": "HEADER SNAPSHOTS (gutters = absolute 0-indexed row/col). "
                        "Use them to see merges and header styling. Names are "
                        "joined with ' > ' from header_rows, and only inside "
                        "each cell or its merged rectangle."}]
    for it in items:
        content.append({"type": "text", "text": f"snapshot {it['desc']}:"})
        content.append(_img_block(it["png"]))
    return HumanMessage(content=content)


class ImageLedger:
    """Drop old snapshot pixels but keep the tool-call protocol intact."""

    def __init__(self, keep_last):
        self.keep_last = keep_last
        self.entries = []

    def add(self, msg):
        self.entries.append(msg)

    def prune(self):
        old = self.entries[:-self.keep_last] if self.keep_last > 0 else list(self.entries)
        for msg in old:
            blocks = msg.content if isinstance(msg.content, list) else []
            texts = [b.get("text", "") for b in blocks
                     if isinstance(b, dict) and b.get("type") == "text"]
            msg.content = "\n".join(texts) + (
                "\n[snapshot omitted to save tokens; the text above is still valid]"
            )
        self.entries = self.entries[-self.keep_last:] if self.keep_last > 0 else []

# ── Cell 8: detection repair (grow-to-region, merge coverage, prune) ──────
def _as_int_list(v):
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [int(x) for x in v]
    return [int(v)]


def _clamp_and_normalize(cache, tables):
    out = []
    for table in tables or []:
        t = dict(table)
        sheet = t.get("sheet")
        if sheet not in cache.sheet_names:
            out.append(t); continue
        df = cache.df(sheet)
        nrows, ncols = df.shape
        max_r, max_c = nrows - 1, ncols - 1

        hr = sorted({int(r) for r in _as_int_list(t.get("header_rows") or t.get("header_row"))
                     if 0 <= int(r) <= max_r})
        if not hr:
            hr = [0]
        if len(hr) > 1:
            for a, b in zip(hr, hr[1:]):
                if b - a == 2:
                    hr.append(a + 1)
            hr = sorted(set(hr))

        def _clamp(key, default):
            try:
                v = int(t.get(key, default))
            except (TypeError, ValueError):
                v = default
            return max(0, min(v, max_r))

        ds = _clamp("data_start_row", hr[-1] + 1)
        de = _clamp("data_end_row", ds)
        if ds < hr[-1] + 1:
            ds = min(hr[-1] + 1, max_r)
        if de < ds:
            de = ds

        cols = t.get("header_cols")
        if isinstance(cols, list) and cols:
            cols = sorted({int(c) for c in cols if 0 <= int(c) <= max_c})
        else:
            cols = list(range(0, max_c + 1))

        t["header_rows"] = hr
        t.pop("header_row", None)
        t["data_start_row"] = ds
        t["data_end_row"] = de
        t["header_cols"] = cols
        out.append(t)
    return out


def _grow_and_prune_cols(cache, tables, regions_by_sheet, _repair_styles):
    """Grow each table's header_cols to the full containing region footprint,
    then prune only truly-empty columns. A column whose header label is
    anchored inside a merge keeps its coverage even if the anchor sits in a
    different column."""
    out = []
    for table in tables or []:
        t = dict(table)
        sheet = t.get("sheet")
        if sheet not in cache.sheet_names:
            out.append(t); continue
        df = cache.df(sheet)
        ncols = df.shape[1]
        hr = _as_int_list(t.get("header_rows"))
        ds = int(t.get("data_start_row", 0))
        de = int(t.get("data_end_row", ds))
        cols = set(int(c) for c in (t.get("header_cols") or []))

        anchor_row = hr[0] if hr else 0
        best = None
        for reg in regions_by_sheet.get(sheet, []):
            r0, r1 = reg["row_range"]
            if r0 <= anchor_row <= r1:
                if best is None or (r1 - r0) < (best["row_range"][1] - best["row_range"][0]):
                    best = reg
        if best is not None:
            c0, c1 = best["col_range"]
            cols |= set(range(max(0, c0), min(ncols - 1, c1) + 1))
        if not cols:
            cols = set(range(ncols))

        merged_cover = set()
        if cols:
            lo, hi = min(cols), max(cols)
            try:
                for (a, c, b, e) in _repair_styles.merged(sheet):
                    rows_hit = any(a <= r <= b for r in hr) or not (b < ds or a > de)
                    cols_hit = not (e < lo or c > hi)
                    if rows_hit and cols_hit:
                        merged_cover.update(range(max(c, lo), min(e, hi) + 1))
            except Exception:
                pass

        keep = []
        for c in sorted(cols):
            if c >= ncols:
                continue
            occupied = any(_cell_str(df.iat[r, c]) != "" for r in hr if r < len(df))
            if not occupied:
                occupied = any(_cell_str(df.iat[r, c]) != ""
                               for r in range(ds, min(de, len(df) - 1) + 1))
            if occupied or c in merged_cover:
                keep.append(c)
        if keep:
            t["header_cols"] = keep
        old = set(int(c) for c in (table.get("header_cols") or []))
        new = set(t["header_cols"])
        if old != new:
            log.info("[repair] header_cols %s → %s on %r",
                     sorted(old), sorted(new), table.get("table_title"))
        out.append(t)
    return out


def _repair_detection(cache, tables):
    tables = _clamp_and_normalize(cache, tables)
    regions_by_sheet = {s: detect_table_regions(cache.df(s)) for s in cache.sheet_names}
    styles = StyleCache(cache.file_path)
    try:
        tables = _grow_and_prune_cols(cache, tables, regions_by_sheet, styles)
    finally:
        try:
            styles.wb.close()
        except Exception:
            pass
    broken = any((not t.get("header_rows")) or (not t.get("header_cols")) for t in tables)
    return tables, broken


def _force_submit(llm, submit_tables, messages, captured, usages, state, reason):
    log.info("Forcing submit_tables (%s).", reason)
    prompt = messages + [HumanMessage(content=(
        "You must finalize now. Based on everything you inspected, call "
        "submit_tables with your best determination of ALL tables. Do not "
        "request more data."))]
    try:
        forced = llm.bind_tools([submit_tables], tool_choice="any")
        response = forced.invoke(prompt)
    except Exception as exc:
        log.warning("Forced submit failed: %s", exc); return
    usages.append(_extract_usage(response, "detect_tables", state))
    for tc in getattr(response, "tool_calls", None) or []:
        if tc.get("name") == "submit_tables":
            try:
                submit_tables.invoke(tc.get("args", {}) or {})
            except Exception as exc:
                log.warning("Forced submit args invalid: %s", exc)

# ── Cell 9: detect_tables_node ────────────────────────────────────────────
def detect_tables_node(state: AgentState, llm) -> dict:
    log.info("── DETECT TABLES ────────────────────────")
    cache = WorkbookCache(state["file_path"])
    overview = build_overview(cache)
    budget = {"cells": 0}
    captured = {}
    sc = StyleCache(state["file_path"])
    img_budget = {"n": 0}
    ledger = ImageLedger(KEEP_LAST_IMAGE_MSGS)

    @tool
    def peek_region(sheet: str, row_start: int, row_end: int,
                    col_start: int = 0, col_end: int | None = None) -> str:
        """Return cell values for a bounded 0-indexed inclusive region, as
        compact `r<i>: [values]` lines, plus a style summary. A rendered
        snapshot of that same window is attached to this tool result."""
        if sheet not in cache.sheet_names:
            return f"ERROR: unknown sheet '{sheet}'. Available: {cache.sheet_names}"
        df = cache.df(sheet)
        nrows, ncols = df.shape
        if nrows == 0 or ncols == 0:
            return "ERROR: sheet has no cells."
        r0 = max(0, int(row_start)); r1 = min(nrows - 1, int(row_end))
        c0 = max(0, int(col_start))
        c1 = (ncols - 1) if col_end is None else min(ncols - 1, int(col_end))
        if r1 < r0 or c1 < c0:
            return "ERROR: empty range after clamping to sheet bounds."
        r1 = min(r1, r0 + PEEK_MAX_ROWS - 1)
        c1 = min(c1, c0 + PEEK_MAX_COLS - 1)
        cells = (r1 - r0 + 1) * (c1 - c0 + 1)
        if budget["cells"] + cells > MAX_PEEK_CELLS:
            return (f"ERROR: peek budget exceeded ({budget['cells']}/{MAX_PEEK_CELLS}). "
                    "Submit your answer now with submit_tables.")
        budget["cells"] += cells
        text = (f'sheet "{sheet}" rows {r0}-{r1} cols {c0}-{c1}:\n'
                + _format_region(df, r0, r1, c0, c1))
        extra, png = _render_peek(sc, sheet, r0, r1, c0, c1, img_budget)
        return {"text": text + extra, "png": png}

    @tool
    def submit_tables(tables: list[dict]) -> str:
        """Submit the detected layout. Each table: {sheet, table_title,
        header_rows: list[int] TOP-TO-BOTTOM, data_start_row, data_end_row,
        header_cols, notes}."""
        captured["tables"] = tables or []
        return "submitted"

    tools_by_name = {"peek_region": peek_region, "submit_tables": submit_tables}
    llm_tools = llm.bind_tools([peek_region, submit_tables])
    messages = [SystemMessage(content=_DETECT_SYSTEM_PROMPT),
                build_first_message(cache, sc, overview)]
    usages = []

    try:
        for rnd in range(MAX_INSPECT_ROUNDS):
            if rnd == MAX_INSPECT_ROUNDS - 1 or budget["cells"] >= MAX_PEEK_CELLS:
                reason = ("peek budget exhausted" if budget["cells"] >= MAX_PEEK_CELLS
                          else "final round reached")
                _force_submit(llm, submit_tables, messages, captured, usages, state, reason)
                break
            response = llm_tools.invoke(messages)
            usages.append(_extract_usage(response, "detect_tables", state))
            messages.append(response)
            tool_calls = getattr(response, "tool_calls", None) or []
            if not tool_calls:
                messages.append(HumanMessage(content=(
                    "Call submit_tables now if you have identified all tables, "
                    "otherwise peek_region the parts you are unsure about.")))
                continue
            submitted = False
            saw_snapshot = False
            # OpenAI requires assistant(tool_calls) -> all ToolMessages before
            # any other role. Peek images are queued and appended after.
            pending_images = []
            for tc in tool_calls:
                name = tc.get("name"); args = tc.get("args", {}) or {}
                fn = tools_by_name.get(name)
                if fn is None:
                    messages.append(ToolMessage(
                        content=f"ERROR: unknown tool '{name}'.", tool_call_id=tc["id"]))
                    continue
                try:
                    out = fn.invoke(args)
                except Exception as exc:
                    out = f"ERROR calling {name}: {type(exc).__name__}: {exc}"
                if isinstance(out, dict) and "text" in out:
                    if USE_OPENAI_TOOL_PROTOCOL:
                        messages.append(ToolMessage(
                            content=out["text"], tool_call_id=tc["id"]))
                        if out.get("png"):
                            saw_snapshot = True
                            pending_images.append(out["png"])
                    else:
                        msg = ToolMessage(
                            content=_tool_content(out["text"], out.get("png")),
                            tool_call_id=tc["id"],
                        )
                        messages.append(msg)
                        if out.get("png"):
                            saw_snapshot = True
                            ledger.add(msg)
                            ledger.prune()
                else:
                    messages.append(ToolMessage(content=str(out), tool_call_id=tc["id"]))
                if name == "submit_tables" and captured:
                    submitted = True
            if USE_OPENAI_TOOL_PROTOCOL:
                for png in pending_images:
                    img_msg = _peek_image_message(png)
                    messages.append(img_msg)
                    ledger.add(img_msg)
                if pending_images:
                    ledger.prune()
            # A snapshot the model has not yet seen cannot justify a submit
            # issued in the same turn as the peek.
            if saw_snapshot and submitted:
                captured.pop("tables", None)
                submitted = False
                if USE_OPENAI_TOOL_PROTOCOL:
                    messages.append(HumanMessage(content=(
                        "Peek snapshot(s) were provided as user message(s) after "
                        "the tool results. Read those images together with the tool text, "
                        "then call submit_tables. Do not submit in the same turn as a new peek."
                    )))
                else:
                    messages.append(HumanMessage(content=(
                        "A snapshot was attached to the peek you just made. "
                        "Read that image together with its text, then call "
                        "submit_tables. Do not submit in the same turn as a new peek."
                    )))
            if submitted:
                break

        if "tables" not in captured:
            _force_submit(llm, submit_tables, messages, captured, usages, state,
                          "no submission after loop")

        detected, broken = _repair_detection(cache, captured.get("tables") or [])
        if broken:
            log.warning("Incomplete detection; forcing corrective submit.")
            messages.append(HumanMessage(content=(
                "Your previous submission is incomplete. Every table must have a "
                "non-empty `header_rows` list (TOP-TO-BOTTOM) and a non-empty "
                "`header_cols` list with empty spacer columns removed. "
                "Call submit_tables again now.")))
            _force_submit(llm, submit_tables, messages, captured, usages, state,
                          "incomplete detection")
            detected, broken = _repair_detection(cache, captured.get("tables") or detected)
    finally:
        try:
            sc.wb.close()
        except Exception:
            pass

    log.info("Detected %d table(s); %d peek cell(s), %d snapshot(s).",
             len(detected or []), budget["cells"], img_budget["n"])
    return {"detected_tables": detected or [],
            "token_usage": state.get("token_usage", []) + usages}

# ── Cell 10: structural name polish (no inference) ────────────────────────
def _polish_column_names(rows):
    """Collapse consecutive duplicate " > " segments. Leave names otherwise."""
    if not rows or not isinstance(rows, list) or not isinstance(rows[0], dict):
        return rows

    def clean(name):
        parts = [part.strip() for part in str(name).split(" > ") if part.strip()]
        dedup = []
        for part in parts:
            if not dedup or dedup[-1] != part:
                dedup.append(part)
        return " > ".join(dedup) if dedup else str(name)

    mapping = {k: clean(k) for k in rows[0].keys()}
    if len(set(mapping.values())) != len(mapping):
        return rows
    if all(a == b for a, b in mapping.items()):
        return rows
    return [{mapping[k]: v for k, v in r.items()} for r in rows]


def _apply_post_extraction_polish(result):
    if not isinstance(result, dict):
        return result
    return {title: _polish_column_names(rows) if isinstance(rows, list) else rows
            for title, rows in result.items()}

# ── Cell 11: codegen node ─────────────────────────────────────────────────
def _merge_map(file_path):
    out = {}
    sc = None
    try:
        sc = StyleCache(file_path)
        for sheet in sc.wb.sheetnames:
            out[sheet] = [list(m) for m in sc.merged(sheet)]
    except Exception as exc:
        log.warning("Merge map failed: %s", exc)
    finally:
        if sc is not None:
            try:
                sc.wb.close()
            except Exception:
                pass
    return out


def _codegen_header_images(file_path, tables):
    items, seen = [], set()
    try:
        cache = WorkbookCache(file_path)
        sc = StyleCache(file_path)
    except Exception:
        return items
    try:
        return _collect_header_images(cache, sc, tables, items, seen)
    finally:
        try:
            sc.wb.close()
        except Exception:
            pass


def _collect_header_images(cache, sc, tables, items, seen):
    for t in tables or []:
        if len(items) >= CODEGEN_MAX_HEADER_SNAPSHOTS:
            break
        sheet = t.get("sheet")
        if sheet not in cache.sheet_names:
            continue
        hr = _as_int_list(t.get("header_rows"))
        cols = t.get("header_cols") or []
        if not hr or not cols:
            continue
        ds = int(t.get("data_start_row", hr[-1] + 1))
        r0 = max(0, min(hr))
        r1 = min(cache.df(sheet).shape[0] - 1, max(hr[-1], ds))
        c0, c1 = min(cols), max(cols)
        key = (sheet, r0, r1, c0, c1)
        if key in seen:
            continue
        seen.add(key)
        try:
            png = render_region_png(sc, sheet, r0, r1, c0, c1)
        except Exception as exc:
            log.warning("Codegen snapshot failed (%s): %s", sheet, exc); continue
        items.append({"png": png, "desc": f"{sheet} header band r{r0}-{r1} c{c0}-{c1}"})
    return items


def generate_code_node(state: AgentState, llm) -> dict:
    attempt = state.get("attempt", 0) + 1
    log.info("── GENERATE CODE (attempt %d) ───────────", attempt)

    sheet_shapes = {}
    try:
        cache = WorkbookCache(state["file_path"])
        for s in cache.sheet_names:
            sheet_shapes[s] = list(cache.df(s).shape)
    except Exception as exc:
        log.warning("Could not read sheet shapes: %s", exc)

    merges = _merge_map(state["file_path"])

    prompt = f"""
You are an Excel extraction code generator.

TASK:
{state["user_prompt"]}

TARGET OUTPUT FORMAT:
{json.dumps(state["target_schema"], indent=2)}

SHEET SHAPES (nrows, ncols) as pandas reads them — NEVER index outside these:
{json.dumps(sheet_shapes, indent=2)}

MERGED RANGES BY SHEET (sheet → [[r0, c0, r1, c1], ...]; 0-indexed inclusive):
{json.dumps(merges, indent=2)}

DETECTED TABLES:
{json.dumps(state["detected_tables"], indent=2)}

PREVIOUS CODE (if any):
{state.get("generated_code") or "N/A"}

ERRORS (if any):
{json.dumps(state.get("errors", []), indent=2)}

Requirements:
- Return ONLY Python code. No markdown. No explanations.
- Define exactly: def extract_all(file_path: str, merges: dict) -> dict
  * `merges` maps sheet name -> list of [r0, c0, r1, c1] (0-indexed inclusive).
- pandas is already imported as pd. read_sheet(file_path, sheet) is also in scope. Use nothing else.
- Use the table_title as the dict key. Output: {{"Table Title": [{{"col": "val"}}]}}
- Drop rows where ALL values are empty.

READING THE FILE (coordinates must match detection and the snapshots):
- Read every sheet with read_sheet(file_path, sheet). It is already defined.
  It returns a pandas DataFrame, header=None, with the same 0-based indices
  as the overview, the peeks, and the snapshots. Do NOT call pd.read_excel.
- Cell strings are already normalized: a datetime is "YYYY-MM-DD" or
  "YYYY-MM-DD HH:MM:SS"; a number is its full-precision text; text is trimmed.
- NEVER call pd.to_datetime or pd.to_numeric. Keep a date string as given.
  A numeric-looking string may be converted with a manual try/except that
  falls back to the original string. "true"/"false" become booleans.

HEADER NAME ASSEMBLY — this is the ground-truth format. Follow it exactly.
  Output keys look like "Counterparty", "Phy/ > Fin", "Power West > Wholesale".
  The separator is the three characters space, greater-than, space: " > ".
  Each detected table has `header_rows: list[int]`, TOP-TO-BOTTOM.

  For each sheet column index `c` in `header_cols`, in that left-to-right order:
    parts = []
    For each header row r in header_rows (top to bottom):
      a) If (r, c) is inside a MERGED range from `merges`, take the ANCHOR
         value at (range.r0, range.c0). That value covers ONLY that rectangle.
      b) Otherwise take the raw value at (r, c).
      c) Strip whitespace. Skip blanks. Do NOT copy a label into a column
         outside its own cell or its merged rectangle. Do NOT call .ffill().
      d) If this part equals the previous part, skip it
         ("Copper > Copper > X" becomes "Copper > X").
    name = " > ".join(parts)

  If `name` is empty, the key is exactly "col_<c>" where <c> is the 0-based
  SHEET column index (column 0 is "col_0", column 1 is "col_1"). Do not invent
  a word such as Date, Category, or Column. A later step reads the column's
  values and replaces col_<c> when it can. If it cannot, col_<c> stays.

  After every column has a name, make them unique without reordering:
    Keep the first occurrence. For each later column with the same name,
    set its key to "<name> > col_<c>" using that column's 0-based sheet index.
    Never emit pandas suffixes name.1 or name.2, and never emit "name (2)".

  Do not drop a header_cols entry. Do not reorder keys.

DATA VALUES:
  Slice rows data_start_row..data_end_row using `header_cols`.
  For each cell (r, c):
    - If (r, c) lies inside a merged range, use the anchor value at
      (range.r0, range.c0). That value applies only inside its rectangle.
    - If empty after strip -> None.
    - Else if the stripped string is "true" or "false" -> True or False.
    - Else if the stripped string parses as a number -> int or float,
      preserving full precision (0.474800000000002 stays that number).
    - Else -> the stripped string, UNCHANGED. "2002-03-01" stays
      "2002-03-01". "01-NOV-2001" stays "01-NOV-2001".

BOUNDS: clamp every row/col index to raw.shape before iloc/iat.
No file writes. No network calls. Deterministic.
"""

    content = [{"type": "text", "text": prompt}]
    # Ablation: USE_VISION=False -> codegen prompt only (no header-band images).
    if USE_VISION:
        try:
            for item in _codegen_header_images(state["file_path"], state.get("detected_tables") or []):
                content.append({"type": "text", "text": (
                    f"HEADER SNAPSHOT {item['desc']}. Gutters are 0-indexed. "
                    "Use the image for merges and styling. Column names still follow "
                    "the header-assembly rules in this prompt.")})
                content.append(_img_block(item["png"]))
        except Exception as exc:
            log.warning("Codegen snapshots skipped: %s", exc)
    raw, usage = invoke_and_track(llm, [HumanMessage(content=content)], "generate_code", state)
    if isinstance(raw, list):
        raw = " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in raw)
    code = clean_code(str(raw))
    log.info("Generated %d lines of code.", code.count("\n") + 1)
    return {"generated_code": code, "attempt": attempt,
            "token_usage": state.get("token_usage", []) + [usage]}

# ── Cell 12: execute, infer (LLM-only), validate, retry ───────────────────
_BLOCKED_MODULES = {"os", "sys", "subprocess", "shutil", "socket", "importlib", "builtins"}
EXEC_TIMEOUT_SECONDS = 120


def _timeout_handler(signum, frame):
    raise TimeoutError("Code execution exceeded timeout.")


def _json_safe(value):
    # With dtype=str reads upstream, dates/NaT cannot occur. If they somehow do
    # (e.g. the codegen used pd.to_datetime), do NOT reformat them — return
    # str(value) so the caller sees exactly what was produced. NaT -> None.
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (pd.Timestamp, datetime, date)):
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        fv = float(value)
        if math.isnan(fv):
            return None
        return int(fv) if fv.is_integer() else fv
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, str):
        s = value.strip()
        if s in ("nan", "NaN", "NaT"):
            return None
        return s
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


_EXC_NAMES = (
    "Exception", "BaseException", "ValueError", "TypeError", "KeyError",
    "IndexError", "AttributeError", "StopIteration", "ZeroDivisionError",
    "RuntimeError", "ArithmeticError", "LookupError", "AssertionError",
    "NotImplementedError", "NameError", "TimeoutError", "RecursionError",
)


def _build_builtins() -> dict:
    b = {
        "print": print, "len": len, "range": range, "enumerate": enumerate,
        "zip": zip, "str": str, "int": int, "float": float, "list": list,
        "dict": dict, "set": set, "tuple": tuple, "bool": bool,
        "isinstance": isinstance, "issubclass": issubclass, "type": type,
        "hasattr": hasattr, "getattr": getattr, "setattr": setattr,
        "max": max, "min": min, "sum": sum, "abs": abs, "round": round,
        "any": any, "all": all, "sorted": sorted, "reversed": reversed,
        "map": map, "filter": filter, "iter": iter, "next": next,
        "repr": repr, "format": format, "pow": pow, "divmod": divmod,
        "id": id, "hash": hash, "callable": callable,
        "__import__": __import__,
    }
    for name in _EXC_NAMES:
        if isinstance(__builtins__, dict):
            b[name] = __builtins__.get(name)
        else:
            b[name] = getattr(__builtins__, name, None)
    return b



# -- Deterministic extractor (codegen ablation) -----------------------------
def _find_merge_anchor(merges, r, c):
    """If (r, c) is inside a merge [r0,c0,r1,c1], return (r0, c0); else None."""
    for m in merges or []:
        if len(m) < 4:
            continue
        r0, c0, r1, c1 = int(m[0]), int(m[1]), int(m[2]), int(m[3])
        if r0 <= r <= r1 and c0 <= c <= c1:
            return r0, c0
    return None


def _raw_cell(df, r, c, merges):
    """Display-string at (r, c), or merge-anchor value if (r, c) is covered."""
    nrows, ncols = df.shape
    if r < 0 or c < 0 or r >= nrows or c >= ncols:
        return ""
    anchor = _find_merge_anchor(merges, r, c)
    if anchor is not None:
        ar, ac = anchor
        if 0 <= ar < nrows and 0 <= ac < ncols:
            return _cell_str(df.iat[ar, ac])
    return _cell_str(df.iat[r, c])


def _parse_extracted_value(raw: str):
    """Match codegen DATA VALUES rules on WorkbookCache display strings."""
    if raw is None:
        return None
    s = str(raw).strip()
    if s == "":
        return None
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        if re.fullmatch(r"[+-]?\d+", s):
            return int(s)
        if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?", s) or re.fullmatch(
            r"[+-]?\d+[eE][+-]?\d+", s
        ):
            return float(s)
    except (TypeError, ValueError):
        pass
    return s


def _build_header_names(df, header_rows, header_cols, merges):
    """Assemble column keys from header_rows x header_cols (no ffill)."""
    names = []
    for c in header_cols:
        parts = []
        for r in header_rows:
            part = _raw_cell(df, r, c, merges)
            if not part:
                continue
            if parts and parts[-1] == part:
                continue
            parts.append(part)
        name = " > ".join(parts) if parts else f"col_{c}"
        names.append(name)

    seen = {}
    unique = []
    for name, c in zip(names, header_cols):
        if name not in seen:
            seen[name] = 0
            unique.append(name)
        else:
            unique.append(f"{name} > col_{c}")
        seen[name] = seen.get(name, 0) + 1
    return unique


def deterministic_extract_all(file_path, tables, merges=None):
    """Extract tables using only detection params — no LLM-generated code.

    Parameters mirror what codegen receives: detected table bounds + merge map.
    Returns {table_title: [row_dict, ...]} in the same shape as execute_code.
    """
    cache = WorkbookCache(file_path)
    merges = merges or {}
    result = {}
    title_counts = {}

    for table in tables or []:
        sheet = table.get("sheet")
        if sheet not in cache.sheet_names:
            continue
        df = cache.df(sheet)
        if df.empty:
            continue
        nrows, ncols = df.shape
        hr = [int(r) for r in _as_int_list(table.get("header_rows"))]
        cols = [int(c) for c in (table.get("header_cols") or [])]
        if not hr or not cols:
            continue
        hr = [r for r in hr if 0 <= r < nrows]
        cols = [c for c in cols if 0 <= c < ncols]
        if not hr or not cols:
            continue

        ds = int(table.get("data_start_row", hr[-1] + 1))
        de = int(table.get("data_end_row", ds))
        ds = max(0, min(ds, nrows - 1))
        de = max(ds, min(de, nrows - 1))

        sheet_merges = merges.get(sheet) or []
        keys = _build_header_names(df, hr, cols, sheet_merges)

        rows = []
        for r in range(ds, de + 1):
            obj = {}
            all_empty = True
            for key, c in zip(keys, cols):
                val = _parse_extracted_value(_raw_cell(df, r, c, sheet_merges))
                obj[key] = val
                if val is not None:
                    all_empty = False
            if not all_empty:
                rows.append(obj)

        title = str(table.get("table_title") or sheet or "Table").strip() or "Table"
        n = title_counts.get(title, 0) + 1
        title_counts[title] = n
        key_title = title if n == 1 else f"{title} ({n})"
        result[key_title] = rows

    return result


def deterministic_extract_node(state: AgentState) -> dict:
    """Ablation node: detection params -> structured JSON (skips codegen/exec)."""
    log.info("── DETERMINISTIC EXTRACT (no codegen) ───")
    tables = state.get("detected_tables") or []
    attempt = state.get("attempt", 0) + 1
    try:
        merges = _merge_map(state["file_path"])
        result = deterministic_extract_all(state["file_path"], tables, merges)
        result = _apply_post_extraction_polish(result)
        log.info(
            "Deterministic extract returned %d table(s): %s",
            len(result),
            list(result.keys()),
        )
        return {
            "result": result,
            "errors": [],
            "attempt": attempt,
            "generated_code": "# deterministic_extract_all (USE_CODEGEN=False)",
        }
    except Exception as exc:
        msg = f"Deterministic extract error: {type(exc).__name__}: {exc}"
        log.warning(msg)
        return {
            "result": None,
            "errors": [msg],
            "attempt": attempt,
            "generated_code": "# deterministic_extract_all (failed)",
        }



def execute_code_node(state: AgentState) -> dict:
    log.info("── EXECUTE CODE ─────────────────────────")
    code = state["generated_code"]
    for bad in _BLOCKED_MODULES:
        if re.search(rf"\b(import\s+{bad}|from\s+{bad}\s+import)\b", code):
            msg = f"Safety violation: use of blocked module '{bad}' detected."
            log.warning(msg)
            return {"result": None, "errors": [msg]}

    def read_sheet(file_path, sheet_name):
        """Value grid. Same coordinates the detector indexed."""
        return WorkbookCache(file_path).df(sheet_name)

    namespace = {"pd": pd, "read_sheet": read_sheet, "__builtins__": _build_builtins()}
    try:
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(EXEC_TIMEOUT_SECONDS)
    except (AttributeError, OSError, ValueError):
        pass

    merges = _merge_map(state["file_path"])
    try:
        exec(code, namespace)  # noqa: S102
        fn = namespace.get("extract_all")
        if fn is None:
            raise NameError("extract_all() function not defined in generated code.")
        try:
            sig = inspect.signature(fn)
            n_pos = len([p for p in sig.parameters.values()
                         if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
        except (TypeError, ValueError):
            n_pos = 2
        if n_pos >= 2:
            result = _json_safe(fn(state["file_path"], merges))
        else:
            result = _json_safe(fn(state["file_path"]))
        result = _apply_post_extraction_polish(result)
        log.info("Execution succeeded. Tables returned: %s",
                 list(result.keys()) if isinstance(result, dict) else result)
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


# --- LLM-only header inference ----------------------------------------------
_INFER_SYSTEM_PROMPT = """
You are an expert at reading spreadsheets.

You are given tables extracted from an Excel workbook. Some columns had no
header in the sheet, so their key is a placeholder "col_<n>" where <n> is the
0-based sheet column index. Name each of those columns from ITS OWN VALUES.

STRICT RULES:
- Infer a name when the values make the column's role clear to a careful reader:
    * dates or timestamps                         -> "Date"
    * a repeated set of row categories
      (Peak / Off-Peak / TOTAL, names of months)  -> "Category"
    * money, with neighboring price/total headers -> "Amount" or "Price"
    * percentages                                 -> "Percentage"
    * emails / URLs                               -> "Email" / "URL"
- Use the neighboring real headers and the table title only as context for
  which of those roles fits. The decision still has to be supported by the
  values in the placeholder column.
- Return null when the values do not support a name: a column of "x" marks,
  a bare integer with no role, free text, or mixed unexplained tokens.
  Null keeps the key as col_<n>. Do not guess. Do not emit "Column".
- NEVER use a string that appears as a value in that column as the header
  ("2002-03-01", "Peak", "x" are values, not names).
- NEVER rename a column that already has a real header.
- NEVER emit a name that duplicates another column's header in the same table.
- NEVER emit "NaT", "NaN", "None", "Column", or an empty token.
- Same language as the existing headers. 1-4 words, Title Case.

Return ONLY a JSON object:
  {"<table_title>": {"<placeholder_key>": "<inferred name>" or null, ...}}
Use the exact table_title and placeholder_key strings you were given.
"""


def _usable_header(name) -> bool:
    """True if `name` is a real header; False if empty or a `col_<i>` placeholder.
    This is a placeholder check, not inference."""
    if not name or not str(name).strip():
        return False
    return not re.fullmatch(r"col_?\d+", str(name).strip(), re.I)


def _column_samples(df, table, key_position, max_rows=INFER_MAX_SAMPLES_PER_COL):
    hr = _as_int_list(table.get("header_rows"))
    ds = int(table.get("data_start_row", 0))
    de = int(table.get("data_end_row", ds))
    cols = list(table.get("header_cols") or [])
    if key_position >= len(cols):
        return []
    c = cols[key_position]
    if c >= df.shape[1]:
        return []
    out = []
    for r in range(ds, min(de, df.shape[0] - 1) + 1):
        if len(out) >= max_rows:
            break
        v = _cell_str(df.iat[r, c])
        if v != "":
            out.append(v)
    return out


def _neighbor_headers(keys, i, window=2):
    left, right = [], []
    for j in range(i - 1, -1, -1):
        if _usable_header(keys[j]):
            left.append(keys[j])
            if len(left) >= window:
                break
    for j in range(i + 1, len(keys)):
        if _usable_header(keys[j]):
            right.append(keys[j])
            if len(right) >= window:
                break
    return list(reversed(left)), right


def _build_infer_payload(cache, tables, result):
    payload = []
    for title, rows in result.items():
        if not isinstance(rows, list) or not rows:
            continue
        t = next((x for x in tables if str(x.get("table_title") or "").strip() == title), None)
        if t is None:
            continue
        sheet = t.get("sheet")
        if sheet not in cache.sheet_names:
            continue
        df = cache.df(sheet)
        keys = list(rows[0].keys())
        missing = []
        for i, k in enumerate(keys):
            if _usable_header(k):
                continue
            left, right = _neighbor_headers(keys, i)
            missing.append({
                "placeholder_key": k,
                "position": i,
                "samples": _column_samples(df, t, i),
                "neighbors_left": left,
                "neighbors_right": right,
            })
        if not missing:
            continue
        payload.append({
            "table_title": title,
            "sheet": sheet,
            "table_title_from_detection": t.get("table_title"),
            "all_headers": [k for k in keys if _usable_header(k)],
            "missing": missing,
        })
    return payload


def infer_headers_node(state: AgentState, llm) -> dict:
    log.info("── INFER HEADERS (LLM-only) ─────────────")
    result = state.get("result")
    tables = state.get("detected_tables") or []
    if not isinstance(result, dict) or not result or not tables:
        return {"result": result}

    try:
        cache = WorkbookCache(state["file_path"])
    except Exception as exc:
        log.warning("infer_headers: cannot open workbook (%s); skipping.", exc)
        return {"result": result}

    payload = _build_infer_payload(cache, tables, result)
    if not payload:
        log.info("infer_headers: no missing-header columns; skipping.")
        return {"result": result}

    payload = payload[:INFER_MAX_TABLES]
    user = ("Here are the tables with missing-header columns.\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2))
    messages = [SystemMessage(content=_INFER_SYSTEM_PROMPT),
                HumanMessage(content=user)]

    decisions = {}
    response = None
    try:
        response = llm.invoke(messages)
        text = response.content if isinstance(response.content, str) else ""
        if isinstance(response.content, list):
            text = "\n".join(
                b.get("text", "") if isinstance(b, dict) else getattr(b, "text", str(b))
                for b in response.content
            )
        text = re.sub(r"```(?:json)?", "", text).strip()
        start, end = text.find("{"), text.rfind("}")
        decisions = json.loads(text[start:end + 1]) if start >= 0 and end > start else {}
    except Exception as exc:
        log.warning("infer_headers: LLM call failed (%s); placeholders kept.", exc)
        decisions = {}

    usage = _extract_usage(response, "infer_headers", state)

    for title, rows in result.items():
        if not isinstance(rows, list) or not rows:
            continue
        per_table = decisions.get(title) or {}
        existing = set(rows[0].keys())
        for old_key, new_name in list(per_table.items()):
            if old_key not in existing:
                continue
            if not isinstance(new_name, str) or not new_name.strip():
                continue
            new_name = " ".join(new_name.strip().split())
            if not _usable_header(new_name) or new_name.lower() == "column":
                continue
            samples = {str(r.get(old_key)).strip() for r in rows
                       if r.get(old_key) not in (None, "")}
            if new_name in samples or new_name in existing:
                # A value, or a name already used, is not a header. Keep col_<n>.
                continue
            renamed = []
            for r in rows:
                renamed.append({(new_name if k == old_key else k): v for k, v in r.items()})
            rows[:] = renamed
            existing.discard(old_key)
            existing.add(new_name)

    return {
        "result": result,
        "token_usage": state.get("token_usage", []) + [usage],
    }


def validate_output(result, schema):
    errors = []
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
            errors.append(f"Table '{title}': value must be a list."); continue
        if len(rows) < min_rows:
            errors.append(f"Table '{title}': expected ≥{min_rows} row(s), got {len(rows)}.")
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or not row:
                errors.append(f"Table '{title}', row {i}: must be a non-empty dict.")
                continue
            for key in required_keys:
                if key not in row:
                    errors.append(f"Table '{title}', row {i}: missing required key '{key}'.")
    return len(errors) == 0, errors


def validate_node(state: AgentState) -> dict:
    log.info("── VALIDATE ─────────────────────────────")
    ok, errors = validate_output(state["result"], state["target_schema"])
    log.info("Validation %s.", "PASSED" if ok else f"FAILED: {errors}")
    return {"success": ok, "errors": errors}


MAX_ATTEMPTS = 5


def should_retry(state: AgentState) -> str:
    if state["success"]:
        return "end"
    # Deterministic path has nothing to regenerate — stop after one pass.
    if not USE_CODEGEN:
        return "end"
    if state["attempt"] >= MAX_ATTEMPTS:
        log.warning("✗ Max attempts reached.")
        return "end"
    return "generate_code"

# ── Cell 13: graph + run_agent ────────────────────────────────────────────
def _route_after_detect(state: AgentState) -> str:
    """Ablation switch: codegen path vs deterministic extractor."""
    return "generate_code" if USE_CODEGEN else "deterministic_extract"


def build_graph(llm):
    graph = StateGraph(AgentState)
    graph.add_node("inspect", inspect_node)
    graph.add_node("detect_tables", lambda s: detect_tables_node(s, llm))
    graph.add_node("generate_code", lambda s: generate_code_node(s, llm))
    graph.add_node("execute_code", execute_code_node)
    graph.add_node("deterministic_extract", deterministic_extract_node)
    graph.add_node("infer_headers", lambda s: infer_headers_node(s, llm))
    graph.add_node("validate", validate_node)

    graph.set_entry_point("inspect")
    graph.add_edge("inspect", "detect_tables")
    graph.add_conditional_edges(
        "detect_tables",
        _route_after_detect,
        {
            "generate_code": "generate_code",
            "deterministic_extract": "deterministic_extract",
        },
    )
    graph.add_edge("generate_code", "execute_code")
    graph.add_edge("execute_code", "infer_headers")
    graph.add_edge("deterministic_extract", "infer_headers")
    graph.add_edge("infer_headers", "validate")
    graph.add_conditional_edges("validate", should_retry,
                                {"generate_code": "generate_code", "end": END})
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


# Published Gemini runs for these configs were routed through OpenRouter.
# AM, MM, XY_AM, and XY_MM stayed on the Google GenAI API.
_GEMINI_OPENROUTER_CONFIGS = {"DET", "XY_DET", "MMCG", "XY_MMCG"}
_AGENT_CONFIGS = (
    "DET", "AM", "MM", "MMCG", "XY_DET", "XY_AM", "XY_MM", "XY_MMCG",
)
ACTIVE_METHOD = "XY_MMCG"
ACTIVE_BACKBONE = "gemini"
ACTIVE_CONFIG = "XY_MMCG"


def parse_method(method):
    """Split an evaluation method name into backbone, config, and switches.

    QWEN_XY_MMCG -> qwen, XY_MMCG. Bare XY_MMCG -> gemini. OPENAI -> openai AM.
    """
    raw = (method or "").strip()
    upper = raw.upper()
    if upper in ("MD", "PYXL", "QWEN_MD", "QWEN_PYXL", "OPENAI_MD", "OPENAI_PYXL"):
        raise ValueError(
            f"{raw} is a baseline. Run baseline_md.py or baseline_pyxl.py."
        )
    if upper.startswith("QWEN_"):
        backbone, cfg = "qwen", upper[5:]
    elif upper == "QWEN":
        backbone, cfg = "qwen", "AM"
    elif upper.startswith("OPENAI_"):
        backbone, cfg = "openai", upper[7:]
    elif upper == "OPENAI":
        backbone, cfg = "openai", "AM"
    else:
        backbone, cfg = "gemini", upper
    if cfg not in _AGENT_CONFIGS:
        raise ValueError(
            f"Unknown method {raw!r}. Use a name such as QWEN_XY_MMCG, OPENAI_MM, or XY_DET."
        )
    use_xy = cfg.startswith("XY_")
    variant = cfg[3:] if use_xy else cfg
    flags = {
        "use_xy_cut": use_xy,
        "use_codegen": variant in ("AM", "MMCG"),
        "use_vision": variant in ("MM", "MMCG"),
    }
    if backbone == "gemini":
        canonical = cfg
    elif backbone == "qwen":
        canonical = f"QWEN_{cfg}"
    else:
        canonical = "OPENAI" if cfg == "AM" else f"OPENAI_{cfg}"
    return backbone, cfg, flags, canonical


def configure_method(method):
    """Apply the backbone and ablation switches for one evaluation method name."""
    global PROVIDER, USE_OPENAI_TOOL_PROTOCOL
    global USE_XY_CUT, USE_VISION, USE_CODEGEN
    global GEMINI_MODEL, GEMINI_BASE_URL, GEMINI_API_KEY
    global ACTIVE_METHOD, ACTIVE_BACKBONE, ACTIVE_CONFIG

    backbone, cfg, flags, canonical = parse_method(method)
    PROVIDER = backbone
    USE_OPENAI_TOOL_PROTOCOL = backbone in ("qwen", "openai")
    USE_XY_CUT = flags["use_xy_cut"]
    USE_VISION = flags["use_vision"]
    USE_CODEGEN = flags["use_codegen"]
    ACTIVE_METHOD = canonical
    ACTIVE_BACKBONE = backbone
    ACTIVE_CONFIG = cfg

    GEMINI_MODEL = "gemini-3.1-flash-lite"
    GEMINI_BASE_URL = None
    GEMINI_API_KEY = None
    if backbone == "gemini" and cfg in _GEMINI_OPENROUTER_CONFIGS:
        key = config.QWEN_API_KEY or os.environ.get("OPENROUTER_API_KEY")
        GEMINI_MODEL = config.OPENROUTER_GEMINI_MODEL
        GEMINI_API_KEY = key
        GEMINI_BASE_URL = config.QWEN_BASE_URL
    return canonical


def _openrouter_key():
    return config.QWEN_API_KEY or os.environ.get("OPENROUTER_API_KEY")


def _build_llm():
    if PROVIDER == "qwen":
        key = _openrouter_key()
        if not key:
            raise RuntimeError(
                "Set QWEN_API_KEY or OPENROUTER_API_KEY before running a Qwen method."
            )
        return init_chat_model(
            model=config.QWEN_MODEL,
            model_provider="openai",
            temperature=0,
            api_key=key,
            base_url=config.QWEN_BASE_URL,
        )
    if PROVIDER == "openai":
        key = _openrouter_key()
        if not key:
            raise RuntimeError(
                "Set QWEN_API_KEY or OPENROUTER_API_KEY before running an OpenAI method."
            )
        return init_chat_model(
            model=config.OPENROUTER_OPENAI_MODEL,
            model_provider="openai",
            temperature=0,
            api_key=key,
            base_url=config.QWEN_BASE_URL,
        )
    if GEMINI_BASE_URL:
        if not GEMINI_API_KEY:
            raise RuntimeError(
                "Set QWEN_API_KEY or OPENROUTER_API_KEY before routing Gemini through OpenRouter."
            )
        return init_chat_model(
            model=GEMINI_MODEL,
            model_provider="openai",
            temperature=0,
            api_key=GEMINI_API_KEY,
            base_url=GEMINI_BASE_URL,
        )
    google_key = os.environ.get("GOOGLE_API_KEY") or API_KEY
    if not google_key:
        raise RuntimeError(
            "Set GOOGLE_API_KEY before running a Gemini method that uses the Google API."
        )
    return init_chat_model(
        model=GEMINI_MODEL,
        model_provider="google_genai",
        temperature=0,
        google_api_key=google_key,
    )


def run_agent(file_path, user_prompt="Extract all tables as JSON objects keyed by table title.",
              target_schema=None):
    print(
        f" TESTING SETUP : backbone={PROVIDER}, method={ACTIVE_METHOD}, "
        f"XY: {USE_XY_CUT}, Adaptive Model: {USE_CODEGEN}, Multimodal: {USE_VISION}"
    )
    if target_schema is None:
        target_schema = {"format": {"Table Title": [{"key": "value"}]},
                         "min_tables": 1, "min_rows_per_table": 1}
    llm = _build_llm()
    state = build_graph(llm).invoke({
        "file_path": file_path, "user_prompt": user_prompt,
        "target_schema": target_schema, "inspection": None,
        "detected_tables": None,
        "generated_code": None, "result": None, "errors": [],
        "attempt": 0, "success": False, "token_usage": [],
    })
    # Public payload: extracted tables + TableSense-style A1 regions.
    state["ablation"] = {
        "use_xy_cut": bool(USE_XY_CUT),
        "use_vision": bool(USE_VISION),
        "use_codegen": bool(USE_CODEGEN),
        "provider": PROVIDER,
        "method": ACTIVE_METHOD,
        "model": (
            config.QWEN_MODEL if PROVIDER == "qwen"
            else config.OPENROUTER_OPENAI_MODEL if PROVIDER == "openai"
            else GEMINI_MODEL
        ),
    }
    state["output"] = {
        "tables": state.get("result"),
        "table_regions": _tables_to_a1_regions(state.get("detected_tables")),
        "ablation": state["ablation"],
    }
    return state


def _result_dir(method):
    from harness.utils.config import resolve_result_dir
    return resolve_result_dir(method)


def _already_done(out_dir, workbook):
    """True when this workbook already has a saved response.

    A few older runs stored apostrophes in the folder name as underscores.
    """
    stem = Path(workbook).stem
    for name in (stem, stem.replace("'", "_")):
        folder = out_dir / name
        if folder.is_dir() and any(folder.glob("*.json")):
            return True
    return False


def _save_response(workbook, response, out_dir, prefix):
    from harness.metrics.tableEvaluation import TableResultAdapter

    filename = Path(workbook).name
    if not filename.endswith(".xlsx"):
        filename = f"{Path(workbook).stem}.xlsx"
    json_data = (response.get("output") or {}).get("tables")
    if json_data is None:
        json_data = {}
    if isinstance(json_data, dict) and "format" in json_data:
        json_data = json_data["format"]
    if not isinstance(json_data, dict):
        json_data = {}
    regions = (response.get("output") or {}).get("table_regions") or []
    usage = response.get("token_usage") or []
    TableResultAdapter(
        filename, json_data, regions, usage, prefix, save_root=out_dir
    )()


def _run_benchmark(method, files, rerun, batch_size, pause_seconds):
    import time
    from harness.utils.benchFiles import record_failure
    from harness.utils.config import RESULTS_DIR

    out_dir = _result_dir(method)
    out_dir.mkdir(parents=True, exist_ok=True)
    failures_path = RESULTS_DIR / "failures" / f"{method}_failures.jsonl"
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    pending = []
    skipped = 0
    for path in files:
        if not rerun and _already_done(out_dir, path):
            skipped += 1
            continue
        pending.append(path)
    print(
        f"{method}: {len(pending)} to run, {skipped} already in {out_dir}"
    )
    failed = []
    for i in range(0, len(pending), batch_size):
        batch = pending[i:i + batch_size]
        print(f"\n--- batch {i // batch_size + 1} ({len(batch)} files) ---")
        for file_path in batch:
            print(f"Processing : {file_path.name}")
            try:
                response = run_agent(str(file_path))
                _save_response(file_path, response, out_dir, method)
            except Exception as exc:
                print(f"Failed on {file_path.name}: {type(exc).__name__}: {exc}")
                record_failure(failures_path, file_path, exc)
                failed.append(file_path.name)
        if i + batch_size < len(pending) and pause_seconds:
            print(f"Pausing {pause_seconds}s to avoid rate limits...")
            time.sleep(pause_seconds)
    print(
        f"Done: {len(pending) - len(failed)} succeeded, {len(failed)} failed, "
        f"{skipped} skipped."
    )
    if failed:
        print(f"Failed files logged to {failures_path}")


def main(argv=None):
    import argparse
    from harness.utils.benchFiles import ground_truth_benchmark_files

    parser = argparse.ArgumentParser(
        description="Run the extraction agent for one evaluation method name."
    )
    parser.add_argument(
        "--method",
        required=True,
        help="Evaluation method name, for example QWEN_XY_MMCG, OPENAI_MM, or XY_DET.",
    )
    parser.add_argument("--file", help="Run one workbook instead of the 200-file benchmark.")
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Extract workbooks that already have a saved result.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--pause-seconds", type=int, default=100)
    args = parser.parse_args(argv)

    method = configure_method(args.method)
    print(
        f"Method {method}: backbone={ACTIVE_BACKBONE}, config={ACTIVE_CONFIG}, "
        f"XY_CUT={USE_XY_CUT}, VISION={USE_VISION}, CODEGEN={USE_CODEGEN}"
    )
    if args.file:
        workbook = Path(args.file)
        if not workbook.is_file():
            raise FileNotFoundError(workbook)
        response = run_agent(str(workbook))
        out_dir = _result_dir(method)
        _save_response(workbook, response, out_dir, method)
        print(json.dumps(response["output"], indent=2, ensure_ascii=False))
        return
    files = ground_truth_benchmark_files()
    _run_benchmark(method, files, args.rerun, args.batch_size, args.pause_seconds)


if __name__ == "__main__":
    main()
