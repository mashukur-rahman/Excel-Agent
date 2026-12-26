# Ground-Truth Extraction Prompt (for DeepSeek or any LLM)

Paste everything below the line into the model, then append the sheet dump of one
workbook. The model must reply with JSON only.

---

You are a meticulous data-extraction expert. You are given a raw dump of every
non-empty cell of an Excel workbook. Your job is to identify **every real table**
in it and output them as structured JSON. This JSON is used as **ground truth** to
benchmark an automated extractor, so it must be exact — a wrong header name or a
missing row corrupts the benchmark.

## INPUT FORMAT

The dump is organised per sheet:

```
=== SHEET: <sheet name> shape=(<nrows>, <ncols>) ===
MERGED: A1:Y1, D16:E16          # merged ranges, if any
r0: 0:'2002-02-04 00:00:00'
r1: 1:'x' 2:'x' 3:'x'
r2: 1:1 2:2 3:3
r3: 0:'LOAD (Incl,RGC,CFE)' 1:590 2:574
...
```

- `r<i>` is the 0-indexed row; `<j>:<value>` is the 0-indexed column and its value.
- Columns not listed on a row are **empty** in that row.
- Rows not listed are **entirely empty**.
- Values are shown Python-style: `'text'` for strings, bare numbers for numerics,
  `datetime.datetime(...)` / `Timestamp(...)` for dates.

## OUTPUT FORMAT (exact)

```json
{
  "Table Title": [
    { "Column A": value, "Group > Leaf": value },
    { "Column A": value, "Group > Leaf": value }
  ],
  "Another Table Title": [
    { "...": "..." }
  ]
}
```

- Top level: an object mapping **table title → array of row objects**.
- Each row object maps **column name → cell value**.
- Every row object of a given table must have the **exact same keys in the same
  order** (the table's column order, left to right).
- Output **raw JSON only**. No markdown fences, no comments, no explanation text,
  no trailing commas.

## WHAT COUNTS AS A TABLE

A table is a rectangular block with a header row (column names) plus one or more
data rows below it.

Include:
- Normal tables, one per distinct header row.
- **Side-by-side tables**: blocks in the same rows but separated by one or more
  fully empty columns are **separate tables**.
- **Stacked tables**: a new header row appearing further down (often after an
  empty row, or reusing some labels but changing a category) starts a **new
  table**.
- Key/value blocks (e.g. `Start Date | 1999-03-25`) — emit as a 2-column table
  with headers `Item` and `Value`.
- Single-column list blocks — emit with one sensible header (e.g. `Line`).

Exclude (never emit as a table):
- Banner/title rows (one phrase, often merged across the width) — use them as the
  **table title** instead.
- Free-text notes, captions, instructions, footnotes, recommendations, timestamps
  placed below a table.
- Completely empty sheets (skip the sheet entirely).

## COLUMN NAME RULES

1. **Leaf header row** = the row of actual column names directly above the data.
2. **Group header rows** = short labels sitting above groups of leaf columns
   (often merged). Combine them with the leaf using `" > "`, top to bottom:
   `"Palo Verde > Volume"`, `"RegionA > Zone1 > Price"`.
3. **Never spread a group label across columns it does not cover.** If a group
   row has labels for columns 3–11 but columns 12–15 are blank in that row, then
   columns 12–15 keep **leaf-only** names. Do not forward-fill the last group
   label into them. This is the single most common mistake — check it explicitly.
4. A merged group label covers its **entire merged range** (the dump lists its
   value only at the top-left cell of the range; consult `MERGED:`).
5. If a segment repeats the segment above it, do not duplicate it
   (`"Copper > Copper > X"` → `"Copper > X"`).
6. **Blank leaf header**: if the column is obviously the row-label / key column,
   name it meaningfully (`Date`, `Metric`, `Unit`, `Counterparty`); otherwise use
   `col_<index>` with the 0-indexed column number.
7. **Duplicates**: if two columns end up with the same name, keep the first and
   suffix later ones with `" > col_<index>"` (e.g. `"Purchased > col_8"`).
   Never use pandas-style `name.1`, `name.2`.
8. Trim leading/trailing whitespace from every header. Preserve newlines that are
   inside a single cell (`"Deal\nNumber"`).
9. Headers must cover the **full table width** — every leaf-labelled column
   through the last one, including repeated metrics under each group.

## ROW RULES

- Data starts on the row **after** the leaf header row.
- Data ends at the last row that has content inside the table's own column range.
- **Total / Subtotal / Grand Total rows are data rows** — usually the last ones.
  Keep them; do not drop them and do not treat them as new tables.
- **Section-label rows** inside a table (e.g. `Purchases`, `GENERATION`, a bare
  label with no numbers) are kept as **sparse data rows**: the label in its column,
  `null` everywhere else.
- Drop a row only if **every** value in it would be `null`.
- Stop before a row that is clearly a **new leaf header** — that begins a new table.
- Do not invent, reorder, reformat, recompute, or "fix" any values.

## MERGED CELLS

Using the `MERGED:` list, treat a merged block as if the anchor (top-left) value
filled the whole block:
- **Vertically** merged label cells repeat their value on every data row they span.
- **Horizontally** merged group headers cover all columns in their range.

## VALUE RULES

| Source cell | JSON value |
|---|---|
| empty | `null` |
| text | trimmed string, inner newlines kept (`"a\nb"`) |
| integer number | JSON integer (`590`, not `590.0`, not `"590"`) |
| decimal number | JSON number (`2.715`), full precision as given |
| date at midnight | `"YYYY-MM-DD"` |
| date with a time | `"YYYY-MM-DD HH:MM:SS"` |
| boolean | `true` / `false` |

Never emit `NaN`, `Infinity`, `"nan"`, `"None"`, or `""` — use `null`.

## TABLE TITLE RULES

Pick the title in this order:
1. A banner/title row above the table (`"Natural Gas Straddles"`).
2. The section label introducing it (`"PENDING CREDIT ITEMS"`, `"REBOOK ITEMS"`).
3. The sheet name (`"Balancing"`, `"HeatRate"`).

Then:
- Titles must be **unique across the whole workbook**. On collision, qualify with
  the sheet name or a short descriptor (`"Preschedule Scratch Area"`,
  `"Unit Summary Counter Parties"`).
- Use the title text as it appears; do not invent marketing-style names.
- Never use a group-header label as a table title.

## WORKED EXAMPLE

Input:

```
=== SHEET: US shape=(4, 8) ===
r0: 0:'Bankruptcy' 1:'copy post-id= bank' 6:'Canadian'
r1: 1:'Price' 2:'Basis' 6:'GDM' 7:'GDY'
r2: 0:datetime.datetime(2001, 12, 13, 0, 0) 1:1443849 2:1441538
r3: 0:datetime.datetime(2001, 12, 27, 0, 0) 1:1450823 2:1450824 6:1450829 7:1450831
```

Correct output:

```json
{
  "Bankruptcy copy post-id= bank": [
    {
      "Date": "2001-12-13",
      "copy post-id= bank > Price": 1443849,
      "copy post-id= bank > Basis": 1441538,
      "Canadian > GDM": null,
      "Canadian > GDY": null
    },
    {
      "Date": "2001-12-27",
      "copy post-id= bank > Price": 1450823,
      "copy post-id= bank > Basis": 1450824,
      "Canadian > GDM": 1450829,
      "Canadian > GDY": 1450831
    }
  ]
}
```

Note: column 0's leaf header is blank so it was named `Date`; `Bankruptcy` was used
as part of the title, not as a column name; the `Canadian` group applies only to
columns 6–7.

## FINAL CHECKLIST (run before answering)

1. Did I cover **every non-empty sheet** and every table in it?
2. Did any group label leak into columns it does not cover?
3. Are all column names unique, trimmed, and full-width?
4. Do all rows of a table share identical keys in identical order?
5. Are Total/Subtotal rows present as data?
6. Are dates, numbers and empties formatted exactly per the tables above?
7. Are all table titles unique across the workbook?
8. Is my entire reply valid JSON with nothing before or after it?

Now extract the tables from the following workbook dump.
