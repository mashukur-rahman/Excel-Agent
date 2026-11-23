# pip install google-genai pandas tabulate pydantic openpyxl
import os
import pandas as pd
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from harness.utils.config import ROOT_DIR
from harness.metrics.tableEvaluation import TableResultAdapter

MODEL = "gemini-3.1-flash-lite"
client = genai.Client(api_key="AIzaSyAAujAXtxvFWpgTPYlit7ZkXfyOyLtC2dQ")

SYSTEM_PROMPT = """
        You are a precise data parsing assistant. Your sole task is to convert complex spreadsheet layouts into a structured JSON object.

        CRITICAL RULES FOR KEYS:
        1. Key MUST follow the naming convention of using an underscore `>` as the delimiter between hierarchical levels.
        3. If there is no subheader, use `ColumnName`.
        4. If a column name is duplicated across sections, prefix it with its parent section name to ensure uniqueness.

        CRITICAL RULES FOR VALUES & MERGED CELLS:
        1. **Merged Cells**: Forward-fill merged rows/columns. Repeat the merged value across all individual rows it structurally belongs to.

        OUTPUT FORMAT:
        Return ONLY a valid JSON object matching this exact structure, with no markdown code blocks or conversational filler:
        {
        Table Regions:[A3:R30]
        "Table Title": [
            {
            "Key": "value",
            }
        ]
        }
        """


# ---------- Your function ----------
def xlsx_sheet_to_markdown(df: pd.DataFrame, sheet_name: str) -> str:
    #print("Conversion of Spreadsheets to Markdown")
    p_df = df.copy()
    p_df.columns = pd.Series(p_df.columns).ffill()
    p_df = p_df.fillna("")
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


# ---------- Single call for the whole workbook ----------
def analyze_workbook(sheets: dict[str, pd.DataFrame]):
    sheet_md = workbook_to_markdown(sheets)
    prompt = f"""
                Analyze the following structural markdown table extracted from an Excel sheet.
                Map every data row into a structured JSON array of objects.
                Excel Sheet Content: {sheet_md}
          """
    response = client.models.generate_content(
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




def process_files_in_batches(file_list, batch_size=4, pause_seconds=100, prefix = 'md_benchmark'):
    total_files = len(file_list)
    
    for i in range(0, total_files, batch_size):
        batch = file_list[i:i + batch_size]
        
        print(f"\n--- Processing batch {i // batch_size + 1} ({len(batch)} files) ---")
        for file_path in batch:
            sheets = pd.read_excel(file_path, sheet_name=None, header=0)
            all_results, usage = analyze_workbook(sheets)
            usage = [to_usage_record(usage, node="detect_tables", attempt=0)]
            filename = str(Path(file_path).stem)+".xlsx"
            print(f'Performing Evaluation for \t : {filename}')
            data = to_table_dict(all_results)
            regions = results_to_regions(all_results)
            response = {'tables':data, 'regions': regions, 'usage':usage }
            ev = TableResultAdapter(filename, response['tables'], response['regions'],  response['usage'], prefix)
            ev()
            

        
        # If there are still files remaining, pause to respect rate limits
        if i + batch_size < total_files:
            log.info(f"Batch completed. Pausing for {pause_seconds} seconds to avoid rate limits...")
            time.sleep(pause_seconds)


if __name__ == "__main__":

    target_path = Path('temp/')
    save_dir =  ROOT_DIR / 'runs'
    save_dir.mkdir(parents= True, exist_ok= True)
    folder_paths = [
                os.path.join(target_path, f) 
                for f in os.listdir(os.path.join(ROOT_DIR, 'runs')) ] 

    file_list = [str(f) for f in target_path.iterdir() if f.is_file()]

    folder_paths = [f"{item}.xlsx" for item in folder_paths]

    file_list = list(set(file_list)-set(folder_paths))

    print(f'Number of files to process \t \t : {len(file_list)}')
    process_files_in_batches(file_list, batch_size=4, pause_seconds=100, prefix ='md_bench')
