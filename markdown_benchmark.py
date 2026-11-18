import os
import pandas as pd
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

def xlsx_sheet_to_markdown(df: pd.DataFrame, sheet_name: str) -> str:
  """
  Processes a pre-loaded Excel sheet DataFrame and converts 
  it to a clean Markdown table instantly in memory.
  """
  print('Converstion of Spreadsheets to Markdown')
  p_df = df.copy()
  p_df.columns = pd.Series(p_df.columns).ffill()
  p_df = p_df.fillna('')
  return p_df.to_markdown(index=False)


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
        "Table Title": [
            {
            "Key": "value",
            }
        ]
        }
        """


# ---------- Response schema ----------
# Gemini's structured output doesn't handle free-form dicts well, so each
# row is a list of {column_name, value} pairs instead.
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


# ---------- Token tracking ----------
def extract_usage(response) -> dict:
    u = response.usage_metadata
    return {
        "input_tokens": u.prompt_token_count or 0,
        "output_tokens": u.candidates_token_count or 0,
        "thinking_tokens": getattr(u, "thoughts_token_count", 0) or 0,  # billed as output
        "total_tokens": u.total_token_count or 0,
    }



# ---------- Main call ----------
def analyze_sheet(df: pd.DataFrame, sheet_name: str):
    markdown = xlsx_sheet_to_markdown(df, sheet_name)
    prompt = f"""
                Analyze the following structural markdown table extracted from an Excel sheet. 
                Map every data row into a structured JSON array of objects. 
                Excel Sheet Content: Sheet Name :{sheet_name} \n \n {markdown}
          """

    response = client.models.generate_content(
        model=MODEL,
        contents=f"Sheet name: {sheet_name}\n\n{markdown}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=SheetResult,
            temperature=0,
        ),
    )

    result: SheetResult = response.parsed  # parsed into the pydantic model
    usage = extract_usage(response)
    return result, usage


