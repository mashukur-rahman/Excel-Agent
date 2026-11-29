import pandas as pd
import numpy as np


def dict2dataframe(data):
    true_tables = {}
    print("convert")
    print(data)
    if not isinstance(data, dict):
        return true_tables
    for item, table in data.items():
        print()
        if not isinstance(table, list):
            continue
        df = pd.DataFrame(table)
        df = df.replace({np.nan: None})
        date_cols = df.select_dtypes(include=['datetime', 'datetime64']).columns
  
        if date_cols.any():
            for col in date_cols:
                df[col] = df[col].dt.strftime('%Y-%m-%d').astype(object)
        df.to_dict(orient="records")

        true_tables[item] = df
    
    return true_tables

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """Bulletproof cleaning function that converts all forms of None, NaN,

    and blank values into a uniform empty string '' before comparison.
    """
    df_cleaned = df.copy()

    for col in df_cleaned.columns:
        df_cleaned[col] = df_cleaned[col].apply(
            lambda x: (
                ""
                if x is None
                or pd.isna(x)
                or str(x).strip().lower() in ["nan", "none", "nat", ""]
                else str(x).strip()
            )
        )

    return df_cleaned.astype(str)


def matching_dataframe(gt_dfs, llm_dfs):
    table_mappings = {}
    used_llm_titles = set()
    for gt_title, df_gt in gt_dfs.items():
        best_match_title = None
        best_similarity_score = -1.0
        min_similarity_threshold = 0.2

        gt_cols = set(str(c).lower().strip() for c in df_gt.columns)

        # Extract string values from the first few rows to use as content fingerprints
        gt_sample_values = set(
            df_gt.head(5).astype(str).values.flatten()
        ) - {"nan", "None", ""}
        # 3. Compare against all available LLM tables
        for llm_title, df_llm in llm_dfs.items():
            # Skip if this LLM table was already paired with a higher-scoring GT table
            if llm_title in used_llm_titles:
                continue
            llm_cols = set(str(c).lower().strip() for c in df_llm.columns)
            # --- Score Component 1: Column Overlap (Jaccard Index) ---
            col_intersection = gt_cols.intersection(llm_cols)
            col_union = gt_cols.union(llm_cols)
            col_score = (
                len(col_intersection) / len(col_union) if col_union else 0.0
            )

            # --- Score Component 2: Content/Value Overlap ---
            llm_sample_values = set(
                df_llm.head(5).astype(str).values.flatten()
            ) - {"nan", "None", ""}
            val_intersection = gt_sample_values.intersection(llm_sample_values)
            val_union = gt_sample_values.union(llm_sample_values)
            val_score = (
                len(val_intersection) / len(val_union) if val_union else 0.0
            )

            # Weighted combined score (70% column similarity + 30% content similarity)
            combined_score = (0.7 * col_score) + (0.3 * val_score)
           # print(f'Column Similarity {col_score}, Valur Similarity {val_score}, Overall  {combined_score}')

            # Keep track of highest scoring match
            if combined_score > best_similarity_score:
                best_similarity_score = combined_score
                best_match_title = llm_title
        # 4. Map the table if it meets the confidence threshold
        if (
            best_match_title is not None
            and best_similarity_score >= min_similarity_threshold
        ):
            table_mappings[gt_title] = best_match_title
            used_llm_titles.add(
                best_match_title
            )  # Ensure 1-to-1 matching (no double mapping)
        else:
            table_mappings[gt_title] = None  # No corresponding table found
    return table_mappings