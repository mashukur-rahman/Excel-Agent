import os
from pathlib import Path
import pandas as pd
import numpy as np

from openpyxl.utils import range_boundaries

from harness.utils.groundTruth import GroundTruth
from harness.utils.helper import dict2dataframe, matching_dataframe, clean_df
from harness.utils.saveData import Save2File




class EvalutaionMetric():

    def __init__(self):
        pass

    def normalize_ranges(self,val):
        """Ensures inputs are safely converted to a list, handling None or strings."""
        if val is None:
            return []
        if isinstance(val, str):
            return [val]
        return list(val)


    def calculate_eob(self, gt_range: str, pred_range: str) -> int:
        """Calculates the Error-of-Boundary (EoB) between two table ranges."""
        gt_col_min, gt_row_min, gt_col_max, gt_row_max = range_boundaries(gt_range)
        pred_col_min, pred_row_min, pred_col_max, pred_row_max = range_boundaries(pred_range)

        return max(
            abs(pred_row_min - gt_row_min),
            abs(pred_row_max - gt_row_max),
            abs(pred_col_min - gt_col_min),
            abs(pred_col_max - gt_col_max),
        )


    def evaluate_sheet(self, gt_list, pred_list, threshold=2):
        """Evaluates matches between multiple GT tables and Predicted tables on a single sheet."""
        gt_list = self.normalize_ranges(gt_list)
        pred_list = self.normalize_ranges(pred_list)

        tp, fp, fn = 0, 0, 0

        if not gt_list and not pred_list:
            return tp, fp, fn, True  # Perfect match on an empty sheet
        if not pred_list:
            return 0, 0, len(gt_list), False
        if not gt_list:
            return 0, len(pred_list), 0, False

        pairs = []
        for i, gt in enumerate(gt_list):
            for j, pred in enumerate(pred_list):
                eob = self.calculate_eob(gt, pred)
                pairs.append((eob, i, j))

        pairs.sort(key=lambda x: x[0])

        matched_gt = set()
        matched_pred = set()
        #print(pairs)
        for eob, gt_idx, pred_idx in pairs:
            if gt_idx in matched_gt or pred_idx in matched_pred:
                continue
            if eob <= threshold:
                tp += 1
                matched_gt.add(gt_idx)
                matched_pred.add(pred_idx)
        fn = len(gt_list) - len(matched_gt)
        fp = len(pred_list) - len(matched_pred)

        # Sheet is perfectly accurate if all tables matched with 0 errors and no FPs/FNs
        is_exact_sheet_match = len([item for item in gt_list if item in pred_list])

        return tp, fp, fn, is_exact_sheet_match


    def evaluate_regions(self,table_pairs, threshold=2):
        """Aggregates metrics and computes Sheet-Level Accuracy across the dataset."""
        total_tp = 0
        total_fp = 0
        total_fn = 0
        perfect_sheets = 0
        total_sheets = sum([len(first_list) for first_list, second_list in table_pairs])
 

        for gt_ranges, pred_ranges in table_pairs:
            #print(gt_ranges, pred_ranges)
            tp, fp, fn, is_perfect = self.evaluate_sheet(gt_ranges, pred_ranges, threshold)
            total_tp += tp
            total_fp += fp
            total_fn += fn
            perfect_sheets += is_perfect
            # if is_perfect:
            #     perfect_sheets += 1

        # Global Detection Metrics
        precision = (total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0)
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = (
            (2 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        # Sheet-Level Exact Match Accuracy
        sheet_accuracy = perfect_sheets / total_sheets if total_sheets > 0 else 0.0

        return round(precision, 4), round(recall, 4),round(f1, 4),  round(sheet_accuracy, 4), total_sheets, perfect_sheets


 

    def evaluate_response_tables(self,df_gt: pd.DataFrame, df_llm: pd.DataFrame) -> dict:

        df_gt = df_gt.copy()
        df_llm = df_llm.copy()

        df_gt = clean_df(df_gt)
        df_llm = clean_df(df_llm)
        # 1. Normalize column names (strip whitespace and lowercase for comparison)
        gt_cols_normalized = [str(c).strip().lower() for c in df_gt.columns]
        llm_cols_normalized = [str(c).strip().lower() for c in df_llm.columns]

        df_gt.columns = gt_cols_normalized
        df_llm.columns = llm_cols_normalized

        # 2. Schema Alignment (Identify Common, Missing, and Extra LLM columns)
        common_cols = [c for c in gt_cols_normalized if c in llm_cols_normalized]
        missing_cols = [c for c in gt_cols_normalized if c not in llm_cols_normalized]
        extra_cols_llm = [c for c in llm_cols_normalized if c not in gt_cols_normalized]

        # Handle edge case: No overlapping columns
        if not common_cols:
            return {
                'status': 'FAILED',
                'error': (
                    'No overlapping columns found between Ground Truth and LLM'
                    ' table.'
                ),
                'data_integrity_score': 0.0,
                'row_match_percentage': 0.0,
                'missing_columns_in_llm': missing_cols,
                'extra_columns_in_llm': extra_cols_llm,
            }

        # 3. Align both DataFrames to common columns only (preserving GT column order)
        gt_aligned = df_gt[common_cols].copy()
        llm_aligned = df_llm[common_cols].copy()

        # 4. Equalize Row Lengths (Pad shorter DataFrame with NaN if row counts differ)
        max_rows = max(len(gt_aligned), len(llm_aligned))
        gt_aligned = gt_aligned.reindex(range(max_rows))
        llm_aligned = llm_aligned.reindex(range(max_rows))

        # 5. Clean & Normalize Data Values to Strings (handles ints vs floats and NaNs)
        gt_clean = gt_aligned.replace({np.nan: None}).astype(str)
        llm_clean = llm_aligned.replace({np.nan: None}).astype(str)

        # 6. Calculate Difference Matrix (cell-by-cell comparison)
        try:
            diff_matrix = gt_clean != llm_clean
        except ValueError as e:
            return {
                'status': 'FAILED',
                'error': (
                    'No overlapping columns found between Ground Truth and LLM'
                    ' table.'
                ),
                'data_integrity_score': 0.0,
                'row_match_percentage': 0.0,
                'missing_columns_in_llm': missing_cols,
                'extra_columns_in_llm': extra_cols_llm,
            }

        # --- METRIC 1: ROW LEVEL MATCHING ---
        # A row matches if 0 cells differ across all common columns
        differing_rows_count = diff_matrix.any(axis=1).sum()
        matching_rows_count = max_rows - differing_rows_count
        row_match_percentage = (
            (matching_rows_count / max_rows) * 100 if max_rows > 0 else 0.0
        )

        # --- METRIC 2: DATA INTEGRITY SCORE ---
        # Accounts for cell mismatches + penalty for missing Ground Truth columns
        total_gt_cells = len(df_gt) * len(df_gt.columns)
        cell_mismatches = diff_matrix.sum().sum()

        # Penalty for columns present in GT but completely missing in LLM response
        missing_col_penalty = len(missing_cols) * len(df_gt)
        total_errors = cell_mismatches + missing_col_penalty

        data_integrity_score = max(
            0.0, (1 - (total_errors / total_gt_cells)) * 100
        )

        return {
            'status': 'SUCCESS',
            'data_integrity_score': round(data_integrity_score, 2),
            'row_match_percentage': round(row_match_percentage, 2),
            'total_gt_rows': len(df_gt),
            'total_llm_rows': len(df_llm),
            'matching_rows_count': int(matching_rows_count),
            # 'common_columns': common_cols,
            # 'missing_columns_in_llm': missing_cols,
            # 'extra_columns_in_llm': extra_cols_llm,
            'cell_mismatches_count': int(cell_mismatches),
        }
    

    def __call__(self, pairs): # First one Ground Truth, Second One is predicted
        
        p, r, f1, acc, tt, cpt  =self.evaluate_regions(pairs) #optional paramets threshold is set to by default 2, 0 for more accurate 
        return p, r, f1, acc, tt, cpt


    



class TableResultAdapter(GroundTruth):

    # Per file

    def __init__(self, file_name, model_response, table_regions, model_history = None, prefix =  None, save_root=None):
        #print('Evaluating Response')
        super().__init__(file_name)
        #self.file_name = file_name
        self.response = model_response 
        self.detected_table_regions  = table_regions
        self.model_history = model_history 
        self.metric = EvalutaionMetric()  
        self.save =  Save2File(root_dir=save_root)
        self.prefix = prefix  
        self.tabledetection = {}
        self.token_cost = {}
        self.json_results = {}

    def __call__(self):
        self.tableDetectionPerformance()
        self.detectionCost()
        self.jsonResponsePerformance()
        self.write_to_file()


    def tableDetectionPerformance(self):  
        '''Number of tables detected'''
        #detected_table = len(self.response) self.detected_table_regions
        actual_table_regions = self.ground_truth_of_table_regions()
        combined = [(actual_table_regions, self.detected_table_regions)]
        #print(combined)
        p, r, f1, acc, tt, cpt = self.metric(combined)

        self.tabledetection = {
            'TrueRegions' : actual_table_regions,
            'PredictedRegions' : self.detected_table_regions,
            'Precision':p,
            'Recall' : r,
            'F1Score' : f1,
            'Sheet Accuracy' : acc,
            'True Tables': tt,
            'Correctly Identified Table': cpt
        }
        #print(self.tabledetection)

        

    def detectionCost(self):
        '''Input tokens, output tokens, total token cost'''
        if self.model_history is None:
            self.token_cost ={
            'Input Token' : 0,
            'Output Token' : 0,
            'Total' : 0
            }
            return None
        total_in = total_out = 0
        for entry in self.model_history:
            total_in += entry.get("input_tokens", 0)
            total_out += entry.get("output_tokens", 0)
        
        self.token_cost = {
            'Input Token' : total_in,
            'Output Token' : total_out,
            'Total' : total_in + total_out
        }
        #print(self.token_cost)



    def jsonResponsePerformance(self, new_gt_path = None):
        # Data Integrity, Row level Matching
        ''' Count the rows of tables'''
        #Missing ground truth import
        gt_dfs = self.get_ground_truth_tables(new_gt_path) if new_gt_path else self.get_ground_truth_tables() #return Dictionary key as a table name and dataframe as value
        #print(gt_dfs)
        if not gt_dfs:
            return {'status': 'NO JSON RESULT',}
        print(self.response)
        if not isinstance(self.response, dict) or not self.response:
            # Agent failed extraction (result None / empty). Keep detection
            # metrics and record a content failure instead of crashing the batch.
            self.json_results = {
                'overall_summary': {
                    'overall_data_integrity_score': 0.0,
                    'overall_row_match_percentage': 0.0,
                    'total_gt_rows': 0,
                    'total_llm_rows': 0,
                    'total_matching_rows': 0,
                    'total_gt_cells': 0,
                    'total_cell_mismatches': 0,
                    'error': 'LLM returned no tables (null/empty result).',
                }
            }
            for gt_name in gt_dfs:
                self.json_results[gt_name] = 'No matched table has found'
            return self.json_results
        llm_dfs = dict2dataframe(self.response)
        pairs = matching_dataframe(gt_dfs, llm_dfs)
        #print(pairs)
        self.json_results = {}
        total_gt_rows_all = 0
        total_llm_rows_all = 0
        total_matching_rows_all = 0

        total_gt_cells_all = 0
        total_cell_mismatches_all = 0
        for gt, llm in pairs.items():
            if llm is None:
                self.json_results[gt] = 'No matched table has found'
                continue

            result = self.metric.evaluate_response_tables(gt_dfs[gt], llm_dfs[llm])
            self.json_results[gt+"_"+llm] = result
            # Aggregate row-level stats
            total_gt_rows_all += result.get("total_gt_rows", 0)
            total_llm_rows_all += result.get("total_llm_rows", 0)
            total_matching_rows_all += result.get("matching_rows_count", 0)

            # Aggregate cell-level stats for Data Integrity calculation
            gt_cells = len(gt_dfs[gt]) * len(gt_dfs[gt].columns)
            mismatches = result.get("cell_mismatches_count", 0)
            missing_col_penalty = len(
                result.get("missing_columns_in_llm", [])
            ) * len(gt_dfs[gt])

            total_gt_cells_all += gt_cells
            total_cell_mismatches_all += mismatches + missing_col_penalty

        # Compute Overall Metrics
        max_total_rows = max(total_gt_rows_all, total_llm_rows_all)
        overall_row_match_percentage = (
            (total_matching_rows_all / max_total_rows) * 100
            if max_total_rows > 0
            else 0.0
        )

        overall_data_integrity_score = (
            max(0.0, (1 - (total_cell_mismatches_all / total_gt_cells_all)) * 100)
            if total_gt_cells_all > 0
            else 0.0
        )
        self.json_results['overall_summary']={
                "overall_data_integrity_score": round(
                    overall_data_integrity_score, 2
                ),
                "overall_row_match_percentage": round(
                    overall_row_match_percentage, 2
                ),
                #"total_tables_evaluated": len(matched_pairs),
                "total_gt_rows": total_gt_rows_all,
                "total_llm_rows": total_llm_rows_all,
                "total_matching_rows": total_matching_rows_all,
                "total_gt_cells": total_gt_cells_all,
                "total_cell_mismatches": total_cell_mismatches_all,
            }
        #print(self.json_results)

    # def columnNameIdentificationPerformance(self):
    #     ''' number of accuratly return column name'''
    #     pass

    # def globalHeaderIdentification(self):
    #     '''Are there any global headers'''
    #     pass

    def write_to_file(self):
        result = {
            'Detection Performance': self.tabledetection,
            'Used Token': self.token_cost,
            'Data Integrity': self.json_results
        }
        self.save(self.file_name, result, self.prefix)
