import os
from pathlib import Path
import pandas as pd
import numpy as np

from harness.utils.groundTruth import GroundTruth
from harness.utils.helper import dict2dataframe, matching_dataframe
from harness.utils.saveData import Save2File



class EvalutaionMetric():

    def __init__(self):
        pass

    def _counts_to_tp_fp_fn(self, actual_count: int, predicted_count: int) -> tuple[int, int, int]:
        """
        For pure count comparisons (no identity per item), e.g.:
        - actual_count = 3 tables, predicted_count = 5 tables
        - actual_count = 20 rows,  predicted_count = 18 rows

        TP = the overlap — how many of the predicted count are "accounted for"
        FP = predicted more than actual (hallucinated/over-detected)
        FN = actual more than predicted (missed/under-detected)
        TN has no meaning here — leave at 0.
        """
        print('Calculating confusion matrix')
        self.tp = min(actual_count, predicted_count)
        self.fp = max(0, predicted_count - actual_count)
        self.fn = max(0, actual_count - predicted_count)
        self.tn = 0 # requires to calculate accuracy,
        #return tp, fp, fn

    def _from_sets_tp_fp(self, actual: set, predicted: set) :
        """
        Use for unordered label comparisons: column names, global headers, etc.
        Normalize casing/whitespace BEFORE passing in, e.g.:
            {c.strip().lower() for c in columns}
        """
        actual, predicted = set(actual), set(predicted)
        self.tp = len(actual & predicted)
        self.fp = len(predicted - actual)   
        self.fn = len(actual - predicted)   

    def evaluate_response_tables(self,df_gt: pd.DataFrame, df_llm: pd.DataFrame) -> dict:
        df_gt = df_gt.copy()
        df_llm = df_llm.copy()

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
        diff_matrix = gt_clean != llm_clean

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
    

    def __call__(self, predicted, actual):
        self._counts_to_tp_fp_fn(actual, predicted)
        p = self.precision()
        r = self.recall()
        f1 = self.f1score()
        acc = self.accuracy()

        return p, r, f1, acc


        

    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    def f1score(self) -> float:
        p, r = self.precision(), self.recall()
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def accuracy(self) -> float:
        denom = self.tp + self.fp + self.fn + self.tn
        return (self.tp + self.tn) / denom if denom else 0.0



class TableResultAdapter(GroundTruth):

    # Per file

    def __init__(self, file_name, model_response, model_history = None, prefix =  None):
        print('Evaluating Response')
        super().__init__(file_name)
        #self.file_name = file_name
        self.response = model_response  
        self.model_history = model_history 
        self.metric = EvalutaionMetric()  
        self.save =  Save2File()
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
        detected_table = len(self.response)
        actual_table = self.number_of_tables()
        p, r, f1, acc = self.metric(detected_table, actual_table)
        self.tabledetection = {
            'Actual Tables' : actual_table,
            'Identified Tables' : detected_table,
            'Precision':p,
            'Recall' : r,
            'F1Score' : f1,
            'Accuracy' : acc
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
