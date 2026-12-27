import json
import argparse
import sys
from typing import Any
import numpy as np
import pandas as pd
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness.utils.config import resolve_result_dir

from harness.metrics.tableEvaluation import EvalutaionMetric

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Evalutaion of  responses of all the methods.")
    parser.add_argument(
         "--method",
        choices=["XY_AM", "XY_MM", "AM", "MM", "DET", "MMCG", "XY_DET", "XY_MMCG", "xy_mm",'xy_am','am','mm', 'MD','OPENAI','QWEN','QWEN_AM','QWEN_MM','QWEN_XY_AM','QWEN_XY_MM','QWEN_MMCG','QWEN_XY_MMCG','QWEN_DET','QWEN_XY_DET','QWEN_MD','QWEN_PYXL','OPENAI_MM','OPENAI_XY_AM','OPENAI_XY_MM','OPENAI_DET','OPENAI_XY_DET','OPENAI_MMCG','OPENAI_XY_MMCG','OPENAI_MD','OPENAI_PYXL','PYXL'],
         default= 'XY_MM',
         help="Method Name")
    return parser.parse_args()






def _prf(m, l, g):
    p = m / l if l else 0.0
    r = m / g if g else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def compute_data_integrity_metrics(responses: list) -> dict[str, Any]:
    """
    responses: list of dicts (or JSON strings), each with a "Data Integrity" key.
    Only per-table entries are used; "overall_summary" is ignored.
    """
    tot = dict(m=0, l=0, g=0, mis=0)          # pooled over SUCCESS tables
    e2e = dict(m=0, l=0, g=0)                 # also adds GT rows of failed tables, if available
    per_table, per_resp = [], []
    n_failed_resp = n_failed_tables = n_failed_no_gt = 0

    for i, resp in enumerate(responses):
        if isinstance(resp, str):
            resp = json.loads(resp)
        di = resp.get("Data Integrity")

        # Whole response failed ("No matched table has found")
        if not isinstance(di, dict):
            n_failed_resp += 1
            per_resp.append(dict(precision=0.0, recall=0.0, f1=0.0, matched=False))
            continue

        r_m = r_l = r_g = 0
        n_tables_ok = 0

        for name, t in di.items():
            if name == "overall_summary":
                continue

            ok = isinstance(t, dict) and t.get("status") == "SUCCESS" \
                 and all(k in t for k in ("matching_rows_count", "total_llm_rows", "total_gt_rows"))

            if not ok:
                n_failed_tables += 1
                # If the failed table still reports GT rows, count them as fully missed
                if isinstance(t, dict) and "total_gt_rows" in t:
                    e2e["g"] += t["total_gt_rows"]
                    r_g += t["total_gt_rows"]
                else:
                    n_failed_no_gt += 1
                continue

            m, l, g = t["matching_rows_count"], t["total_llm_rows"], t["total_gt_rows"]
            p, r, f1 = _prf(m, l, g)
            per_table.append(dict(precision=p, recall=r, f1=f1))

            for d in (tot, e2e):
                d["m"] += m; d["l"] += l; d["g"] += g
            tot["mis"] += t.get("cell_mismatches_count", 0)
            r_m += m; r_l += l; r_g += g
            n_tables_ok += 1

        # Response-level score, rebuilt from its tables
        if n_tables_ok == 0 and r_g == 0:
            n_failed_resp += 1
            per_resp.append(dict(precision=0.0, recall=0.0, f1=0.0, matched=False))
        else:
            p, r, f1 = _prf(r_m, r_l, r_g)
            per_resp.append(dict(precision=p, recall=r, f1=f1, matched=True))

    def macro(items):
        if not items:
            return None
        out = {k: round(sum(x[k] for x in items) / len(items), 4)
               for k in ("precision", "recall", "f1")}
        out["f1_median"] = round(median(x["f1"] for x in items), 4)
        return out

    def micro(d):
        p, r, f1 = _prf(d["m"], d["l"], d["g"])
        return dict(precision=round(p, 4), recall=round(r, 4), f1=round(f1, 4),
                    rows_gt=d["g"], rows_llm=d["l"], rows_matched=d["m"])

    n = len(responses)
    # Previous output structure, kept for reference:
    # return dict(
    #     n_responses=n,
    #     n_failed_responses=n_failed_resp,
    #     match_rate=round((n - n_failed_resp) / n, 4) if n else None,
    #     n_tables_evaluated=len(per_table),
    #     n_failed_tables=n_failed_tables,
    #     n_failed_tables_without_gt_rows=n_failed_no_gt,
    #
    #     micro_success_tables=micro(tot),            # headline, successful tables only
    #     micro_incl_failed_gt_rows=micro(e2e),       # failed tables' GT rows counted as missed
    #     macro_per_table=macro(per_table),
    #     macro_per_response_matched=macro([x for x in per_resp if x["matched"]]),
    #     macro_per_response_end_to_end=macro(per_resp),   # failed responses = 0
    #     total_cell_mismatches=tot["mis"],
    # )
    micro_scores = micro(tot)
    macro_scores = macro(per_table) or {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    end_to_end = macro(per_resp) or {"f1": 0.0}
    return dict(
        micro=dict(
            precision=micro_scores["precision"],
            recall=micro_scores["recall"],
            f1=micro_scores["f1"],
        ),
        macro=dict(
            precision=macro_scores["precision"],
            recall=macro_scores["recall"],
            f1=macro_scores["f1"],
        ),
        end_to_end_f1=end_to_end["f1"],
        n_responses=n,
    )


def _workbook_tokens(response) -> int:
    """Total input plus output tokens recorded for one workbook."""
    used = response.get("Used Token") if isinstance(response, dict) else None
    if not isinstance(used, dict):
        return 0
    if used.get("Total") is not None:
        return int(used.get("Total") or 0)
    return int(used.get("Input Token") or 0) + int(used.get("Output Token") or 0)


def reported_metrics(responses: list) -> dict[str, Any]:
    """Scores reported for content extraction, plus token efficiency."""
    scores = compute_data_integrity_metrics(responses)
    n = scores.pop("n_responses")
    total_tokens = sum(_workbook_tokens(resp) for resp in responses)
    avg_tokens = (total_tokens / n) if n else 0.0
    # eta = F1 per 1,000 average tokens.
    def token_efficiency(f1):
        return round(f1 / (avg_tokens / 1000.0), 4) if avg_tokens else 0.0

    scores["avg_tokens"] = round(avg_tokens, 1)
    scores["micro_token_efficiency"] = token_efficiency(scores["micro"]["f1"])
    scores["e2e_token_efficiency"] = token_efficiency(scores["end_to_end_f1"])
    return scores

def total_performance_metric(method):
    result_dir = resolve_result_dir(method)
    f = 0
    if len(method.split('_'))>1:
        print(f'Calling Method for  {method} with XY CUT')
        method = method.split('_')[1]
        f =1
    if f == 0:
        print(f'Calling Method for  plain {method}')
    method = method.split('_')[0]
    if not result_dir.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {result_dir}") 
    #print(f'Calling Method for {method}')
    flag = 0
    combined_pairs = list()
    responses = list()
    for sub_dir in result_dir.iterdir():
        if sub_dir.is_dir():
            matching_files = []
            for json_file in sub_dir.glob("*.json"):
                filename = json_file.name

                if method in filename:
                    #print(filename)
                    flag = 1
                    matching_files.append(json_file)
        if matching_files:
            latest_file = max(matching_files, key=lambda f: f.stat().st_birthtime)
            # Process the json file that selected in matching files
            with open(latest_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                #Skipped if no ground truth regions exist
                #responses.append(data['Data Integrity'])
                responses.append(data)

        else:
            continue
    if flag == 0:
        raise ValueError(f"No JSON data has found for this method : {method}")

    #print(combined_pairs)
    # Now pass it to evaluate_regions function in Evaluation metric class stored in tableEvaluation file.
    #print(responses)
    # res = compute_data_integrity_metrics(responses)
    # print(res)
    res = reported_metrics(responses)
    print(res)

def bechmark_score(method):
    result_dir = resolve_result_dir(method)
    if not result_dir.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {result_dir}") 
    #print(f'Calling Method for {method}')
    flag = 0
    combined_pairs = list()
    responses = list()
    for sub_dir in result_dir.iterdir():
        if sub_dir.is_dir():
            matching_files = []
            for json_file in sub_dir.glob("*.json"):
                flag = 1
                filename = json_file.name

                matching_files.append(json_file)
        if matching_files:
            latest_file = max(matching_files, key=lambda f: f.stat().st_birthtime)
            # Process the json file that selected in matching files
            with open(latest_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                #Skipped if no ground truth regions exist
                #responses.append(data['Data Integrity'])
                responses.append(data)

        else:
            continue
    if flag == 0:
        raise ValueError(f"No JSON data has found for this method : {method}")

    #print(combined_pairs)
    # Now pass it to evaluate_regions function in Evaluation metric class stored in tableEvaluation file.
    #print(responses)
    # res = compute_data_integrity_metrics(responses)
    # print(res)
    res = reported_metrics(responses)
    print(res)


        

args = parse_arguments()
if args.method in ('MD', 'OPENAI', 'OPENAI_MM', 'OPENAI_XY_AM', 'OPENAI_XY_MM', 'OPENAI_DET', 'OPENAI_XY_DET', 'OPENAI_MMCG', 'OPENAI_XY_MMCG', 'OPENAI_MD', 'OPENAI_PYXL', 'QWEN', 'QWEN_AM', 'QWEN_MM', 'QWEN_XY_AM', 'QWEN_XY_MM', 'QWEN_MMCG', 'QWEN_XY_MMCG', 'QWEN_DET', 'QWEN_XY_DET', 'QWEN_MD', 'QWEN_PYXL', 'PYXL'):
    bechmark_score(args.method)
else:
    total_performance_metric(args.method)


