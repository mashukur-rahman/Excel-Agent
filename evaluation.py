import json
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness.utils.config import resolve_result_dir

from harness.metrics.tableEvaluation import EvalutaionMetric

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Evalutaion of  responses of all the methods.")
    parser.add_argument(
         "--method",
        choices=["XY_AM", "XY_MM", "AM", "MM", "DET", "MMCG", "XY_DET", "XY_MMCG", "xy_mm",'xy_am','am','mm','MD','md','OPENAI','QWEN','QWEN_AM','QWEN_MM','QWEN_XY_AM','QWEN_XY_MM','QWEN_MMCG','QWEN_XY_MMCG','QWEN_DET','QWEN_XY_DET','QWEN_MD','QWEN_PYXL','OPENAI_MM','OPENAI_XY_AM','OPENAI_XY_MM','OPENAI_DET','OPENAI_XY_DET','OPENAI_MMCG','OPENAI_XY_MMCG','OPENAI_MD','OPENAI_PYXL','PYXL'],
         default= 'XY_MM',
         help="Method Name")
    return parser.parse_args()


def total_performance_metric(method):
    result_dir = resolve_result_dir(method)
    f = 0
    if len(method.split('_'))>1:
        print(f'Calling Method for  {method} with XY CUT')
        method = method.split('_')[-1]
        f =1
    if f == 0:
        print(f'Calling Method for  plain {method}')
    method = method.split('_')[0]
    if not result_dir.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {result_dir}") 
    #print(f'Calling Method for {method}')
    flag = 0
    combined_pairs = list()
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
                #print(f'File name:{str(sub_dir).split("/")[-1]} \tRegions \t {data['Detection Performance']['TrueRegions']}, \t Predicted {data['Detection Performance']['PredictedRegions']}')
                if data['Detection Performance']['TrueRegions']:
                    combined_pairs.append((data['Detection Performance']['TrueRegions'], data['Detection Performance']['PredictedRegions']))
        else:
            continue
    if flag == 0:
        raise ValueError(f"No JSON data has found for this method : {method}")

    #print(combined_pairs)
    # Now pass it to evaluate_regions function in Evaluation metric class stored in tableEvaluation file.
    ev = EvalutaionMetric()
    p, r, f1, acc, tt, cpt  = ev(combined_pairs) 

    performance =    {
            'Precision':p,
            'Recall' : r,
            'F1Score' : f1,
            'Sheet Accuracy' : acc,
            'True Tables': tt,
            'Correctly Identified Table': cpt
        }

    print(performance)


def bechmark_score(method):
    result_dir = resolve_result_dir(method)
    if not result_dir.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {result_dir}") 
    #print(f'Calling Method for {method}')
    flag = 0
    combined_pairs = list()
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

                if data['Detection Performance']['TrueRegions']:
                    combined_pairs.append((data['Detection Performance']['TrueRegions'], data['Detection Performance']['PredictedRegions']))
        else:
            continue
    if flag == 0:
        raise ValueError(f"No JSON data has found for this method : {method}")

    #print(combined_pairs)
    # Now pass it to evaluate_regions function in Evaluation metric class stored in tableEvaluation file.
    ev = EvalutaionMetric()
    p, r, f1, acc, tt, cpt  = ev(combined_pairs) 

    performance =    {
            'Precision':p,
            'Recall' : r,
            'F1Score' : f1,
            'Sheet Accuracy' : acc,
            'True Tables': tt,
            'Correctly Identified Table': cpt
        }

    print(performance)



args = parse_arguments()
if args.method in ('MD', 'OPENAI', 'OPENAI_MM', 'OPENAI_XY_AM', 'OPENAI_XY_MM', 'OPENAI_DET', 'OPENAI_XY_DET', 'OPENAI_MMCG', 'OPENAI_XY_MMCG', 'OPENAI_MD', 'OPENAI_PYXL', 'QWEN', 'QWEN_AM', 'QWEN_MM', 'QWEN_XY_AM', 'QWEN_XY_MM', 'QWEN_MMCG', 'QWEN_XY_MMCG', 'QWEN_DET', 'QWEN_XY_DET', 'QWEN_MD', 'QWEN_PYXL', 'PYXL'):
    bechmark_score(args.method)
else:
    total_performance_metric(args.method)


