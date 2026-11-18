import json
import argparse
from pathlib import Path
from harness.utils.config import ROOT_DIR

from harness.metrics.tableEvaluation import EvalutaionMetric

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Evalutaion of  responses of all the methods.")
    parser.add_argument(
         "--method",
        choices=["XY_AM", "XY_MM", "AM", "MM", "xy_mm",'xy_am','am','mm'],
         default= 'XY_MM',
         help="Method Name")
    return parser.parse_args()


def total_performance_metric(method):
    result_dir = Path(ROOT_DIR, 'runs/')
    if not result_dir.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {result_dir}") 
    print(f'Calling Method for {method}')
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
                # print(matching_files)
        if matching_files:
            latest_file = max(matching_files, key=lambda f: f.stat().st_birthtime)
            # Process the json file that selected in matching files
            with open(latest_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                # Skipped if no ground truth regions exist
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

        

args = parse_arguments()
total_performance_metric(args.method)


