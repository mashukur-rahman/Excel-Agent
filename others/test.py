import os
import json
import sys
import time
import logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
config.SET_XY_CUT = True   # Default
config.SET_VISION = False  # Reset to False
config.SET_CODEGEN = False # Reset to False
import pandas as pd
from pathlib import Path
from harness.metrics.tableEvaluation import TableResultAdapter
            #self, file_name, model_response, model_history = None, prefix =  None
# from AdaptiveModel import run_agent as AM
# from MultimodalModel import run_agent as MM
from config import QWEN_API_KEY, QWEN_BASE_URL, OPENROUTER_GEMINI_MODEL
from harness.utils.config import ROOT_DIR
from harness.utils.benchFiles import record_failure





from parser import parse_arguments

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# The four ablations not in AM_RUNS / MM_RUNS / XY_AM_RUNS / XY_MM_RUNS.
# Same 199 workbooks as AM_RUNS, same model, OpenRouter instead of Google direct.
OPENROUTER_METHODS = ("DET", "XY_DET", "MMCG", "XY_MMCG")
BENCH_STEMS_DIR = ROOT_DIR / "results" / "gemini" / "AM"
DATA_DIR = ROOT_DIR / "others" / "data"
OUT_DIR = None


def output_dir_for(method_arg: str) -> Path:
    """DET -> results/gemini/DET, XY_MMCG -> results/gemini/XY_MMCG."""
    return ROOT_DIR / "results" / "gemini" / method_arg


def benchmark_file_list(resume: bool):
    """Resolve AM_RUNS stems to xlsx paths under data/."""
    if not BENCH_STEMS_DIR.is_dir():
        raise FileNotFoundError(f"Benchmark stem folder missing: {BENCH_STEMS_DIR}")
    stems = sorted(p.name for p in BENCH_STEMS_DIR.iterdir() if p.is_dir())
    # AM_RUNS folders were saved with "'" replaced by "_" (e.g. "Post-id_s").
    # Map that name back to the real workbook so ground truth still matches.
    data_by_key = {p.stem.replace("'", "_"): p for p in DATA_DIR.glob("*.xlsx")}
    files = []
    missing = []
    for stem in stems:
        path = DATA_DIR / f"{stem}.xlsx"
        if not path.is_file():
            path = data_by_key.get(stem)
        if path is not None and path.is_file():
            files.append(path)
        else:
            missing.append(stem)
    if missing:
        log.warning("Missing %d / %d data files (skipped): %s",
                    len(missing), len(stems), missing[:10])
    if resume and OUT_DIR.is_dir():
        done = {p.name for p in OUT_DIR.iterdir() if p.is_dir()}
        before = len(files)
        files = [p for p in files if p.stem not in done]
        log.info("Resume: skipping %d already in %s", before - len(files), OUT_DIR.name)
    return files


def process_openrouter_batches(file_list, method, batch_size=4, pause_seconds=100, prefix=None):
    total_files = len(file_list)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures_path = ROOT_DIR / "results" / "failures" / f"gemini_{OUT_DIR.name}_failures.jsonl"
    failed = []

    for i in range(0, total_files, batch_size):
        batch = file_list[i:i + batch_size]
        print(f"\n--- Processing batch {i // batch_size + 1} ({len(batch)} files) ---")
        for file_path in batch:
            filename = f"{Path(file_path).stem}.xlsx"
            try:
                response = running_model(str(file_path))
                json_data = (response.get("output") or {}).get("tables")
                if json_data is None:
                    log.warning("Null tables for %s; saving empty extract.", filename)
                    json_data = {}
                if isinstance(json_data, dict) and "format" in json_data:
                    json_data = json_data["format"]
                if not isinstance(json_data, dict):
                    json_data = {}
                regions = (response.get("output") or {}).get("table_regions") or []
                usage = response.get("token_usage") or []
                log.info(f"Performing Evaluation for \t : {filename}")
                ev = TableResultAdapter(
                    filename,
                    json_data,
                    regions,
                    usage,
                    f"{prefix}_{method}",
                    save_root=OUT_DIR,
                )
                ev()
            except Exception as exc:
                log.exception("Failed on %s (%s); continuing batch.", filename, exc)
                record_failure(failures_path, file_path, exc)
                failed.append(filename)

        if i + batch_size < total_files:
            log.info(
                "Batch completed. Pausing for %s seconds to avoid rate limits...",
                pause_seconds,
            )
            time.sleep(pause_seconds)

    log.info("Done: %d succeeded, %d failed out of %d",
             total_files - len(failed), len(failed), total_files)
    if failed:
        log.info("Failed files logged to %s. Rerun with --resume to retry them.",
                 failures_path.name)


# python3 test.py --file data.csv --all-methods --mode test | validation
# python3 test.py --directory ./dataset/ --method AM
# python3 test.py -f data.csv --method MM
def doesFileExist(file):
    file_path = Path(file)

    if file_path.is_file():
        return True
    else:
        raise FileNotFoundError(f"The specified file does not exist: {file}")

def running_model(file ):
    doesFileExist(file)
    log.info(f'Processing \t : {file}')
    return model.run_agent(file)
    # if method == 'AM':
    #     return AM(file)
    # elif method == 'MM':
    #     return MM(file)
    # else:
    #     raise ValueError(f"Invalid or unsupported method provided: '{method}'")



def process_files_in_batches(file_list, method , batch_size=4, pause_seconds=100, prefix = None):
    total_files = len(file_list)
    
    for i in range(0, total_files, batch_size):
        batch = file_list[i:i + batch_size]
        
        print(f"\n--- Processing batch {i // batch_size + 1} ({len(batch)} files) ---")
        for file_path in batch:
            response = running_model(file_path )
            filename = str(Path(file_path).stem)+".xlsx"
            log.info(f'Performing Evaluation for \t : {filename}')
            ev = TableResultAdapter(filename, response['output']['tables'], response['output']['table_regions'],  response['token_usage'], prefix+"_"+method)
            ev()
            

        
        # If there are still files remaining, pause to respect rate limits
        if i + batch_size < total_files:
            log.info(f"Batch completed. Pausing for {pause_seconds} seconds to avoid rate limits...")
            time.sleep(pause_seconds)


args = parse_arguments(extra_methods=OPENROUTER_METHODS)
target_path = args.file if args.file else args.directory
is_directory = args.directory is not None
log.info(f"Root Directory \t\t: \t \t{ROOT_DIR}")
# if args.all_methods:
#     methods_to_run = ["AM", "MM"]
# else:
#     methods_to_run = args.method
methods_to_run = args.method
method = methods_to_run.split('_')
# log.info(f'XY {config.SET_XY_CUT}, \t Adpative Model: {config.SET_CODEGEN}, \t Multimodal {config.SET_VISION}')

log.info(f'Method {method} , Args Method: {args.method}')

import model
    

use_xy = method[0] == "XY"
variant = method[1] if use_xy else method[0]
model.USE_XY_CUT = use_xy
model.USE_CODEGEN = variant in ("AM", "MMCG")
model.USE_VISION = variant in ("MM", "MMCG")
methods_to_run = variant
log.info(
    "Flags → XY_CUT=%s, VISION=%s, CODEGEN=%s",
    model.USE_XY_CUT, model.USE_VISION, model.USE_CODEGEN,
)

if args.method in OPENROUTER_METHODS:
    if not QWEN_API_KEY:
        raise RuntimeError(
            "Set QWEN_API_KEY (or OPENROUTER_API_KEY) to your OpenRouter key in .env"
        )
    model.GEMINI_MODEL = OPENROUTER_GEMINI_MODEL
    model.GEMINI_API_KEY = QWEN_API_KEY
    model.GEMINI_BASE_URL = QWEN_BASE_URL
    OUT_DIR = output_dir_for(args.method)
    log.info("Gemini via OpenRouter → %s (%s)", model.GEMINI_MODEL, model.GEMINI_BASE_URL)
    log.info("Gemini outputs → %s", OUT_DIR)





# DET / MMCG / XY_DET / XY_MMCG: 199-file Gemini set, OpenRouter, own result folder.
if args.method in OPENROUTER_METHODS:
    if not is_directory:
        response = running_model(target_path)
        name = Path(response.get("file_path") or target_path).name
        if not str(name).endswith(".xlsx"):
            name = f"{Path(name).stem}.xlsx"
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        log.info(f"Performing Evaluation for \t : {name}")
        ev = TableResultAdapter(
            name,
            response["output"]["tables"],
            response["output"]["table_regions"],
            response["token_usage"],
            args.tag + "_" + methods_to_run,
            save_root=OUT_DIR,
        )
        ev()
        log.info(f"\t\t\t Processed File {name}")
    else:
        resume = args.resume or args.data.lower() == "new"
        file_list = benchmark_file_list(resume=resume)
        log.info(f"Number of files to process \t\t : {len(file_list)}")
        process_openrouter_batches(
            file_list,
            method=methods_to_run,
            batch_size=4,
            pause_seconds=100,
            prefix=args.tag,
        )
        log.info(f"\t\t\t Completed {len(file_list)} files → {OUT_DIR}")
# AM / MM / XY_AM / XY_MM: original Google routing and runs/ layout.
elif not is_directory:
    if args.mode.lower() == 'test':
        response = running_model(target_path)
        #return json.dumps(response["output"], indent=2, ensure_ascii=False)
        print(json.dumps(response["output"], indent=2, ensure_ascii=False))
        print(response['token_usage'])
    else:
        response = running_model(target_path)
        log.info(f'Performing Evaluation for \t : {response['file_path'].name}')
        ev = TableResultAdapter(response['file_path'].name, response['output']['tables'], response['output']['table_regions'], response['token_usage'],  args.tag+"_"+methods_to_run)
        ev()
        log.info(f' \t \t \t Processed File {response['file_path'].name} files') 
elif is_directory:  #Full folder
    file_list = [str(f) for f in target_path.iterdir() if f.is_file()]
    if args.data.lower() == 'new':
        folder_paths = [
            os.path.join(target_path, f) 
            for f in os.listdir(os.path.join(ROOT_DIR, 'runs')) ] 
        folder_paths = [f"{item}.xlsx" for item in folder_paths]
        file_list = list(set(file_list)-set(folder_paths))
    log.info(f'Number of files to process \t \t : {len(file_list)}')
    process_files_in_batches(file_list, method = methods_to_run, batch_size=4, pause_seconds=100, prefix = args.tag)
    
    # if isinstance(methods_to_run, list):
    #     process_files_in_batches(file_list, method = 'AM', batch_size=4, pause_seconds=100, prefix = args.tag)
    #     process_files_in_batches(file_list, method = 'MM', batch_size=4, pause_seconds=100,  prefix= args.tag)
    # else: # single method
    #     process_files_in_batches(file_list, method = methods_to_run, batch_size=4, pause_seconds=100, prefix = args.tag)
    log.info(f' \t \t \t Completed {len(file_list)} files') 

       

# Overall Performance for each method

# XLSX_FILE = Path('data/VEnron2_VEnron2_2_10_Book1.xlsx')

# response = run_agent(XLSX_FILE)

# if response:

#     ev = TableResultAdapter(response['file_path'].name, response['result'], response['token_usage'])   # Testing file name, response generated by the LLM,  prefic is optional

#     ev()
# else:
#     print('No Response from model')



