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
from harness.utils.config import ROOT_DIR
from parser import parse_arguments

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# Same file set as Qwen AM (200 stems under QWEN_AM_RUNS/).
BENCH_STEMS_DIR = ROOT_DIR / "results" / "qwen" / "AM"
DATA_DIR = ROOT_DIR / "others" / "data"


def output_dir_for(method_arg: str) -> Path:
    """Results folder per method: AM -> QWEN_AM_RUNS, MM -> QWEN_MM_RUNS, XY_MM -> QWEN_XY_MM_RUNS."""
    return ROOT_DIR / "results" / "qwen" / method_arg


# Set after argument parsing (see below); functions read it at call time.
OUT_DIR = None


def doesFileExist(file):
    file_path = Path(file)
    if file_path.is_file():
        return True
    raise FileNotFoundError(f"The specified file does not exist: {file}")


def running_model(file):
    doesFileExist(file)
    log.info(f"Processing \t : {file}")
    return model.run_agent(file)


def benchmark_file_list(resume: bool):
    """Resolve QWEN_AM_RUNS stems to xlsx paths under data/."""
    if not BENCH_STEMS_DIR.is_dir():
        raise FileNotFoundError(f"Benchmark stem folder missing: {BENCH_STEMS_DIR}")
    stems = sorted(p.name for p in BENCH_STEMS_DIR.iterdir() if p.is_dir())
    # Result folders were saved with "'" replaced by "_" (e.g. "Post-id_s" for
    # "Post-id's.xlsx"). Map that sanitized name back to the real data file so
    # the ground-truth lookup (which uses the real name) still matches.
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


def process_files_in_batches(file_list, method, batch_size=4, pause_seconds=100, prefix=None):
    total_files = len(file_list)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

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

        if i + batch_size < total_files:
            log.info(
                "Batch completed. Pausing for %s seconds to avoid rate limits...",
                pause_seconds,
            )
            time.sleep(pause_seconds)


# Methods (variant token, optionally prefixed with XY_ for XY-cut):
#   AM   = text only,   codegen
#   MM   = multimodal,  deterministic extraction
#   MMCG = multimodal,  codegen
#   DET  = text only,   deterministic extraction
QWEN_EXTRA_METHODS = ("MMCG", "XY_MMCG", "DET", "XY_DET")
args = parse_arguments(extra_methods=QWEN_EXTRA_METHODS)
target_path = args.file if args.file else args.directory
is_directory = args.directory is not None
OUT_DIR = output_dir_for(args.method)
log.info(f"Root Directory \t\t: \t \t{ROOT_DIR}")
log.info(f"Qwen outputs → {OUT_DIR}")

methods_to_run = args.method
method = methods_to_run.split("_")
log.info(f"Method {method} , Args Method: {args.method}")

import model_qwen as model

use_xy = method[0] == "XY"
variant = method[1] if use_xy else method[0]
model.USE_XY_CUT = use_xy
model.USE_CODEGEN = variant in ("AM", "MMCG")
model.USE_VISION = variant in ("MM", "MMCG")
methods_to_run = variant
log.info(
    f"Flags → XY_CUT={model.USE_XY_CUT}, VISION={model.USE_VISION}, "
    f"CODEGEN={model.USE_CODEGEN}"
)


if not is_directory:
    if args.mode.lower() == "test":
        response = running_model(target_path)
        print(json.dumps(response["output"], indent=2, ensure_ascii=False))
        print(response["token_usage"])
    else:
        response = running_model(target_path)
        name = Path(response.get("file_path") or target_path).name
        if not str(name).endswith(".xlsx"):
            name = f"{Path(name).stem}.xlsx"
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
    # Directory mode: ignore the path contents; always use the QWEN_AM_RUNS
    # stem list from data/, writing into QWEN_{method}_RUNS/.
    resume = args.resume or args.data.lower() == "new"
    file_list = benchmark_file_list(resume=resume)
    log.info(f"Number of files to process \t\t : {len(file_list)}")
    process_files_in_batches(
        file_list,
        method=methods_to_run,
        batch_size=4,
        pause_seconds=100,
        prefix=args.tag,
    )
    log.info(f"\t\t\t Completed {len(file_list)} files → {OUT_DIR}")
