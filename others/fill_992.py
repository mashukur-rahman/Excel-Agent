"""Fill the one missing workbook (992) into every 199-file result folder.

Qwen agent configs already have 200 files. This covers Gemini agent + baselines
and OpenAI agent (not openai6_AM_RUNS).
"""
from __future__ import annotations

import logging
import os
import sys
import traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("PYTHONUTF8", "1")

from harness.utils.config import ROOT_DIR
from harness.metrics.tableEvaluation import TableResultAdapter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("fill_992")

FILE = ROOT_DIR / "others" / "data" / "VEnron2_VEnron2_992_1_jun_BC_PMALOG.xlsx"
STEM = FILE.stem
FILENAME = FILE.name

# (save_root, prefix, provider, method_token)
# method_token is AM / MM / DET / MMCG / XY_AM / XY_MM / XY_DET / XY_MMCG / MD / PYXL
JOBS = [
    # Gemini agent (Google direct for the original four)
    (ROOT_DIR / "results" / "gemini" / "AM", "run1_AM", "gemini_google", "AM"),
    (ROOT_DIR / "results" / "gemini" / "MM", "run1_xy_MM", "gemini_google", "MM"),
    (ROOT_DIR / "results" / "gemini" / "XY_AM", "run1_xy_AM", "gemini_google", "XY_AM"),
    (ROOT_DIR / "results" / "gemini" / "XY_MM", "run1_xy_MM", "gemini_google", "XY_MM"),
    # Gemini agent (OpenRouter for the later four)
    (ROOT_DIR / "results" / "gemini" / "DET", "gemini_det_DET", "gemini_or", "DET"),
    (ROOT_DIR / "results" / "gemini" / "MMCG", "gemini_mmcg_MMCG", "gemini_or", "MMCG"),
    (ROOT_DIR / "results" / "gemini" / "XY_DET", "gemini_xy_det_DET", "gemini_or", "XY_DET"),
    (ROOT_DIR / "results" / "gemini" / "XY_MMCG", "gemini_xy_mmcg_MMCG", "gemini_or", "XY_MMCG"),
    # Gemini baselines
    (ROOT_DIR / "results" / "baselines" / "gemini" / "MD", "md_bench", "baseline_md", "MD"),
    (ROOT_DIR / "results" / "baselines" / "gemini" / "PYXL", "raw_bench", "baseline_pyxl", "PYXL"),
    # OpenAI agent (OpenRouter)
    (ROOT_DIR / "results" / "openai" / "AM", "openai_am_AM", "openai", "AM"),
    (ROOT_DIR / "results" / "openai" / "MM", "mm_MM", "openai", "MM"),
    (ROOT_DIR / "results" / "openai" / "DET", "openai_det_DET", "openai", "DET"),
    (ROOT_DIR / "results" / "openai" / "MMCG", "openai_mmcg_MMCG", "openai", "MMCG"),
    (ROOT_DIR / "results" / "openai" / "XY_AM", "run1_AM", "openai", "XY_AM"),
    (ROOT_DIR / "results" / "openai" / "XY_MM", "run1_MM", "openai", "XY_MM"),
    (ROOT_DIR / "results" / "openai" / "XY_DET", "openai_xy_det_DET", "openai", "XY_DET"),
    (ROOT_DIR / "results" / "openai" / "XY_MMCG", "openai_xy_mmcg_MMCG", "openai", "XY_MMCG"),
]


def already_done(save_root: Path) -> bool:
    folder = save_root / STEM
    return folder.is_dir() and any(folder.glob("*.json"))


def apply_flags(mod, method: str):
    parts = method.split("_")
    use_xy = parts[0] == "XY"
    variant = parts[1] if use_xy else parts[0]
    mod.USE_XY_CUT = use_xy
    mod.USE_CODEGEN = variant in ("AM", "MMCG")
    mod.USE_VISION = variant in ("MM", "MMCG")
    return variant


def run_gemini_google(method: str):
    import model as mod

    apply_flags(mod, method)
    mod.GEMINI_BASE_URL = None
    mod.GEMINI_API_KEY = None
    mod.GEMINI_MODEL = "gemini-3.1-flash-lite"
    return mod.run_agent(str(FILE))


def run_gemini_or(method: str):
    from config import QWEN_API_KEY, QWEN_BASE_URL, OPENROUTER_GEMINI_MODEL
    import model as mod

    if not QWEN_API_KEY:
        raise RuntimeError("Missing OpenRouter key (QWEN_API_KEY / OPENROUTER_API_KEY)")
    apply_flags(mod, method)
    mod.GEMINI_MODEL = OPENROUTER_GEMINI_MODEL
    mod.GEMINI_API_KEY = QWEN_API_KEY
    mod.GEMINI_BASE_URL = QWEN_BASE_URL
    return mod.run_agent(str(FILE))


def run_openai(method: str):
    from config import QWEN_API_KEY, QWEN_BASE_URL, OPENROUTER_OPENAI_MODEL
    import model_openai as mod

    if not QWEN_API_KEY:
        raise RuntimeError("Missing OpenRouter key (QWEN_API_KEY / OPENROUTER_API_KEY)")
    apply_flags(mod, method)
    mod.OPENAI_API_KEY = QWEN_API_KEY
    mod.OPENAI_MODEL = OPENROUTER_OPENAI_MODEL
    mod.OPENAI_BASE_URL = QWEN_BASE_URL
    return mod.run_agent(str(FILE))


def save_agent(response, save_root: Path, prefix: str):
    tables = (response.get("output") or {}).get("tables") or {}
    if isinstance(tables, dict) and "format" in tables:
        tables = tables["format"]
    if not isinstance(tables, dict):
        tables = {}
    regions = (response.get("output") or {}).get("table_regions") or []
    usage = response.get("token_usage") or []
    ev = TableResultAdapter(
        FILENAME, tables, regions, usage, prefix, save_root=save_root
    )
    ev()


def run_md():
    import markdown_benchmark as md

    md.PROVIDER = "gemini"
    sheets = md.load_sheets_raw(str(FILE))
    results, usage = md.analyze_workbook(sheets)
    usage = [md.to_usage_record(usage, node="detect_tables", attempt=0)]
    return md.to_table_dict(results), md.results_to_regions(results), usage


def run_pyxl():
    import rawextract_benchmark as raw

    raw.PROVIDER = "gemini"
    results, usage = raw.analyze_workbook(str(FILE))
    usage = [raw.to_usage_record(usage, node="detect_tables", attempt=0)]
    return raw.to_table_dict(results), raw.results_to_regions(results), usage


def main():
    if not FILE.is_file():
        raise FileNotFoundError(FILE)

    ok, skipped, failed = [], [], []
    for save_root, prefix, provider, method in JOBS:
        if already_done(save_root):
            log.info("SKIP %s (already has %s)", save_root.name, STEM)
            skipped.append(save_root.name)
            continue
        log.info("RUN  %s ← %s / %s", save_root.name, provider, method)
        try:
            if provider == "gemini_google":
                save_agent(run_gemini_google(method), save_root, prefix)
            elif provider == "gemini_or":
                save_agent(run_gemini_or(method), save_root, prefix)
            elif provider == "openai":
                save_agent(run_openai(method), save_root, prefix)
            elif provider == "baseline_md":
                tables, regions, usage = run_md()
                TableResultAdapter(
                    FILENAME, tables, regions, usage, prefix, save_root=save_root
                )()
            elif provider == "baseline_pyxl":
                tables, regions, usage = run_pyxl()
                TableResultAdapter(
                    FILENAME, tables, regions, usage, prefix, save_root=save_root
                )()
            else:
                raise ValueError(provider)
            if not already_done(save_root):
                raise RuntimeError("run finished but no JSON was saved")
            log.info("OK   %s", save_root.name)
            ok.append(save_root.name)
        except Exception as exc:
            log.error("FAIL %s → %s", save_root.name, exc)
            traceback.print_exc()
            failed.append((save_root.name, str(exc)))

    log.info("Done: ok=%d skipped=%d failed=%d", len(ok), len(skipped), len(failed))
    for name, err in failed:
        log.info("  failed %s: %s", name, err)


if __name__ == "__main__":
    main()
