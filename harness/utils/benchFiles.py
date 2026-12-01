import json
from pathlib import Path

from harness.utils.config import ROOT_DIR


def record_failure(failures_path, file_path, exc):
    """Append one failed file to a JSONL log.

    Keep the log outside the *_RUNS folders: the evaluators treat every
    entry inside those folders as a result folder.
    """
    if failures_path is None:
        return
    entry = {"file": Path(file_path).name, "error": f"{type(exc).__name__}: {exc}"}
    with open(failures_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def ground_truth_benchmark_files(data_dir=None, gt_dir=None):
    """Data workbooks for every ground-truth JSON (the 200-file benchmark set).

    Ground-truth names, data names, and result folder names all use the real
    filename (apostrophes included), so each stem maps straight to data/<stem>.xlsx.
    Raises if any ground-truth stem has no matching workbook.
    """
    data_dir = Path(data_dir) if data_dir else ROOT_DIR / "data"
    gt_dir = Path(gt_dir) if gt_dir else ROOT_DIR / "ground_truth"

    stems = sorted(p.stem for p in gt_dir.glob("*.json"))
    files = [data_dir / f"{stem}.xlsx" for stem in stems]

    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} ground-truth stems have no workbook in {data_dir}: {missing[:5]}"
        )
    return files
