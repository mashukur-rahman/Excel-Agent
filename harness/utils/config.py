from pathlib import Path

# harness/utils/config.py -> repository root
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "others" / "data"
GROUND_TRUTH_DIR = ROOT_DIR / "others" / "ground_truth"
RESULTS_DIR = ROOT_DIR / "results"

_AGENT_CONFIGS = {
    "DET", "AM", "MM", "MMCG", "XY_DET", "XY_AM", "XY_MM", "XY_MMCG",
}


def resolve_result_dir(method: str) -> Path:
    """Map the old method name to the reorganized results folder."""
    key = method.strip()
    upper = key.upper()
    if upper in ("MD",):
        return RESULTS_DIR / "baselines" / "gemini" / "MD"
    if upper == "PYXL":
        return RESULTS_DIR / "baselines" / "gemini" / "PYXL"
    if upper == "OPENAI":
        return RESULTS_DIR / "openai" / "AM"
    if upper.startswith("QWEN_"):
        rest = upper[5:]
        if rest in ("MD", "PYXL"):
            return RESULTS_DIR / "baselines" / "qwen" / rest
        return RESULTS_DIR / "qwen" / rest
    if upper.startswith("OPENAI_"):
        rest = upper[7:]
        if rest in ("MD", "PYXL"):
            return RESULTS_DIR / "baselines" / "openai" / rest
        return RESULTS_DIR / "openai" / rest
    if upper in _AGENT_CONFIGS or key in _AGENT_CONFIGS:
        return RESULTS_DIR / "gemini" / upper
    return RESULTS_DIR / "gemini" / key
