import os
from dotenv import load_dotenv


load_dotenv()

API_KEY = os.environ.get("GOOGLE_API_KEY")
OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')
OPENAI_MODEL = os.environ.get('OPENAI_MODEL')

# Qwen via OpenRouter (OpenAI-compatible). Set QWEN_API_KEY (or OPENROUTER_API_KEY).
QWEN_API_KEY = os.environ.get("QWEN_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
QWEN_MODEL = os.environ.get("QWEN_MODEL", "qwen/qwen3.7-flash")
QWEN_BASE_URL = os.environ.get("QWEN_BASE_URL", "https://openrouter.ai/api/v1")

# OpenAI model through OpenRouter (reuses the QWEN_API_KEY / QWEN_BASE_URL above).
# Used by test_openai.py; model_openai.py still talks to OpenAI directly by default.
OPENROUTER_OPENAI_MODEL = os.environ.get("OPENROUTER_OPENAI_MODEL", "openai/gpt-4o-mini")

# OpenAI MD/PYXL one-shot baselines. Full-workbook dumps need the ~1M-token
# GPT-6 Luna window; the agent grid stays on OPENROUTER_OPENAI_MODEL.
OPENROUTER_OPENAI_BASELINE_MODEL = os.environ.get(
    "OPENROUTER_OPENAI_BASELINE_MODEL", "openai/gpt-6-luna"
)

# Same Gemini model as model.py (gemini-3.1-flash-lite), OpenRouter slug.
# Used only when a runner sets model.GEMINI_BASE_URL. Direct Google calls are unchanged.
OPENROUTER_GEMINI_MODEL = os.environ.get(
    "OPENROUTER_GEMINI_MODEL", "google/gemini-3.1-flash-lite"
)
# Ablation switches — flip these for experiments; pipeline stays intact.
# False → no empty-row/col splits; each sheet is one content bounding box.
SET_XY_CUT = True
# False → text+style only (no sheet maps, peek snapshots, or codegen header images).
SET_VISION = False  
# True  -> LLM writes extract_all() then exec (current core path).
# False -> deterministic extractor uses detection params only (ablation).
SET_CODEGEN = False