import os
from dotenv import load_dotenv


load_dotenv()

API_KEY = os.environ.get("GOOGLE_API_KEY")
OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')
OPENAI_MODEL = os.environ.get('OPENAI_MODEL')
# Ablation switches — flip these for experiments; pipeline stays intact.
# False → no empty-row/col splits; each sheet is one content bounding box.
SET_XY_CUT = True
# False → text+style only (no sheet maps, peek snapshots, or codegen header images).
SET_VISION = False  
# True  -> LLM writes extract_all() then exec (current core path).
# False -> deterministic extractor uses detection params only (ablation).
SET_CODEGEN = False