import json
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "agent",
    "excel_extraction_agent_(with_xy_cut_algo_and_detection_sub_agent).py",
)
agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)

src = Path("data\VEnron2_VEnron2_15_10_STOR9791.xlsx")
state = agent.run_agent(str(src.resolve()))

out = Path("agent_output") / f"{src.stem}.json"
out.parent.mkdir(exist_ok=True)
out.write_text(
    json.dumps(state["result"], indent=2, ensure_ascii=False, default=str),
    encoding="utf-8",
)

print("success:", state["success"])
print("errors:", state["errors"])
print("wrote:", out)