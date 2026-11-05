from pathlib import Path

# This dynamically finds the root directory (parent of harness/)
ROOT_DIR = Path(__file__).resolve().parent.parent.parent

print(ROOT_DIR)