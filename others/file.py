import shutil
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.utils.config import DATA_DIR, GROUND_TRUTH_DIR, ROOT_DIR

# --- 1. Define your flat directory paths ---
json_dir = GROUND_TRUTH_DIR  # Update to your JSON folder
xlsx_dir = DATA_DIR  # Update to your Excel folder
temp_dir = Path(ROOT_DIR, 'others', 'temp')  # Location to store

if temp_dir.exists():
  shutil.rmtree(temp_dir)
  print(f"🗑️ Deleted existing directory: {temp_dir}")

# Ensure the 'temp' destination directory exists
temp_dir.mkdir(parents=True, exist_ok=True)


# --- 2. Find all matching .json files directly in the folder ---
copied_count = 0

# --- 2. Iterate through each .json file ---
for json_file in json_dir.glob("*.json"):
  # Get the filename without extension (e.g., 'Book1' from 'Book1.json')
  stem = json_file.stem

  # Build the path for the corresponding .xlsx file
  xlsx_file = xlsx_dir / f"{stem}.xlsx"

  # --- 3. Check if matching .xlsx exists and copy ---
  if xlsx_file.exists():
    dest_path = temp_dir / xlsx_file.name
    shutil.copy2(xlsx_file, dest_path)

    print(f"✅ Copied: {xlsx_file.name} -> temp/")
    copied_count += 1
  else:
    print(f"⚠️ No matching .xlsx found for: {stem}.xlsx")
print(f"\n🎉 Finished! Successfully copied {copied_count} files to 'temp'.")