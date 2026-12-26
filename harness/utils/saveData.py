import os
import json
from pathlib import Path
from datetime import datetime
from harness.utils.config import ROOT_DIR



class Save2File():
    #Create Folder name runs if there is not any


    def __init__(self, root_dir=None):
       
        # current_file = Path(__file__).resolve()
        self.root_dir = Path(root_dir) if root_dir is not None else (ROOT_DIR / 'results' / 'runs')
        self.root_dir.mkdir(parents= True, exist_ok= True)
        
        

    def makeFileDirectory(self, file):
        self.folder_path = self.root_dir/ Path(file).stem
        self.folder_path.mkdir(parents=True, exist_ok=True)

    def createNewFile(self, file, data: dict, prefix = None):
        prefix = 'regular' if prefix is None else prefix

        self.makeFileDirectory(file)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_filename = f"{prefix}_response_{timestamp}.json"
        file_path = self.folder_path / json_filename
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        print(f'Response saved into {self.folder_path}')

    def __call__(self, file, data: dict, prefix = 'full'):
        self.createNewFile(file, data, prefix)





