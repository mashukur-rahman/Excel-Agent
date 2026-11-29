import json
import pandas as pd
from pathlib import Path
from harness.utils.helper import dict2dataframe
from harness.utils.config import ROOT_DIR
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

class GroundTruth:

    def __init__(self, file_name):
        self.file_name = Path(file_name)  #Uploaded File
        self.ground_truth_file = ROOT_DIR / 'ground_truth' / f"{self.file_name.stem}.json" #Porbable ground truth file



    def find_file(self, actual_table = None):
        if actual_table is not None: # Hard Coded value, if the file doesn't exist in the dataset
            return actual_table

        flag = 0
        file_path = ROOT_DIR / 'ground_truth' /'Tablesense'/'tablesense_annotations.jsonl'

        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                    
                record = json.loads(line)
                
                # Check if the file exists

                KEY = str(self.file_name)
                if record.get('original_file') == KEY  or record.get('clean_file') ==  KEY:
                    flag = 1
                    return record.get('table_regions')  #Return Number of tables
        if flag == 0:
            log.info(f'Table Regions not found in TableSense Annotaions file for \t : {KEY}')            
        return []  #Groun Truth Not Found
    
    def does_ground_truth_exist(self, f =  None):
        # if f is not None:
        #     file_path = f
        # else:
        #     file_path = ROOT_DIR / 'ground_truth' / self.file_name.stem+'.json'
        #print(type(f))
        self.ground_truth_file = self.ground_truth_file if f is None else f
        #print(self.ground_truth_file)
   

        return True if self.ground_truth_file.exists() else False
    


        


    def ground_truth_of_table_regions(self):
        tt = self.find_file()
        return tt

    
    def get_ground_truth_tables(self, actual = None):
        if not self.does_ground_truth_exist(actual):
            log.info(f'No JSON ground truth exist file name {actual}')
            return None
        true_tables = []
        log.info(f'ground Truth file \t: {self.ground_truth_file}')
        with open(self.ground_truth_file, 'r', encoding='utf-8') as file:
            data = json.load(file)

        return dict2dataframe(data) ### Returning as dataframes inside a list
        

        

        



            


    

