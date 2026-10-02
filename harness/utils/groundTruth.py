import json
import pandas as pd
from pathlib import Path
from harness.utils.helper import dict2dataframe
from harness.utils.config import ROOT_DIR

class GroundTruth:

    def __init__(self, file_name):
        self.file_name = Path(file_name)  #Uploaded File
        self.ground_truth_file = ROOT_DIR / 'ground_truth' / f"{self.file_name.stem}.json" #Porbable ground truth file
        print('Hello')
        print(self.ground_truth_file)

    def find_file(self, actual_table = None):
        if actual_table is not None: # Hard Coded value, if the file doesn't exist in the dataset
            return actual_table


        file_path = ROOT_DIR / 'ground_truth' /'Tablesense'/'tablesense_annotations.jsonl'
        print(self.file_name)
        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                    
                record = json.loads(line)
                
                # Check if the file exists

    
                if record.get('original_file') == str(self.file_name) or record.get('clean_file') ==  str(self.file_name):
      
                    return len(record.get('table_regions'))  #Return Number of tables
                    
        return 0  #Groun Truth Not Found
    
    def does_ground_truth_exist(self, f =  None):
        # if f is not None:
        #     file_path = f
        # else:
        #     file_path = ROOT_DIR / 'ground_truth' / self.file_name.stem+'.json'
        #print(type(f))
        self.ground_truth_file = self.ground_truth_file if f is None else f
        #print(self.ground_truth_file)
   

        return True if self.ground_truth_file.exists() else False
    


        


    def number_of_tables(self):
        tt = self.find_file()
        if tt > 0:
            return tt
        else:
            return 0
    
    def get_ground_truth_tables(self, actual = None):
        if not self.does_ground_truth_exist(actual):
            return None
        true_tables = []
        with open(self.ground_truth_file, 'r') as file:
            data = json.load(file)

        return dict2dataframe(data) ### Returning as dataframes inside a list
        

        

        



            


    

