import os
import json
import time
import logging
import config
config.SET_XY_CUT = True   # Default
config.SET_VISION = False  # Reset to False
config.SET_CODEGEN = False # Reset to False
import pandas as pd
from pathlib import Path
from harness.metrics.tableEvaluation import TableResultAdapter
            #self, file_name, model_response, model_history = None, prefix =  None
# from AdaptiveModel import run_agent as AM
# from MultimodalModel import run_agent as MM
from harness.utils.config import ROOT_DIR





from parser import parse_arguments

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

#from config import API_KEY


# python3 test.py --file data.csv --all-methods --mode test | validation
# python3 test.py --directory ./dataset/ --method AM
# python3 test.py -f data.csv --method MM
def doesFileExist(file):
    file_path = Path(file)

    if file_path.is_file():
        return True
    else:
        raise FileNotFoundError(f"The specified file does not exist: {file}")

def running_model(file ):
    doesFileExist(file)
    log.info(f'Processing \t : {file}')
    return model.run_agent(file)
    # if method == 'AM':
    #     return AM(file)
    # elif method == 'MM':
    #     return MM(file)
    # else:
    #     raise ValueError(f"Invalid or unsupported method provided: '{method}'")



def process_files_in_batches(file_list, method , batch_size=4, pause_seconds=100, prefix = None):
    total_files = len(file_list)
    
    for i in range(0, total_files, batch_size):
        batch = file_list[i:i + batch_size]
        
        print(f"\n--- Processing batch {i // batch_size + 1} ({len(batch)} files) ---")
        for file_path in batch:
            response = running_model(file_path )
            filename = str(Path(file_path).stem)+".xlsx"
            log.info(f'Performing Evaluation for \t : {filename}')
            ev = TableResultAdapter(filename, response['output']['tables'], response['output']['table_regions'],  response['token_usage'], prefix+"_"+method)
            ev()
            

        
        # If there are still files remaining, pause to respect rate limits
        if i + batch_size < total_files:
            log.info(f"Batch completed. Pausing for {pause_seconds} seconds to avoid rate limits...")
            time.sleep(pause_seconds)


args = parse_arguments()
target_path = args.file if args.file else args.directory
is_directory = args.directory is not None
log.info(f"Root Directory \t\t: \t \t{ROOT_DIR}")
# if args.all_methods:
#     methods_to_run = ["AM", "MM"]
# else:
#     methods_to_run = args.method
methods_to_run = args.method
method = methods_to_run.split('_')
# log.info(f'XY {config.SET_XY_CUT}, \t Adpative Model: {config.SET_CODEGEN}, \t Multimodal {config.SET_VISION}')

log.info(f'Method {method} , Args Method: {args.method}')

import model
    

if method[0] == 'XY':
    model.USE_XY_CUT = True
    model.USE_CODEGEN = (method[1] == 'AM')
    model.USE_VISION = (method[1] == 'MM')
    methods_to_run = method[1]
else:
    model.USE_XY_CUT = False
    model.USE_CODEGEN = (method[0] == 'AM')
    model.USE_VISION = (method[0] == 'MM')
    methods_to_run = method[0]





# Design for single file
if not is_directory:
    if args.mode.lower() == 'test':
        response = running_model(target_path)
        #return json.dumps(response["output"], indent=2, ensure_ascii=False)
        print(json.dumps(response["output"], indent=2, ensure_ascii=False))
        print(response['token_usage'])
    else:
        response = running_model(target_path)
        log.info(f'Performing Evaluation for \t : {response['file_path'].name}')
        ev = TableResultAdapter(response['file_path'].name, response['output']['tables'], response['output']['table_regions'], response['token_usage'],  args.tag+"_"+methods_to_run)
        ev()
        log.info(f' \t \t \t Processed File {response['file_path'].name} files') 
elif is_directory:  #Full folder
    file_list = [str(f) for f in target_path.iterdir() if f.is_file()]
    if args.data.lower() == 'new':
        folder_paths = [
            os.path.join(target_path, f) 
            for f in os.listdir(os.path.join(ROOT_DIR, 'runs')) ] 
        folder_paths = [f"{item}.xlsx" for item in folder_paths]
        file_list = list(set(file_list)-set(folder_paths))
    log.info(f'Number of files to process \t \t : {len(file_list)}')
    process_files_in_batches(file_list, method = methods_to_run, batch_size=4, pause_seconds=100, prefix = args.tag)
    
    # if isinstance(methods_to_run, list):
    #     process_files_in_batches(file_list, method = 'AM', batch_size=4, pause_seconds=100, prefix = args.tag)
    #     process_files_in_batches(file_list, method = 'MM', batch_size=4, pause_seconds=100,  prefix= args.tag)
    # else: # single method
    #     process_files_in_batches(file_list, method = methods_to_run, batch_size=4, pause_seconds=100, prefix = args.tag)
    log.info(f' \t \t \t Completed {len(file_list)} files') 

       

# Overall Performance for each method

# XLSX_FILE = Path('data/VEnron2_VEnron2_2_10_Book1.xlsx')

# response = run_agent(XLSX_FILE)

# if response:

#     ev = TableResultAdapter(response['file_path'].name, response['result'], response['token_usage'])   # Testing file name, response generated by the LLM,  prefic is optional

#     ev()
# else:
#     print('No Response from model')



