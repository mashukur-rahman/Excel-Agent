#!/bin/bash

echo "=========================================="
echo " Starting Table Extraction Evaluation"
echo " Python Path: $(which python3)"
echo " Python Version: $(python3 --version)"
echo "=========================================="

# Run your evaluation command
echo " Runnning Table Extraction Evaluation using Adaptive Exploration Model"
# python3 test.py --directory ./dataset/ --method XY_MM --data old --tag xy_mm

echo " Runnning Table Extraction Evaluation using Multimodal Model"
# python3 test.py --directory ./dataset/ --method XY_AM --data old --tag xy_am

echo " Runnning Table Extraction Evaluation using Adaptive Model without XY CUT algorithm"
# python3 test.py --directory ./dataset/ --method AM --data old --tag am

echo " Runnning Table Extraction Evaluation using Multimodal Model without XY CUT algorithm"
# python3 test.py --directory ./dataset/ --method MM --data old --tag mm

echo " Calculating Total Performance of Adaptive Exploration Model with XY CUT"
#python3 evaluation.py  --method XY_AM

echo " Calculating Total Performance of Multimodal Model with XY CUT"
#python3 evaluation.py  --method XY_MM

echo " Calculating Total Performance of Adaptive Exploration Model without XY CUT"
#python3 evaluation.py  --method AM

echo " Calculating Total Performance of Multimodal  Model without XY CUT"
#python3 evaluation.py  --method MM


echo "=========================================="
echo " Evaluation Completed"
echo "=========================================="