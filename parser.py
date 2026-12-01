import argparse
from pathlib import Path




def parse_arguments(extra_methods=()):
    """extra_methods: additional --method values a specific runner supports
    (e.g. test_qwen.py). Default callers are unaffected."""
    parser = argparse.ArgumentParser(
        description="Process files or directories using AM, MM, or both methods."
    )
    
    # 1. Input source: Mutually exclusive group so the user provides either a single file or a directory
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "-f", "--file", 
        type=Path, 
        help="Path to a single input file."
    )
    input_group.add_argument(
        "-d", "--directory", 
        type=Path, 
        help="Path to a directory containing input files."
    )
    
    # 2. Method selection: Allow choosing both, or a specific single method
    method_group = parser.add_mutually_exclusive_group(required=True)
    method_group.add_argument(
        "--all-methods", 
        action="store_true", 
        help="Run both AM and MM methods."
    )
    method_group.add_argument(
        "--method", 
        choices=["XY_AM", "XY_MM", "AM", "MM", *extra_methods], 
        help="Run a single specified method (AM or MM) with or without XY cut."
    )
    parser.add_argument(
            "--mode",
            choices=["test", "validation", 'Test', 'Validation'],
            default="validation",  # Optional: remove or change if you want it to be strictly required
            help="Specify the mode: 'test' or 'validation' (default: test)."
        )
    parser.add_argument(
            "--data",
            choices=["new", "old", 'New', 'Old'],
            default="old",  # Optional: remove or change if you want it to be strictly required
            help="are the ground truths newly added?"
        )
    parser.add_argument(
         "--tag", type=str,
         default= 'run',
         help="An title prefix for JSON response.")
    parser.add_argument(
        "--resume", action="store_true",
        help="Directory runs: skip files that already have a result folder "
             "(same as --data new).")
    return parser.parse_args()