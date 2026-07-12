import os

# Get the directory where the project is running
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Define paths relative to the ROOT_DIR
DATA_DIR = os.path.join(ROOT_DIR, "data")
PROCESSED_DIR = os.path.join(ROOT_DIR, "processed")
CKPT_DIR = os.path.join(ROOT_DIR, "checkpoints")
RESULTS_DIR = os.path.join(ROOT_DIR, "test_results")
VIS_DIR = os.path.join(ROOT_DIR, "visualisations")
SPLIT_FILE = os.path.join(CKPT_DIR, "split.json")