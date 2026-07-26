import os

# Get the directory where the project is running
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_device(preference="auto"):
    """Pick the best available device: CUDA, then Apple MPS, then CPU.

    MPS makes local PTv3 training viable on a Mac (roughly 1.6x faster than CPU
    here). Pass an explicit device to override if an op turns out to be
    unsupported on this backend.
    """
    import torch

    if preference and preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# Define paths relative to the ROOT_DIR
DATA_DIR = os.path.join(ROOT_DIR, "data")
PROCESSED_DIR = os.path.join(ROOT_DIR, "processed")
CKPT_DIR = os.path.join(ROOT_DIR, "checkpoints")
RESULTS_DIR = os.path.join(ROOT_DIR, "test_results")
VIS_DIR = os.path.join(ROOT_DIR, "visualisations")
SPLIT_FILE = os.path.join(CKPT_DIR, "split.json")