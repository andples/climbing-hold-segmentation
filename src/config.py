"""Shared paths and settings. All paths are relative to the repository root."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = ROOT / "models"          # downloaded base models (gitignored)
WEIGHTS_DIR = ROOT / "weights"        # our fine-tuned weights
DATA_DIR = ROOT / "data"              # datasets (gitignored, see README)
IMAGES_DIR = ROOT / "images"          # example input images
RUNS_DIR = ROOT / "runs"              # training / prediction outputs (gitignored)

os.environ.setdefault("YOLO_CONFIG_DIR", str(MODELS_DIR))

DETECTION_DATASET_DIR = DATA_DIR / "detection"
SEG_DATASET_DIR = DATA_DIR / "segmentation"
SEG_DATASET_IMAGE_PATH = SEG_DATASET_DIR / "all" / "images"
SEG_DATASET_LABEL_PATH = SEG_DATASET_DIR / "all" / "labels"

BASE_DET_MODEL = "yolo26l.pt"
BASE_SEG_MODEL = "yolo26l-seg.pt"
SAM_CHECKPOINT = "sam2.1_hiera_small.pt"
SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"  # resolved inside the sam2 package
SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt"

DET_WEIGHTS = WEIGHTS_DIR / "detection.pt"
SEG_WEIGHTS = WEIGHTS_DIR / "segmentation.pt"

WALLS_DIR = IMAGES_DIR / "walls"


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
