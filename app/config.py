from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"

import os
os.environ["YOLO_CONFIG_DIR"] = str(MODELS_DIR)

SAM_DIR = BASE_DIR / "segment_anything"
INDIVIDUAL_HOLD_DIR = BASE_DIR / "individual_holds"
DETECTION_DATASET_DIR = BASE_DIR / "dataset"
SEG_DATASET_DIR = BASE_DIR / "seg-dataset"
WEIGHTS_DIR = BASE_DIR / "best_weights"

MODELS = ["yolo26l.pt", "yolo26l-seg.pt", "sam2.1_hiera_s.yaml"]
MAIN_MODEL = MODELS[0]
SEG_MODEL = MODELS[1]
SAM_MODEL = MODELS[2]

SEG_DATASET_IMAGE_PATH = SEG_DATASET_DIR / "all" / "images"
SEG_DATASET_LABEL_PATH = SEG_DATASET_DIR / "all" / "labels"

BEST_WEIGHT_DET = WEIGHTS_DIR / "detection_best.pt"
BEST_WEIGHT_SEG = WEIGHTS_DIR / "segmentation_best.pt"