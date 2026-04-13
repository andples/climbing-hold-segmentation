from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
SAM_DIR = BASE_DIR / "segment_anything"
INDIVIDUAL_HOLD_DIR = BASE_DIR / "individual_holds"
DETECTION_DATASET_DIR = BASE_DIR / "dataset"
SEG_DATASET_DIR = BASE_DIR / "seg-dataset"


MODELS = ["yolo26l.pt", "yolo26l-seg.pt", "sam2.1_hiera_s.yaml"]
# MODELS = ["yolov8m.pt", "yolov8m-seg.pt", "sam2.1_hiera_s.yaml"]
MAIN_MODEL = MODELS[0]
SEG_MODEL = MODELS[1]
SAM_MODEL = MODELS[2]


SEG_DATASET_IMAGE_PATH = SEG_DATASET_DIR / "all" / "images"
SEG_DATASET_LABEL_PATH = SEG_DATASET_DIR / "all" / "labels"


def simple_ui(choice_dict):
    while True:
        for i, choice in choice_dict.items():
            print(f"{i} : {choice}")
        print()
        uinp = input("Choice: ")
        choice_dict(i)
