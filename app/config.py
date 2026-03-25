from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

MODELS = ["yolov8m.pt", "yolov8m-seg.pt"]
MAIN_MODEL = MODELS[0]
SEG_MODEL = MODELS[1]