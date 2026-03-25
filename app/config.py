from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
print(BASE_DIR)
MODELS_DIR = BASE_DIR / "models"

MODELS = ["yolov8m.pt", "yolov8m-seg.pt"]