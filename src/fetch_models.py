"""Download the base YOLO26 and SAM2.1 checkpoints into models/."""
import urllib.request

from config import MODELS_DIR, BASE_DET_MODEL, BASE_SEG_MODEL, SAM_CHECKPOINT, SAM_URL


def fetch_sam():
    path = MODELS_DIR / SAM_CHECKPOINT
    if path.exists():
        print(f"{SAM_CHECKPOINT} already at {path}")
        return
    print(f"Downloading {SAM_CHECKPOINT}")
    urllib.request.urlretrieve(SAM_URL, path)


def fetch_yolo(name):
    from ultralytics import YOLO
    path = MODELS_DIR / name
    if path.exists():
        print(f"{name} already at {path}")
        return
    print(f"Downloading {name}")
    YOLO(name).save(path)


if __name__ == "__main__":
    MODELS_DIR.mkdir(exist_ok=True)
    fetch_sam()
    fetch_yolo(BASE_DET_MODEL)  # only needed for training
    fetch_yolo(BASE_SEG_MODEL)  # only needed for training
