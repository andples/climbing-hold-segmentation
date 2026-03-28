from config import *
from ultralytics import YOLO
import os

def predict_1(show_labels=True, show_conf=True):
    model_path = BASE_DIR / "runs" / "train" / "weights" / "best.pt"
    model = YOLO(model_path)

    results = model.predict(
        source=BASE_DIR / "test_images",
        project=BASE_DIR / "runs",
        imgsz=640,
        conf=0.25,
        name="predict",
        exist_ok=True,
        show_labels=show_labels,
        show_conf=show_conf,
        save=True
    )

    return results
