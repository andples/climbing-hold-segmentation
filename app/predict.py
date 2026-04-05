from config import *
from ultralytics import YOLO
import numpy as np
import cv2
import os

def predict_1(show_labels=True, show_conf=True):
    model_path = BASE_DIR / "runs" / "train" / "weights" / "best.pt"
    model = YOLO(model_path)

    results = model.predict(
        source=BASE_DIR / "test_images" / "climbing_walls",
        project=BASE_DIR / "runs",
        imgsz=640,
        conf=0.35,
        name="predict",
        exist_ok=True,
        show_labels=show_labels,
        show_conf=show_conf,
        save=True
    )

    return results



def predict_2(show_labels=True, show_conf=True):
    model_path = BASE_DIR / "runs-seg" / "train" / "weights" / "best.pt"
    model = YOLO(model_path)

    results = model.predict(
        source=BASE_DIR / "test_images" / "holds",
        project=BASE_DIR / "runs-seg",
        imgsz=1920,
        conf=0.2,
        name="predict",
        exist_ok=True,
        show_labels=show_labels,
        show_conf=False,
        save=True
    )
    for i, result in enumerate(results):
        print(result.boxes)
        

if __name__ == "__main__":
    predict_2()
    # predict_1(False, False)
