from config import *
from ultralytics import YOLO
import numpy as np
import cv2
import os

def detection_predict_test(show_labels=True, show_conf=True, save=True):
    model_path = BASE_DIR / "runs" / "train" / "weights" / "best.pt"
    model = YOLO(model_path)

    results = model.predict(
        source=BASE_DIR / "test_images" / "climbing_walls",
        project=BASE_DIR / "runs",
        imgsz=608,
        conf=0.2,
        name="predict",
        exist_ok=True,
        show_labels=show_labels,
        show_conf=show_conf,
        save=save
    )
    return results

def single_image_detection_predict(image_path, show_labels=True, show_conf=True, save=True):
    model_path = BASE_DIR / "runs" / "train" / "weights" / "best.pt"
    model = YOLO(model_path)

    result = model.predict(
        source= image_path,
        project=BASE_DIR / "runs",
        imgsz=608,
        name="predict",
        exist_ok=True,
        show_labels=show_labels,
        show_conf=show_conf,
        save=save,
        conf=0.05,
        iou=0.2,
        augment=True,
        max_det=500,
    )
    return result[0]


def segmentation_hold_predict_test(show_labels=True, show_conf=True, save=True, test_dir=None):
    model_path = BASE_DIR / "runs-seg" / "train" / "weights" / "best.pt"
    model = YOLO(model_path)

    if test_dir:
        source = test_dir
    else:
        source = BASE_DIR / "test_images" / "holds" 

    results = model.predict(
        source=source,
        project=BASE_DIR / "runs-seg",
        imgsz=608,
        conf=0.5,
        name="predict",
        exist_ok=True,
        show_labels=show_labels,
        show_conf=False,
        show_boxes=False,
        save=save,
    )
    return 
        

if __name__ == "__main__":
    segmentation_hold_predict_test(test_dir=BASE_DIR / "test_images" / "climbing_walls")