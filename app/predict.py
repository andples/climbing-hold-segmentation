from config import *
from ultralytics import YOLO
import numpy as np
import cv2
import os

DETECTION_IOU = 0.7

def detection_predict_test(show_labels=True, show_conf=True, save=True, image_dir=BASE_DIR / "test_images" / "climbing_walls"):
    model_path = BASE_DIR / "runs" / "train" / "weights" / "best.pt"
    model = YOLO(model_path)

    results = model.predict(
        source=image_dir,
        project=BASE_DIR / "runs",
        imgsz=1280,
        conf=0.5,
        iou=DETECTION_IOU,
        name="predict",
        exist_ok=True,
        show_labels=show_labels,
        show_conf=show_conf,
        save=save
    )
    return results

def single_image_detection_predict(image_path):
    model_path = BASE_DIR / "runs" / "train" / "weights" / "best.pt"
    model = YOLO(model_path)

    result = model.predict(
        source= image_path,
        project=BASE_DIR / "runs",
        name="predict",
        save=False,
        exist_ok=True,
        imgsz=1280,
        conf=0.5,
        iou=DETECTION_IOU,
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
        imgsz=1920,
        conf=0.3,
        name="predict",
        exist_ok=True,
        show_labels=show_labels,
        show_conf=False,
        show_boxes=False,
        save=save,
    )
    return 
        

if __name__ == "__main__":
    # detection_predict_test(show_conf=False, show_labels=False)
    # detection_predict_test(False, False, True, image_dir=BASE_DIR / "test_images" / "VolumeFinder")
    # detection_predict_test(False, False, True, image_dir=BASE_DIR / "test_images" / "HoldFinder")
    segmentation_hold_predict_test(test_dir=BASE_DIR / "test_images" / "climbing_walls")