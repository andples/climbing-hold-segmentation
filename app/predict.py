from config import *
from ultralytics import YOLO
import numpy as np
import cv2
import os

DETECTION_IOU = 0.7

def detection_predict_test(show_labels=True, show_conf=True, save=True,
                           image_dir=BASE_DIR / "test_images" / "climbing_walls", 
                           weights=BASE_DIR / "runs" / "train" / "weights" / "best.pt"):
    model_path = weights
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

def single_image_detection_predict(image_path, 
                                   weights=BASE_DIR / "runs" / "train" / "weights" / "best.pt"):
    model_path = weights
    model = YOLO(model_path)
    result = model.predict(
        source=image_path,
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

def segmentation_hold_predict_test(show_labels=True, show_conf=True, save=True, test_dir=None, 
    batch=None, weights=BASE_DIR / "runs-seg" / "train" / "weights" / "best.pt", imgsz=640):
    model_path = weights
    model = YOLO(model_path)

    if test_dir:
        source = test_dir
    else:
        source = BASE_DIR / "test_images" / "climbing_walls" 

    if batch is None:
        batch = 1
    
    results = model.predict(
        source=source,
        project=BASE_DIR / "runs-seg",
        imgsz=imgsz,
        name="predict",
        exist_ok=True,
        show_labels=show_labels,
        show_conf=False,
        show_boxes=False,
        save=save,
        batch=batch,
        conf=0.5,
        max_det=500,
    )
    return 

def model_test(model_path, yaml_path, split='test'):
    model = YOLO(model_path)
    if 'seg' in str(model_path):
        proj = BASE_DIR / 'runs-seg'
        imsz = 1920
    else:
        proj = BASE_DIR / 'runs'
        imsz = 1280

    results = model.val(
        data=yaml_path,
        project=proj,
        split=split,
        imgsz=imsz,
        conf=0.001,
        iou=DETECTION_IOU,
        name=split + '_split'
    )
    print(f"mAP@0.5:      {results.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {results.box.map:.4f}")
    print(f"Precision:    {results.box.mp:.4f}")
    print(f"Recall:       {results.box.mr:.4f}")
    return results

if __name__ == "__main__":
    # detection_predict_test(show_conf=False, show_labels=False)
    # detection_sam_predict()
    # model_test(BASE_DIR / 'runs' / 'train' / 'weights' / 'best.pt', DETECTION_DATASET_DIR / 'data.yaml', 'test')
    # model_test(BASE_DIR / 'runs' / 'train' / 'weights' / 'best.pt', DETECTION_DATASET_DIR / 'data.yaml', 'val')
    # model_test(BASE_DIR / 'runs-seg' / 'train' / 'weights' / 'best.pt', SEG_DATASET_DIR / 'data.yaml', 'test')
    # model_test(BASE_DIR / 'runs-seg' / 'train' / 'weights' / 'best.pt', SEG_DATASET_DIR / 'data.yaml', 'val')
    
    # detection_predict_test(False, False, True, image_dir=BASE_DIR / "test_images" / "VolumeFinder")
    # detection_predict_test(False, False, True, image_dir=BASE_DIR / "test_images" / "HoldFinder")
    segmentation_hold_predict_test(test_dir=BASE_DIR / "test_images" / "climbing_walls")
    