"""Inference and evaluation with the YOLO detection and YOLO-seg models."""
from ultralytics import YOLO

from config import RUNS_DIR, WALLS_DIR, DET_WEIGHTS, SEG_WEIGHTS

CONF = 0.5
IOU = 0.7
DET_IMGSZ = 1280
SEG_IMGSZ = 1920  # used for the paper; needs ~23 GB VRAM. Use 640 on smaller GPUs / CPU.


def detect(source=WALLS_DIR, weights=DET_WEIGHTS, imgsz=DET_IMGSZ, save=True,
           show_labels=False, show_conf=False):
    """Detect holds and volumes. Annotated images go to runs/detect/."""
    return YOLO(weights).predict(
        source=source, project=RUNS_DIR, name="detect", exist_ok=True,
        imgsz=imgsz, conf=CONF, iou=IOU, max_det=500, save=save,
        show_labels=show_labels, show_conf=show_conf,
    )


def detect_one(image_path, weights=DET_WEIGHTS):
    return detect(image_path, weights, save=False)[0]


def segment(source=WALLS_DIR, weights=SEG_WEIGHTS, imgsz=SEG_IMGSZ, save=True):
    """Instance segmentation with YOLO-seg. Outputs go to runs/segment/."""
    return YOLO(weights).predict(
        source=source, project=RUNS_DIR, name="segment", exist_ok=True,
        imgsz=imgsz, conf=CONF, max_det=500, save=save, batch=1,
        show_labels=False, show_conf=False, show_boxes=False,
    )


def evaluate(weights, data_yaml, split="test", imgsz=None, is_seg=None):
    """Report precision / recall / mAP on a dataset split."""
    if is_seg is None:
        is_seg = weights == SEG_WEIGHTS or "seg" in str(weights)
    imgsz = imgsz or (SEG_IMGSZ if is_seg else DET_IMGSZ)
    results = YOLO(weights).val(
        data=data_yaml, split=split, imgsz=imgsz, conf=0.001, iou=IOU,
        project=RUNS_DIR, name=f"val_{split}", exist_ok=True,
    )
    for name, m in [("box", results.box)] + ([("mask", results.seg)] if is_seg else []):
        print(f"[{name}] P={m.mp:.3f}  R={m.mr:.3f}  mAP50={m.map50:.3f}  mAP50-95={m.map:.3f}")
    return results
