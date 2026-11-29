"""Mask -> YOLO polygon label conversion."""
from pathlib import Path

import cv2
import numpy as np

from config import SEG_DATASET_LABEL_PATH


def mask_to_polygon(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.squeeze() for c in contours if c.squeeze().ndim == 2 and len(c) >= 3]


def normalize_polygon(polygon, w, h):
    polygon = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    return (polygon / [w, h]).flatten().tolist()


def save_labels(image_path, polygons):
    """Write normalised (class, polygon) pairs in YOLO-seg format."""
    SEG_DATASET_LABEL_PATH.mkdir(parents=True, exist_ok=True)
    with open(SEG_DATASET_LABEL_PATH / (Path(image_path).stem + ".txt"), "w") as f:
        for cls, poly in polygons:
            f.write(f"{cls} " + " ".join(f"{v:.6f}" for v in poly) + "\n")
