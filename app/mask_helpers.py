'''
Author: andples
Utility functions for contour extraction
used in mask_wall.py
'''
import cv2
import numpy as np
from config import *

def mask_to_polygon(mask):
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    polygons = []
    for contour in contours:
        contour = contour.squeeze()
        if len(contour.shape) != 2:
            continue
        polygons.append(contour)
    return polygons

def normalize_polygon(polygon, w, h):
    polygon = np.array(polygon)
    if polygon.ndim == 1:
        polygon = polygon.reshape(-1, 2)
    norm_poly = []
    for x, y in polygon:
        norm_poly.append(x / w)
        norm_poly.append(y / h)
    return norm_poly

def save_labels(img_filename, polygons):
    '''
    Polygons should already be normalized
    '''
    with open(SEG_DATASET_LABEL_PATH / (Path(img_filename).stem + '.txt'), "w") as f:
        for cls, poly in polygons:
            line = f"{cls} " + " ".join(map(str, poly))
            f.write(line + "\n")