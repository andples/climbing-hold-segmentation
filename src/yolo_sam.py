"""YOLO + SAM2 pipeline: detected boxes are used as prompts for SAM2.

Used both for inference (predict_directory) and for building the YOLO-seg
training set from the detection dataset (mask_walls).
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics.utils.plotting import colors

from config import (MODELS_DIR, RUNS_DIR, WALLS_DIR, DET_WEIGHTS, SAM_CHECKPOINT, SAM_CONFIG,
                    SEG_DATASET_IMAGE_PATH, device)
from mask_helpers import mask_to_polygon, normalize_polygon, save_labels
from predict import detect_one

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@lru_cache(maxsize=1)
def sam_predictor():
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    ckpt = MODELS_DIR / SAM_CHECKPOINT
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} not found. Run `python src/fetch_models.py` first.")
    dev = device()
    if dev == "cuda" and torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return SAM2ImagePredictor(build_sam2(SAM_CONFIG, str(ckpt), device=dev))


def segment_wall(image_path, detection_weights=DET_WEIGHTS):
    """Return [(class_id, bool mask)] for every detected hold, plus the BGR image."""
    result = detect_one(image_path, weights=detection_weights)
    predictor = sam_predictor()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device() == "cuda" else torch.no_grad()
    with torch.inference_mode(), autocast:
        predictor.set_image(cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2RGB))
        masks = []
        for box, cls in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy()):
            candidates, scores, _ = predictor.predict(box=box, multimask_output=True)
            masks.append((int(cls), candidates[np.argmax(scores)] > 0.5))
    return masks, result.orig_img


def predict_directory(input_dir=WALLS_DIR, output_dir=RUNS_DIR / "yolo_sam",
                      detection_weights=DET_WEIGHTS):
    """Write a binary mask and a colour overlay for every image in input_dir."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    (output_dir / "masks").mkdir(parents=True, exist_ok=True)
    (output_dir / "overlays").mkdir(parents=True, exist_ok=True)

    images = [input_dir] if input_dir.is_file() else \
        sorted(p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    for image_path in tqdm(images, desc="YOLO+SAM"):
        masks, image = segment_wall(image_path, detection_weights)
        bw = np.zeros(image.shape[:2], dtype=np.uint8)
        overlay = image.copy()
        # volumes (class 1) first so that holds are drawn on top of them
        for cls, mask in sorted(masks, key=lambda m: -m[0]):
            bw[mask] = 255
            overlay[mask] = (overlay[mask] * 0.5 + np.array(colors(cls, bgr=True)) * 0.5).astype(np.uint8)
        cv2.imwrite(str(output_dir / "masks" / f"{image_path.stem}_mask.png"), bw)
        cv2.imwrite(str(output_dir / "overlays" / f"{image_path.stem}_overlay.jpg"), overlay)
    print(f"Saved to {output_dir}")


def mask_walls(image_dirs, out_dir=SEG_DATASET_IMAGE_PATH.parent, detection_weights=DET_WEIGHTS, start=0):
    """Pseudo-label every image in image_dirs into out_dir/images + out_dir/labels (YOLO-seg format)."""
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    walls = sorted(p for d in image_dirs for p in Path(d).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    for wall in tqdm(walls[start:], desc="Annotating"):
        masks, image = segment_wall(wall, detection_weights)
        h, w = image.shape[:2]
        labels = []
        for cls, mask in masks:
            polygons = mask_to_polygon(mask)
            if polygons:
                largest = max(polygons, key=cv2.contourArea)
                labels.append((cls, normalize_polygon(largest, w, h)))
        save_labels(wall, labels, out_dir / "labels")
        cv2.imwrite(str(out_dir / "images" / wall.name), image)


if __name__ == "__main__":
    predict_directory()
