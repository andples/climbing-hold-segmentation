"""Build the YOLO-seg training set from YOLO+SAM pseudo-labels.

Steps:
  1. python src/construct_seg_dataset.py label      # YOLO+SAM over every detection-dataset image
  2. python src/construct_seg_dataset.py review     # optional: d = delete, k = keep, q = quit
  3. python src/construct_seg_dataset.py partition  # split all/ into train/valid/test (7:2:1)
"""
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from config import DETECTION_DATASET_DIR, SEG_DATASET_DIR, SEG_DATASET_IMAGE_PATH, SEG_DATASET_LABEL_PATH

SPLITS = [("train", 7), ("valid", 2), ("test", 1)]  # per block of 10 images


def load_label_polygons(label_path, img_shape):
    h, w = img_shape[:2]
    polygons = []
    if not Path(label_path).exists():
        return polygons
    for line in Path(label_path).read_text().splitlines():
        parts = list(map(float, line.split()))
        if len(parts) < 7:
            continue
        pts = (np.array(parts[1:]).reshape(-1, 2) * [w, h]).astype(np.int32)
        polygons.append((int(parts[0]), pts))
    return polygons


def draw_mask(image, polygons):
    overlay = image.copy()
    for cls, poly in polygons:
        cv2.fillPoly(overlay, [poly], color=(0, 255, 0) if cls == 0 else (255, 100, 0))
        cv2.polylines(overlay, [poly], True, (0, 0, 255), 2)
    return cv2.addWeighted(overlay, 0.4, image, 0.6, 0)


def resize_for_display(image, max_w=1400, max_h=900):
    h, w = image.shape[:2]
    s = min(max_w / w, max_h / h)
    return cv2.resize(image, (int(w * s), int(h * s)))


def label():
    from yolo_sam import mask_walls
    mask_walls([DETECTION_DATASET_DIR / s / "images" for s in ("train", "valid", "test")])


def review():
    """Manually inspect pseudo-labels and delete bad ones."""
    cv2.namedWindow("Review", cv2.WINDOW_NORMAL)
    for img_path in sorted(SEG_DATASET_IMAGE_PATH.iterdir()):
        label_path = SEG_DATASET_LABEL_PATH / (img_path.stem + ".txt")
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        cv2.imshow("Review", resize_for_display(draw_mask(image, load_label_polygons(label_path, image.shape))))
        key = cv2.waitKey(0) & 0xFF
        if key == ord("d"):
            print(f"Deleting {img_path.name}")
            img_path.unlink()
            label_path.unlink(missing_ok=True)
        elif key == ord("q"):
            break
    cv2.destroyAllWindows()


def partition():
    images = sorted(SEG_DATASET_IMAGE_PATH.iterdir())
    for split, _ in SPLITS:
        for sub in ("images", "labels"):
            (SEG_DATASET_DIR / split / sub).mkdir(parents=True, exist_ok=True)
    block = sum(n for _, n in SPLITS)
    for i, img in enumerate(images):
        pos, acc = i % block, 0
        for split, n in SPLITS:
            acc += n
            if pos < acc:
                break
        shutil.move(img, SEG_DATASET_DIR / split / "images" / img.name)
        lbl = SEG_DATASET_LABEL_PATH / (img.stem + ".txt")
        if lbl.exists():
            shutil.move(lbl, SEG_DATASET_DIR / split / "labels" / lbl.name)
    (SEG_DATASET_DIR / "data.yaml").write_text(
        f"path: {SEG_DATASET_DIR}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        "nc: 2\nnames: ['hold', 'volume']\n"
    )


if __name__ == "__main__":
    steps = {"label": label, "review": review, "partition": partition}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        print(__doc__)
        sys.exit(1)
    steps[sys.argv[1]]()
