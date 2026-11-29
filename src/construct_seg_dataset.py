"""Build the YOLO-seg training set from YOLO+SAM pseudo-labels.

Recommended (keeps the detection dataset's train/valid/test split, so no test wall is trained on):
  python src/construct_seg_dataset.py splits --det-data data/detection_grouped \
      --weights runs/train_detect/weights/best.pt --out data/segmentation_grouped

Original v1 procedure (pools all images, then re-partitions 7:2:1 -- can leak test walls):
  1. python src/construct_seg_dataset.py label
  2. python src/construct_seg_dataset.py review     # optional: d = delete, k = keep, q = quit
  3. python src/construct_seg_dataset.py partition
"""
import argparse
import shutil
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


def label_splits(det_data, weights, out):
    """Pseudo-label each split of a detection dataset into the same split of a new seg dataset."""
    from yolo_sam import mask_walls
    det_data, out = Path(det_data), Path(out)
    for split, _ in SPLITS:
        mask_walls([det_data / split / "images"], out / split, detection_weights=weights)
    write_yaml(out)


def write_yaml(root):
    (Path(root) / "data.yaml").write_text(
        f"path: {Path(root).resolve()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        "nc: 2\nnames: ['hold', 'volume']\n"
    )


def review(image_dir=SEG_DATASET_IMAGE_PATH, label_dir=SEG_DATASET_LABEL_PATH):
    """Manually inspect pseudo-labels and delete bad ones."""
    cv2.namedWindow("Review", cv2.WINDOW_NORMAL)
    for img_path in sorted(Path(image_dir).iterdir()):
        label_path = Path(label_dir) / (img_path.stem + ".txt")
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
    write_yaml(SEG_DATASET_DIR)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["splits", "label", "review", "partition"])
    p.add_argument("--det-data", default=DETECTION_DATASET_DIR)
    p.add_argument("--weights", default=None, help="detector weights (default: weights/detection.pt)")
    p.add_argument("--out", default=SEG_DATASET_DIR)
    p.add_argument("--review-dir", default=None, help="for review: a dataset split dir with images/ and labels/")
    a = p.parse_args()
    if a.step == "splits":
        from config import DET_WEIGHTS
        label_splits(a.det_data, a.weights or DET_WEIGHTS, a.out)
    elif a.step == "review" and a.review_dir:
        review(Path(a.review_dir) / "images", Path(a.review_dir) / "labels")
    else:
        {"label": label, "review": review, "partition": partition}[a.step]()
