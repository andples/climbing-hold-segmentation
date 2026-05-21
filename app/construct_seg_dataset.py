import cv2
import os
import numpy as np
import shutil
import glob
from pathlib import Path

from config import *

PARTITION_BLOCK_SIZE = 10
PARTITION_RATIOS = [7 / PARTITION_BLOCK_SIZE, 2 / PARTITION_BLOCK_SIZE, 1 / PARTITION_BLOCK_SIZE]

def load_label_polygons(label_path, img_shape):
    h, w = img_shape[:2]
    polygons = []

    if not os.path.exists(label_path):
        return polygons

    with open(label_path, "r") as f:
        for line in f.readlines():
            parts = list(map(float, line.strip().split()))
            if len(parts) < 3:
                continue

            cls = parts[0]
            coords = parts[1:]
            pts = []
            for i in range(0, len(coords), 2):
                x = int(coords[i] * w)
                y = int(coords[i+1] * h)
                pts.append([x, y])

            polygons.append((cls, np.array(pts, dtype=np.int32)))

    return polygons


def draw_mask(image, polygons):
    overlay = image.copy()
    for cls, poly in polygons:
        if len(poly) < 3:
            continue
        
        if cls == 0:
            cv2.fillPoly(overlay, [poly], color=(0, 255, 0))
            cv2.polylines(overlay, [poly], True, (0, 0, 255), 2)
        else:
            cv2.fillPoly(overlay, [poly], color=(255, 100, 0))
            cv2.polylines(overlay, [poly], True, (0, 0, 255), 2)
    return cv2.addWeighted(overlay, 0.4, image, 0.6, 0)

def resize_for_display(image, max_width=1400, max_height=900):
    h, w = image.shape[:2]

    scale = min(max_width / w, max_height / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

def get_image_label_paths():
    image_paths = os.listdir(SEG_DATASET_IMAGE_PATH)
    label_paths = os.listdir(SEG_DATASET_LABEL_PATH)
    if len(image_paths) != len(label_paths):
        print(f"WARNING: Mistmatch in number of images and labels {len(image_paths)} and {len(label_paths)} respectively.")
        return 
    return (image_paths, label_paths)

def move_images(images, src_dir, dst_dir, root=SEG_DATASET_DIR):
    src_images_dir = root / src_dir / "images"
    src_labels_dir = root / src_dir / "labels"

    dst_images_dir = root / dst_dir / "images"
    dst_labels_dir = root / dst_dir / "labels"
    for image in images:
        image_extension = Path(image).suffix
        filename = Path(image).stem
        src_image_path = src_images_dir / (filename + image_extension)
        src_label_path = src_labels_dir / (filename + ".txt")

        dst_image_path = dst_images_dir / (filename + image_extension)
        dst_label_path = dst_labels_dir / (filename + ".txt")

        shutil.move(src_image_path, dst_image_path)
        shutil.move(src_label_path, dst_label_path)


def partition_dataset():
    '''Seperate data from test into train and valid sets
    at a ratio of 7:2:1 
    '''
    os.makedirs(SEG_DATASET_DIR / "train" / "images", exist_ok=True)
    os.makedirs(SEG_DATASET_DIR / "train" / "labels", exist_ok=True)

    os.makedirs(SEG_DATASET_DIR / "valid" / "images", exist_ok=True)
    os.makedirs(SEG_DATASET_DIR / "valid" / "labels", exist_ok=True)

    os.makedirs(SEG_DATASET_DIR / "test" / "images", exist_ok=True)
    os.makedirs(SEG_DATASET_DIR / "test" / "labels", exist_ok=True)

    image_paths, label_paths = get_image_label_paths()
    for i in range(0, len(image_paths), PARTITION_BLOCK_SIZE):
        train_subset = image_paths[i:i+7]
        val_subset = image_paths[i + 7: i+9]
        test_subset = image_paths[i+9:i+10]

        move_images(train_subset, "all", "train")
        move_images(val_subset, "all", "valid")
        move_images(test_subset, "all", "test")

def manual_parse():
    '''Enable manual review of YOLO+SAM masks to remove
    outliers and get an idea of the accuracy of the pipeline
    '''
    image_paths, _ = get_image_label_paths()

    cv2.namedWindow("Manual Review", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Manual Review", 1400, 900)

    for img_name in image_paths:
        img_path = SEG_DATASET_IMAGE_PATH / img_name
        label_path = SEG_DATASET_LABEL_PATH / (Path(img_name).stem + ".txt")

        image = cv2.imread(str(img_path))
        if image is None:
            continue

        polygons = load_label_polygons(label_path, image.shape)

        vis = draw_mask(image, polygons)

        cv2.imshow("Manual Review", resize_for_display(vis))
        key = cv2.waitKey(0) & 0xFF

        if key == ord('d'):
            print(f"Deleting {img_name}")
            os.remove(img_path)
            if os.path.exists(label_path):
                os.remove(label_path)

        elif key == ord('k'):
            print(f"Keeping {img_name}")

        elif key == ord('q'):
            print("Exiting...")
            break

    cv2.destroyAllWindows()

def wipe_dataset():
    uinp = input("Are you sure you would like to wipe the SEGMENTATION DATASET: (y or yes)")
    if uinp.lower() != 'y' and uinp.lower() != 'yes':
        return
    dirs = [SEG_DATASET_DIR / "all", SEG_DATASET_DIR / "test", SEG_DATASET_DIR / "train", SEG_DATASET_DIR / "valid"]
    for _dir in dirs:
        for f1, f2 in zip(glob.glob(str(_dir / 'images' / '*')), glob.glob(str(_dir / 'labels' / '*'))):
            os.remove(f1)
            os.remove(f2)
    


if __name__ == "__main__":
    # wipe_dataset()
    partition_dataset()