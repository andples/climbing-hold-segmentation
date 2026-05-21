'''
Author: andples
This file is completely deprecated and should not be used without
refactoring. Was originally used to extract all detected holds
from a wall and then save their respective masks per image.
Moved to a image by image masking process in mask_wall.py
'''

import cv2
import hydra
import matplotlib.pyplot as plt
import numpy as np
import os
import torch
from pathlib import Path

from config import *
from download_models import get_sam
from construct_seg_dataset import manual_parse

from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

if device.type == "cuda":
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
model_cfg = "sam2.1_hiera_s.yaml"
config_dir = SAM_DIR / "configs"

hydra.core.global_hydra.GlobalHydra.instance().clear()

config_dir = "segment_anything/configs"
hydra.initialize(config_path=config_dir, version_base='1.2')
cfg = hydra.compose(config_name=model_cfg[:-5])

DATASET_IMAGE_PATH = SEG_DATASET_DIR / "all"/ "images"
DATASET_LABEL_PATH = SEG_DATASET_DIR / "all" / "labels"

sam2 = build_sam2(model_cfg, MODELS_DIR / SAM_MODEL, device=device, apply_postprocessing=False)

mask_generator_2 = SAM2AutomaticMaskGenerator(
    model=sam2,
    points_per_side=32,
    points_per_batch=8,
    pred_iou_thresh=0.7,
    stability_score_thresh=0.92,
    stability_score_offset=0.7,
    crop_n_layers=0,
    box_nms_thresh=0.7,
    crop_n_points_downscale_factor=2,
    min_mask_region_area=25.0,
    use_m2m=False,
)

def segment_one_image(image_dir):
    image_array = cv2.imread(image_dir)
    image = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)

    masks = mask_generator_2.generate(image)

    binary_masks = [ann['segmentation'] for ann in masks
        if ann['area'] > 100
    ]

    return binary_masks

def show_anns(anns, borders=True):
    if len(anns) == 0:
        return
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    ax = plt.gca()
    ax.set_autoscale_on(False)

    img = np.ones((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1], 4))
    img[:, :, 3] = 0
    for ann in sorted_anns:
        m = ann['segmentation']
        color_mask = np.concatenate([np.random.random(3), [0.5]])
        img[m] = color_mask 
        if borders:
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE) 
            # Try to smooth contours
            contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
            cv2.drawContours(img, contours, -1, (0, 0, 1, 0.4), thickness=1) 

    ax.imshow(img)

def display_seg_image(image_dir, display_mask=False):
    image_array = cv2.imread(image_dir)
    image = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)

    mask = mask_generator_2.generate(image)

    plt.figure(figsize=(20, 20))
    plt.imshow(image)
    show_anns(mask)
    plt.axis('off')
    plt.show() 

def segment_holds():
    dataset_label_path = SEG_DATASET_DIR / "all" / "labels"
    dataset_image_path = SEG_DATASET_DIR / "all" / "images"

    os.makedirs(DATASET_LABEL_PATH, exist_ok=True)
    os.makedirs(DATASET_IMAGE_PATH, exist_ok=True)

    images_paths =  os.listdir(INDIVIDUAL_HOLD_DIR)

    for img_filename in images_paths: 
        hold_img_path = INDIVIDUAL_HOLD_DIR / img_filename
        image = cv2.imread(str(hold_img_path))

        masks = segment_one_image(hold_img_path)
        if len(masks) != 1:
            continue

        mask = masks[0]
        h, w = image.shape[:2]

        cv2.imwrite(dataset_image_path / img_filename, image)

        with open(dataset_label_path / (Path(img_filename).stem + '.txt'), "w") as f:
            polygons = mask_to_polygon(mask)
            for poly in polygons:
                if len(poly) < 3:
                    continue

                norm_poly = []
                for x, y in poly:
                    norm_poly.append(x / w)
                    norm_poly.append(y / h)

                line = "0 " + " ".join(map(str, norm_poly))
                f.write(line + "\n")


def extract_holds(num_test_images = NUM_TEST_IMAGES, debug_parent_image = False):

    image_path = BASE_DIR / "dataset" / "test" / "images"

    # seed(123)
    test_images = [image_path / f for f in choices(listdir(image_path), k = num_test_images) if isfile(join(image_path, f))]
    # test_images = [image_path / f for f in listdir(image_path)[:num_test_images] if isfile(join(image_path, f))]

    makedirs(INDIVIDUAL_HOLD_DIR, exist_ok=True)

    model_path = BASE_DIR / "runs" / "train" / "weights" / "best.pt"
    model = YOLO(model_path)
    for image_path in test_images:
        if debug_parent_image:
            results = model.predict(
                source=image_path,
                imgsz=640,
                conf=0.4,
                save=True,
                project=INDIVIDUAL_HOLD_DIR,
                save_conf=True,
                name="debug_parents",
                exist_ok=True,
            )
        else:
            results = model.predict(
                source=image_path,
                imgsz=640,
                conf=0.4,
                save=False,
            )
        result = results[0]

        img = cv2.imread(str(image_path))

        boxes = result.boxes.xyxy.cpu().numpy()

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box)

            crop = img[y1:y2, x1:x2]
            
            save_path = INDIVIDUAL_HOLD_DIR / f"{image_path.stem}_box_{i}.jpg"
            cv2.imwrite(str(save_path), crop)

if __name__ == "__main__":
    # segment_whole_wall(BASE_DIR / "test_images" / "climbing_walls" / "hard.png")
    # get_sam(SAM_MODEL, MODELS_DIR / SAM_MODEL)
    # segment_holds()
    manual_parse()
