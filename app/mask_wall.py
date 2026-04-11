import cv2
import numpy as np
import torch
import os
from random import seed, choices

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

from config import *
from mask_helpers import mask_to_polygon, save_labels, normalize_polygon
from predict import single_image_detection_predict
from construct_seg_dataset import manual_parse


MODEL_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

if DEVICE.type == "cuda":
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

def segment_whole_wall(wall_path):
    '''Given a path to a whole wall image.
    Return an the wall's masks.
    '''
    sam2_model = build_sam2(MODEL_CFG, MODELS_DIR / SAM_MODEL, device=DEVICE)
    predictor = SAM2ImagePredictor(sam2_model)
    
    output_dir = BASE_DIR / "runs" / "masks"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = single_image_detection_predict(wall_path, False, False, False)

    image_rgb = cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2RGB)
    predictor.set_image(image_rgb)

    image_name = Path(result.path).stem

    masks_arr = []
    for i, box in enumerate(result.boxes.xyxy):
        masks, scores, _ = predictor.predict(
            box=box.cpu().numpy(),
            multimask_output=True
        )
        best_mask = masks[np.argmax(scores)]
        cls = int(result.boxes.cls[i].item())
        masks_arr.append((cls, best_mask))

    return masks_arr, result.orig_img


def save_wall_masks(wall_path, masks, original_image):
    h, w = original_image.shape[:2]

    mask_polygons = []
    for cls, mask in masks:
        polygons = mask_to_polygon(mask)
        if not polygons:
            continue

        polygon = max(polygons, key=lambda p: cv2.contourArea(p))
        norm_polygon = normalize_polygon(polygon, w, h)
        mask_polygons.append((cls, norm_polygon))
    
    save_labels(wall_path, mask_polygons)
    cv2.imwrite(str(SEG_DATASET_IMAGE_PATH / wall_path.name), original_image)
  
def mask_n_walls(n, wall_dir, print_steps=False):

    walls_paths = choices(os.listdir(wall_dir), k = n)
    # i = 0
    for wall_name in walls_paths:
        # print("") if print_steps
        wall_path = wall_dir / wall_name
        masks, original_image = segment_whole_wall(wall_path)
        save_wall_masks(wall_path, masks, original_image)

def mask_single_wall(wall_dir):
    masks, original_image = segment_whole_wall(wall_dir)
    save_wall_masks(wall_dir, masks, original_image)

if __name__ == "__main__":
    # seed(1234)
    mask_n_walls(50, DETECTION_DATASET_DIR / "train" / "images")
    
    # mask_single_wall(BASE_DIR / "test_images" / "climbing_walls" / "boulderCO.jpeg")
    # manual_parse()
    

    # images = [BASE_DIR / "test_images" / "climbing_walls" / "hard.png", BASE_DIR / "test_images" / "climbing_walls" / "spray.jpg"] 


    # for image_path in images:
    #     masks, original_image = segment_whole_wall(image_path)
    #     save_wall_masks(image_path, masks, original_image)
