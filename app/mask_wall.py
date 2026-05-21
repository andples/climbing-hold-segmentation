import cv2
import numpy as np
import torch
import os
from random import seed, choices
from tqdm import tqdm

from ultralytics.utils.plotting import colors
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

sam2_model = build_sam2(MODEL_CFG, MODELS_DIR / SAM_MODEL, device=DEVICE)
predictor = SAM2ImagePredictor(sam2_model)

torch.cuda.reset_peak_memory_stats()


def segment_whole_wall(wall_path, detection_weights=BASE_DIR / "runs" / "train" / "weights" / "best.pt"):
    '''Given a path to a whole wall image.
    Return the wall's masks and the origianl image.
    '''
    output_dir = BASE_DIR / "runs" / "masks"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = single_image_detection_predict(wall_path, weights=detection_weights)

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

    torch.cuda.empty_cache()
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
  

def mask_all_walls(wall_dirs, start=0):
    '''input will be a list of directories that contain multiple
    wall images. built for use of masking all walls in the original
    dataset to be used in the segmentation dataset.
    '''
    # join all wal
    walls = []
    for wall_dir in wall_dirs:
        for wall_path in os.listdir(wall_dir):
            walls.append(wall_dir / wall_path)
    walls = walls[start:]
    for i, wall_path in tqdm(enumerate(walls), desc="Annotating"):
        mask_single_wall(wall_path)

def mask_n_random_walls(n, wall_dir, print_steps=False):
    walls_paths = choices(os.listdir(wall_dir), k = n)
    # i = 0
    if print_steps:
        print(f"Beginning masking on directory: {wall_dir}")
    for i, wall_name in enumerate(walls_paths):
        if print_steps:
            print(f"beginning wall: {i+1}")
        wall_path = wall_dir / wall_name
        mask_single_wall(wall_path)

def mask_single_wall(wall_path):
    masks, original_image = segment_whole_wall(wall_path)
    save_wall_masks(wall_path, masks, original_image)

def predict_directory_masks(input_dir, output_dir,
                            detection_weights=BASE_DIR / "runs" / "train" / "weights" / "best.pt"):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    
    bw_dir = output_dir / "masks"
    overlay_dir = output_dir / "overlays"
    bw_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    for image_path in tqdm([i for i in os.listdir(input_dir) if os.path.isfile(input_dir / Path(i))], desc="Predicting"):
        image_path = input_dir / Path(image_path)
        masks, original_image = segment_whole_wall(image_path, detection_weights=detection_weights)
        
        h, w = original_image.shape[:2]
        
        bw_mask = np.zeros((h, w), dtype=np.uint8)
        
        overlay = original_image.copy()
        
        for cls_order in [1, 0]:
            for i, (cls, mask) in enumerate(masks):
                if cls != cls_order:
                    continue
                    
                bw_mask[mask > 0.5] = 255
                
                colour = colors(cls, bgr=True)
                overlay[mask > 0.5] = (
                    overlay[mask > 0.5] * 0.5 + np.array(colour) * 0.5
                ).astype(np.uint8)
        
        cv2.imwrite(str(bw_dir / f"{image_path.stem}_mask.png"), bw_mask)
        cv2.imwrite(str(overlay_dir / f"{image_path.stem}_overlay.jpg"), overlay)

if __name__ == "__main__":
    predict_directory_masks(
        input_dir=BASE_DIR / "test_images" / "climbing_walls",
        output_dir=BASE_DIR / "segment_anything" / "detection_sam_masks",
    )

#     # single wall mask
#     # mask_single_wall(BASE_DIR / "test_images" / "climbing_walls" / "WallLargeHD_Color.jpg")

#     # mask_n_random_walls(50, DETECTION_DATASET_DIR / "train" / "images")

#     # dirs = [DETECTION_DATASET_DIR / "train" / "images", DETECTION_DATASET_DIR / "test" / "images", DETECTION_DATASET_DIR / "valid" / "images"]    
#     # mask_all_walls(dirs, start=0)
#     manual_parse()
