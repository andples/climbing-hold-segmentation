import cv2
import hydra
import matplotlib.pyplot as plt
import numpy as np
import os
import torch

from config import *
from download_models import get_sam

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
hydra.initialize(config_path=config_dir)
cfg = hydra.compose(config_name=model_cfg[:-5])
# hydra.initialize(config_path=config_dir)
# cfg = hydra.compose(config_name=model_cfg)
# hydra.initialize_config_module(SAM_DIR / "configs", version_base='1.2')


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

np.random.seed(3)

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

def segment_one_image(image_dir):
    image_array = cv2.imread(image_dir)
    image = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)

    masks = mask_generator_2.generate(image)

    plt.figure(figsize=(20, 20))
    plt.imshow(image)
    show_anns(masks)
    plt.axis('off')
    plt.show() 


if __name__ == "__main__":
    get_sam(SAM_MODEL, MODELS_DIR / SAM_MODEL)

    # segment_one_image(INDIVIDUAL_HOLD_DIR / os.listdir(INDIVIDUAL_HOLD_DIR)[0])


