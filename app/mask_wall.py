from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from predict import single_image_detection_predict
import cv2
import numpy as np
import torch
from config import *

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
    sam2_model = build_sam2(MODEL_CFG, MODELS_DIR / SAM_MODEL, device=DEVICE)
    predictor = SAM2ImagePredictor(sam2_model)
    
    output_dir = BASE_DIR / "runs" / "masks"
    output_dir.mkdir(parents=True, exist_ok=True)

    for result in single_image_detection_predict(wall_path, False, False, False):
        image_rgb = cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2RGB)
        predictor.set_image(image_rgb)

        image_name = Path(result.path).stem

        for i, box in enumerate(result.boxes.xyxy):
            masks, scores, _ = predictor.predict(
                box=box.cpu().numpy(),
                multimask_output=True
            )
            best_mask = masks[np.argmax(scores)]

            mask_img = (best_mask * 255).astype(np.uint8)

            save_path = output_dir / f"{image_name}_hold_{i}.png"
            cv2.imwrite(str(save_path), mask_img)


if __name__ == "__main__":
    segment_whole_wall(BASE_DIR / "test_images" / "climbing_walls" / "hard.png")
