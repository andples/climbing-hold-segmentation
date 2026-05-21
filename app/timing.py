from config import *
    
import time
import os
import torch

torch.cuda.empty_cache()

from mask_wall import predict_directory_masks
from predict import segmentation_hold_predict_test


def time_yolosam():
    # YOLO+SAM pipeline
    n_images = len(os.listdir(BASE_DIR / "test_images" / "climbing_walls"))
    start = time.time()
    predict_directory_masks(
        input_dir=BASE_DIR / "test_images" / "climbing_walls",
        output_dir=BASE_DIR / "segment_anything" / "detection_sam_masks",
    )
    sam_time = time.time() - start
    peak_vram = torch.cuda.max_memory_allocated() / 1024**3
    print(f"Peak VRAM: {peak_vram:.2f} GB")
    print(f"YOLO+SAM: {sam_time:.2f}s total | {sam_time/n_images:.2f}s per image")


if __name__ == "__main__":
    time_yolosam()