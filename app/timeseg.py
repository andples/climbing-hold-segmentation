import time
import os
import torch
torch.cuda.empty_cache()
from config import *
from predict import segmentation_hold_predict_test

n_images = len(os.listdir(BASE_DIR / "test_images" / "climbing_walls"))

start = time.time()
segmentation_hold_predict_test(test_dir=BASE_DIR / "test_images" / "climbing_walls", batch=1)
seg_time = time.time() - start

peak_vram = torch.cuda.max_memory_allocated() / 1024**3
print(f"Peak VRAM: {peak_vram:.2f} GB")
print(f"YOLO-seg: {seg_time:.2f}s total | {seg_time/n_images:.2f}s per image")