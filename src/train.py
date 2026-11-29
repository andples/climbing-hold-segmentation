"""Train the YOLO26l detection and YOLO26l-seg models with the settings used in the paper.

    python src/train.py detect [--epochs 500] [--resume]
    python src/train.py segment [--epochs 300] [--resume]
"""
import argparse
import os

from ultralytics import YOLO

from config import MODELS_DIR, RUNS_DIR, BASE_DET_MODEL, BASE_SEG_MODEL, \
    DETECTION_DATASET_DIR, SEG_DATASET_DIR, device

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

AUGMENT = dict(mosaic=1.0, scale=0.5, fliplr=0.5, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4)
SCHEDULE = dict(patience=75, cos_lr=True, warmup_epochs=5)

CONFIGS = {
    "detect": dict(base=BASE_DET_MODEL, data=DETECTION_DATASET_DIR / "data.yaml",
                   args=dict(imgsz=1280, batch=8)),
    "segment": dict(base=BASE_SEG_MODEL, data=SEG_DATASET_DIR / "data.yaml",
                    args=dict(imgsz=640, batch=4, retina_masks=True, mask_ratio=1,
                              lr0=0.01, lrf=0.01, workers=0)),
}


def train(task, epochs, resume=False):
    cfg = CONFIGS[task]
    run_dir = RUNS_DIR / f"train_{task}"
    if resume:
        return YOLO(run_dir / "weights" / "last.pt").train(resume=True)
    model = YOLO(MODELS_DIR / cfg["base"])
    return model.train(
        data=cfg["data"], project=RUNS_DIR, name=f"train_{task}", exist_ok=True,
        epochs=epochs, device=device(), **cfg["args"], **AUGMENT, **SCHEDULE,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=CONFIGS)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    train(a.task, a.epochs or (500 if a.task == "detect" else 300), a.resume)
