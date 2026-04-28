from config import *
from ultralytics import YOLO
from random import choices, seed
import cv2
import os
from os import listdir, makedirs
from os.path import isfile, join
import torch

EPOCHS = 10
NUM_TEST_IMAGES = 1

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# def train_classifier(epochs = EPOCHS, resume_previous=False):
    # DEPRECEATED FOR MOVING TO yolo26
#     if resume_previous:
#         model = YOLO(BASE_DIR / "runs" / "train" / "weights" / "last.pt")
#     else:
#         model = YOLO(MODELS_DIR / MAIN_MODEL)

#     results = model.train(
#         data=BASE_DIR / "dataset" / "data.yaml",
#         project=BASE_DIR / "runs",
#         epochs = epochs,
#         device="cuda",
#         imgsz=608,
#         batch=64,
#         name="train",
#         exist_ok=True,
#         resume=resume_previous,
#     )


def train_classifier(epochs = EPOCHS, resume_previous=False, from_best=False):
    if resume_previous:
        model = YOLO(BASE_DIR / "runs" / "train" / "weights" / "last.pt")
    elif from_best:
        model = YOLO(BASE_DIR / "runs" / "train" / "weights" / "best.pt")
    else:
        model = YOLO(MODELS_DIR / MAIN_MODEL)

    results = model.train(
        data=BASE_DIR / "dataset" / "data.yaml",
        project=BASE_DIR / "runs",
        epochs=epochs,
        device="cuda",
        name="train",
        exist_ok=True,
        imgsz=1280,
        batch=8,
        mosaic=1.0,
        scale=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        patience=75,
        cos_lr=True,
        warmup_epochs=5,
        resume=resume_previous and not from_best
    )

def train_seg(epochs = EPOCHS, resume_previous=False, from_best=False):
    if resume_previous:
        model = YOLO(BASE_DIR / "runs-seg" / "train" / "weights" / "last.pt")
        model.train(resume=True)
        return
    elif from_best:
        model = YOLO(BASE_DIR / "runs-seg" / "train" / "weights" / "best.pt")
    else:
        model = YOLO(MODELS_DIR / SEG_MODEL)
    results = model.train(
        data=SEG_DATASET_DIR / "data.yaml",
        project=BASE_DIR / "runs-seg",
        name="train",
        device="cuda",
        exist_ok=True,
        epochs=epochs,
        imgsz=640,
        batch=4,
        retina_masks=True,
        mask_ratio=1,
        mosaic=1.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        scale=0.5,
        lr0=0.01 if not from_best else 0.0001,
        lrf=0.01,
        workers=0,
        patience=75,
        cos_lr=True,
        warmup_epochs=5 if not from_best else 0,
        resume=resume_previous and not from_best
    )

def print_best_epoch(weights_path):
    ckpt = torch.load(weights_path, map_location='cpu', weights_only=False)
    print(ckpt['epoch'])
    print(ckpt['train_args'])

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


def training_ui():
    model_funcs = [train_classifier, train_seg]
    while True:
        try:
            is_best = False
            model_num = int(input("What model do you want to train: 0) Detect 1) Segment\n:  "))
            epochs = int(input("How many epochs do you want to train for (0-500)\n: "))
            is_resuming = input("Do you want to resume from the last epoch? (y or n)\n: ").strip().lower()
            if is_resuming == 'n':
                is_resuming = False
                is_best = input("Do you want to use the best previous weight (y or n)\n: ").strip().lower() == 'y'
            elif is_resuming != 'y':
                print("Invalid input.")
                continue

            if not (0 <= epochs <= 500) or not (0 <= model_num < len(model_funcs)):
                print("Invalid model number or epoch range.")
                continue

            model_label = 'Detect' if model_num == 0 else 'Segment'
            decision = input(
                f"Are you sure? Model: {model_label} | Epochs: {epochs} | "
                f"Resuming: {is_resuming} | Best: {is_best} (y/n)\n: "
            ).strip().lower()
            
            if decision == 'y':
                model_funcs[model_num](epochs=epochs, resume_previous=is_resuming, from_best=is_best)
            else:
                print("Cancelled.")

        except ValueError:
            print("Invalid input.")
            continue

import torch
if __name__ == "__main__":
    # training_ui()
    # print_best_epoch(BASE_DIR / 'runs-seg/train/weights/last.pt')
    # train_classifier(500, True)
    # train_seg(epochs=500, resume_previous=False, from_best=True)
    train_seg(-1, True, False)


    #
    # ckpt_path = BASE_DIR / "runs-seg" / "train" / "weights" / "last.pt"
    # ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    # print(ckpt['train_args'])  # see everything that's locked in
    # ckpt['train_args']['amp'] = False
    # ckpt['train_args']['resume'] = True
    # ckpt['train_args']['optimizer'] = 'AdamW'  # auto was overriding lr0/momentum
    # torch.save(ckpt, ckpt_path)
    # print(ckpt['train_args'])
    # print("Done")