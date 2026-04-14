from config import *
from ultralytics import YOLO
from random import choices, seed
import cv2
from os import listdir, makedirs
from os.path import isfile, join

EPOCHS = 10
NUM_TEST_IMAGES = 1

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


def train_classifier(epochs = EPOCHS, resume_previous=False):
    if resume_previous:
        model = YOLO(BASE_DIR / "runs" / "train" / "weights" / "last.pt")
    else:
        model = YOLO(MODELS_DIR / MAIN_MODEL)

    results = model.train(
        data=BASE_DIR / "dataset" / "data.yaml",
        project=BASE_DIR / "runs",
        epochs=EPOCHS,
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
        resume=resume_previous
    )

def train_seg(epochs = EPOCHS, resume_previous=False):
    if resume_previous:
        model = YOLO(BASE_DIR / "runs-seg" / "train" / "weights" / "last.pt")
    else:
        model = YOLO(MODELS_DIR / SEG_MODEL)

    # model = YOLO(MODELS_DIR / SEG_MODEL)

    results = model.train(
        data=SEG_DATASET_DIR / "data.yaml",
        project=BASE_DIR / "runs-seg",
        epochs = epochs,
        name="train",
        device="cuda",
        exist_ok=True,
        imgsz=640,
        batch=4,
        retina_masks=True,
        mask_ratio=1,
        workers=0,
        patience=75,
        cos_lr=True,
        warmup_epochs=5,
        resume=resume_previous
    )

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
    # train_classifier(500, True)
    # extract_holds(2)
    train_seg(250, resume_previous=True)