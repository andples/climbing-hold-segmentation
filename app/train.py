from config import *
from ultralytics import YOLO
import cv2
from os import listdir, makedirs
from os.path import isfile, join

EPOCHS = 10
NUM_TEST_IMAGES = 1

def train_1(epochs = EPOCHS):
    model = YOLO(MODELS_DIR / MAIN_MODEL)

    results = model.train(
        data=BASE_DIR / "dataset" / "data.yaml",
        project=BASE_DIR / "runs",
        epochs = epochs,
        device="cuda",
        name="train",
        exist_ok=True,
    )

def train_seg(epochs = EPOCHS):
    model = YOLO(MODELS_DIR / SEG_MODEL)

    results = model.train(
        data=SEG_DATASET_DIR / "data.yaml",
        project=BASE_DIR / "runs-seg",
        epochs = epochs,
        device="cuda",
        name="train",
        exist_ok=True,
    )

def extract_holds(num_test_images = NUM_TEST_IMAGES, debug_parent_image = False):
    image_path = BASE_DIR / "dataset" / "test" / "images"
    test_images = [image_path / f for f in listdir(image_path)[:num_test_images] if isfile(join(image_path, f))]

    makedirs(INDIVIDUAL_HOLD_DIR, exist_ok=True)

    model_path = BASE_DIR / "runs" / "train" / "weights" / "best.pt"
    model = YOLO(model_path)
    for image_path in test_images:
        if debug_parent_image:
            results = model.predict(
                source=image_path,
                imgsz=320,
                conf=0.25,
                save=True,
                project=INDIVIDUAL_HOLD_DIR,
                save_conf=True,
                name="debug_parents",
                exist_ok=True,
            )
        else:
            results = model.predict(
                source=image_path,
                imgsz=320,
                conf=0.25,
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



# def train_2():

#     # label_path = BASE_DIR / "dataset" / "test" / "labels"
#     # labels = [label_path / f for f in listdir(image_path)[:NUM_TEST_IMAGES] if isfile(join(image_path, f))]
#     image_path = BASE_DIR / "dataset" / "test" / "images"
#     test_images = [image_path / f for f in listdir(image_path)[:NUM_TEST_IMAGES] if isfile(join(image_path, f))]

#     makedirs(INDIVIDUAL_HOLD_DIR, exist_ok=True)

#     model_path = BASE_DIR / "runs" / "train" / "weights" / "best.pt"
#     model = YOLO(model_path)
#     for image_path in test_images:
#         results = model.predict(
#             source=image_path,
#             imgsz=320,
#             conf=0.25,
#             save=False,
#         )
#         result = results[0]

#         img = cv2.imread(str(image_path))

#         boxes = result.boxes.xyxy.cpu().numpy()

#         for i, box in enumerate(boxes):
#             x1, y1, x2, y2 = map(int, box)

#             crop = img[y1:y2, x1:x2]

#             save_path = INDIVIDUAL_HOLD_DIR / f"{image_path.stem}_box_{i}.jpg"
#             cv2.imwrite(str(save_path), crop)


if __name__ == "__main__":
    # train_1()
    train_seg(2)
    # extract_holds()
    # Load model
    # model = YOLO("yolov8n.yaml").load("yolov8n.pt")
    # # Train model on custom dataset
    # results = model.train(data="./object_detection/dataset/data.yaml", exist_ok=True)