from config import *
from ultralytics import YOLO

EPOCHS = 10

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


if __name__ == "__main__":
    train_1()
    # Load model
    # model = YOLO("yolov8n.yaml").load("yolov8n.pt")
    # # Train model on custom dataset
    # results = model.train(data="./object_detection/dataset/data.yaml", exist_ok=True)