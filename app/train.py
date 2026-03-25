from config import *
from ultralytics import YOLO

def train_1():
    model = YOLO(MODELS_DIR / MAIN_MODEL)
    # FINISH


if __name__ == "__main__":
    train_1()
    # Load model
    # model = YOLO("yolov8n.yaml").load("yolov8n.pt")
    # # Train model on custom dataset
    # results = model.train(data="./object_detection/dataset/data.yaml", exist_ok=True)