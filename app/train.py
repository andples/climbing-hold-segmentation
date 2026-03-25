from ultralytics import YOLO

def train_1():
    model = YOLO("yolov8m.yaml").load("yolov8m.pt")


if __name__ == "__main__":
    # Load model
    model = YOLO("yolov8n.yaml").load("yolov8n.pt")
    # Train model on custom dataset
    results = model.train(data="./object_detection/dataset/data.yaml", exist_ok=True)