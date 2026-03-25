from ultralytics import YOLO
from config import *
import os

def get_models():
    '''
    '''
    os.makedirs(MODELS_DIR, exist_ok=True)
    for model_name in MODELS:
        model_path = os.path.join(MODELS_DIR, model_name)

        if not os.path.exists(model_path):
            print(f"Downloading model: {model_name}")
            model = YOLO(model_name)
            model.save(model_path)
        else:
            print(f"Model: {model_name} already exists at {model_path}")



if __name__ == '__main__':
    get_models()
