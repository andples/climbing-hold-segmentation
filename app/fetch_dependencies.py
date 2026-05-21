from ultralytics import YOLO
from config import *
import kaggle
import wget
import os
import zipfile
import urllib.request


def get_sam(model_name, model_path):
    if not os.path.exists(model_path):
        wget.download('https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt', out=model_path)
    else:
        print(f"Model: {model_name} already exists at {model_path}")

def get_models():
    '''
    '''
    os.makedirs(MODELS_DIR, exist_ok=True)
    for model_name in MODELS:
        model_path = os.path.join(MODELS_DIR, model_name)
        if 'sam' in model_name:
            get_sam(model_name, model_path)
        else:
            if not os.path.exists(model_path):
                print(f"Downloading model: {model_name}")
                model = YOLO(model_name)
                model.save(model_path)
            else:
                print(f"Model: {model_name} already exists at {model_path}")


if __name__ == '__main__':
    get_models()