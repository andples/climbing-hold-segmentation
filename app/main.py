from predict import detection_predict_test, segmentation_hold_predict_test, model_test
from mask_wall import predict_directory_masks
from config import *

'''
This file uses the results from my training by default
if you are interested in re-training the model(s) you will
need to use the functions in train.py and predict.py yourself.

Requirement: Run fetch_dependencies.py to get SAM2 and YOLO models

Otherwise options (1-3) should work out the gate without requiring the
datasets to be downloaded. Options 4 and 5 test the models on the test set
so the datasets will have to be downloaded, and will error otherwise.
'''

def main(): 
    options = {
        "1": ("Detection predict", lambda: detection_predict_test(
            show_labels=False, show_conf=False, weights=BEST_WEIGHT_DET)),
        "2": ("YOLO+SAM predict", lambda: predict_directory_masks(
            input_dir=BASE_DIR / "test_images" / "climbing_walls",
            output_dir=BASE_DIR / "segment_anything" / "detection_sam_masks",
            detection_weights=BEST_WEIGHT_DET)),
        # a lot of memory is needed for large image sizes below
        # imgsz: 1920 was used on a rtx5090 to produce the final results 
        "3": ("Segmentation predict", lambda: segmentation_hold_predict_test(
            show_labels=False, show_conf=False, weights=BEST_WEIGHT_SEG, imgsz=320)),
        "4": ("Test detection model", lambda: model_test(
            BEST_WEIGHT_DET, DETECTION_DATASET_DIR / "data.yaml")),
        "5": ("Test segmentation model", lambda: model_test(
            BEST_WEIGHT_SEG, SEG_DATASET_DIR / "data.yaml")),
    }
    
    for key, (label, _) in options.items():
        print(f"  {key}. {label}")
    choice = input("\n> ").strip()
    
    if choice in options:
        options[choice][1]()
    else:
        print("Invalid choice.")

if __name__ == '__main__':
    main()