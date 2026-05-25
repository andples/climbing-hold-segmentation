# COCS428-project
Author: andples
## Overview


This project detects and segments climbing holds and volumes on bouldering walls using deep learning. The goal is to provide the detection and segmentation backbone required for a future application that allows climbers to document and share spray wall routes digitally.

Two research objectives are addressed:

1. **Hold detection** — A YOLOv26l model trained on the Blackcreed Climbing Holds and Volumes dataset (1,700+ images) achieves a mAP50 of 0.887 and mAP50-95 of 0.772, substantially outperforming prior approaches (HoldFinder, VolumeFinder) which relied on classical techniques evaluated on fewer than five images.

2. **Instance segmentation** — Two solutions are provided: a YOLO+SAM2 multi-model pipeline for high-quality masks, and a standalone YOLOv26l-seg model for real-time inference. The segmentation model is 13× faster but requires significantly more VRAM and produces lower mask quality compared to the YOLO+SAM pipeline.


Read the full paper in `/report` for methodology, results, and comparisons with prior work.

# Setup
Python version: 3.12.3
Pip version: pip 24.0

You will need to have your own virtual environment or the same requirements installed into your global python environment.

Use the following to install the pip requirements: (Note: there is A LOT of dependencies and the 
environment will be ~6GB, I recommened using a venv and not installing globally)

## NOTE: A LOT OF TRAINING WAS DONE ON A RTX5090 WHICH REQUIRED CUSTOM INSTALLATIONS OF TORCH AND CUDA.
## IT IS NOT GUARANTEED THAT FOLLOWING THE GUIDE BELOW WILL WORK FOR YOUR MACHINE. GOOD LUCK!

# also feel free to use your own venv but no guarantee that will work

# 1. Create venv
python3.12 -m venv env
source env/bin/activate

# 2. Install PyTorch with CUDA 12.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128

# 3. Install remaining dependencies
pip install -r requirements.txt

# 4. Install dependencies
python app/fetch_dependencies.py

# 5. Run inference using pre-trained weights
python app/main.py

##
This project uses the "Climbing Holds and Volumes" dataset by Blackcreed.

Download the dataset from 
- [text](https://www.kaggle.com/datasets/andples/climbing-holds-and-volumes-det-seg-datasets)
OR
- [text]([private link removed])

and extract the contents of the dataset, seg-dataset into their respective folders inside of /app.
OR just unzip directly into /app and overwrite the empty directories.

Original Source: [(https://universe.roboflow.com/blackcreed-xpgxh/climbing-holds-and-volumes)]
License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)

Directories:

/app:
    main.py
        - simple entry-point into inference using our pretrained weights, and model performance testing
        on the test sets from the datasets
    /best_weights
        - Contains the final weights from training our YOLOv26l detection model and YOLOv26l-seg instance
        segmentation model.
    /dataset 
        - Empty by default download above ^
        - Blackcreed "Climbing holds and volumes dataset"
        - Used to train the classifier model. 
    /seg-dataset
        - Empty by default download above ^ (OR build using construct_dataset.py)
        - Custom dataset created by the yolov26 -> SAM pipeline.
        This dataset is curated to verify good training data
        for the yolov26-seg model.
    /individual_holds
        - Intermediary holds extracted from walls that have
        been fed into the classifier model. These holds
        are fed into SAM to generate image masks.
    /segment_anything
        - contains SAM configs.
        - Results from running the YOLO+SAM2 pipeline are stored in the directories below
        /detection_sam_masks
            /masks
                - Black and white hold masks for a specific image.
            /overlays
                - Overlayed images of the masks on top of original image.
    /test_images
        - Manually curated directories of specific imagse to
        illustrate / benchmark the performance of classification
        and segmentation models.
        /archive
            - Misc. images that were used for debugging
        /climbing_walls
            - Whole walls used classification model prediction.
        /holds
            - Individual holds used for segmentation model prediction.
        /HoldFinder
            - Images our models were tested on to compare with HoldFinder
            Source: J. Page and R. Green, “Climbing hold identification on a textured
            bouldering wall,” 2023, mechatronics Engineering / Computer Science
            and Software Engineering.
        /VolumeFinder
            - Images our models were tested on to compare with VolumeFinder
            Source: W. Georgeson and R. Green, “Climbing volume identification and differ-
            entiation on an untextured climbing wall,” 2023, electrical Engineering
            / Computer Science.
    config.py
        - Stores global variables used across files.
        - Contains folder relative path global variables and key imports.
    fetch_dependencies.py
        - Gets YOLO and SAM models required for inference and training. Needs to be ran before
        main.py will work with YOLO+SAM.
    train.py
        - Training the YOLO detection and segmentation models
    predict.py
        - Prediction using trained models
        - Defaults to using results from run and run-seg respectively, will only work
        if local training is done.
        /aining is done. Otherwise use main.py to run on our pretrained weights
    mask_wall.py
        - Mask a single wall at a time using the YOLO+SAM2 model pipeline.
    mask_helpers.py
        - Masking helpers used in YOLO+SAM2 prediction and the construting of the YOLO-seg dataset
        in construct_seg_dataset.py. 
    construct_seg_dataset.py
        - Using the trained YOLO detection model and SAM2 to build the YOLO-seg training dataset

/report:
    - Contains the pdf version of the final research paper.
