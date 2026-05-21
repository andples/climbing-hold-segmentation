# COCS428-project
Python version: 3.12.3
Pip version: pip 24.0

You will need to have your own virtual environment or the same requirements installed into your global python environment.

Use the following to install the pip requirements: (Note: there is A LOT of dependencies and the 
environment will be ~6GB, I recommened using a venv and not installing globally)

pip install -r requirements.txt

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
        -
    train.py
        - Training the YOLO detection and segmentation models
    predict.py
        - Prediction using trained models
        - Defaults to using results from run and run-seg respectively, will only work
        if local tr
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
