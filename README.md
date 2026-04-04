# COCS428-project
This project uses the "Climbing Holds and Volumes" dataset by Blackcreed.

Source: [(https://universe.roboflow.com/blackcreed-xpgxh/climbing-holds-and-volumes)]
License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)


#
Directories:

/app:
    /dataset 
        - Blackcreed "Climbing holds and volumes dataset"
        - Used to train the classifier model. 
        - Empty by default can be downloaded by:
            - 
    /seg-dataset
        - Custom dataset created by the yolov8 -> SAM pipeline.
        This dataset is curated to verify good training data
        for the yolov8-seg model.
        - 
    /individual_holds
        - Intermediary holds extracted from walls that have
        been fed into the classifier model. These holds
        are fed into SAM to generate image masks.
    /segment_anything
        - contains SAM configs.
    /test_images
        - Manually curated directories of specific imagse to
        illustrate / benchmark the performance of classification
        and segmentation models.
        /climb_walls
            - Whole walls used classification model prediction.
        /holds
            - Individual holds used for segmentation model prediction.
    config.py
        -
    download_models.py
        -
    train.py
        -
    predict.py
        -
    mask.py
        -
    construct_seg_dataset.py
        -
    main.py
        -

report:
    - Contains the pdf version of the research paper.


#