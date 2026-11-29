# Climbing hold detection and segmentation

Detects and segments climbing holds and volumes in photos of bouldering walls, as a backbone for digitally recording and sharing spray-wall problems.

![YOLO+SAM2 masks on a spray wall](results/yolo_sam/overlays/spray_overlay.jpg)

There are two ways to get instance masks:

- **YOLO + SAM2.** A fine-tuned YOLO26l detector finds holds, and each box is used as a prompt for SAM2.1. This gives the best masks, at ~3.4 s per image.
- **YOLO26l-seg.** A single model trained on masks produced by the pipeline above. It is ~13× faster but gives lower-quality masks.

| Model | Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| YOLO26l detection | validation | 0.909 | 0.858 | 0.887 | 0.772 |
| YOLO26l detection | test | 0.924 | 0.917 | 0.951 | 0.827 |
| YOLO26l-seg (mask) | test | 0.712 | 0.667 | 0.701 | 0.537 |

Methods and limitations are in the [paper](paper/climbing_hold_segmentation.pdf).

## Quick start

Requires Python 3.12. Install [PyTorch](https://pytorch.org/get-started/locally/) for your platform first.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/fetch_models.py           # SAM2.1 checkpoint and YOLO26 base models -> models/

python src/main.py detect            # boxes        -> runs/detect/
python src/main.py yolo-sam          # SAM2 masks   -> runs/yolo_sam/
python src/main.py segment --imgsz 640   # YOLO-seg -> runs/segment/
```

The fine-tuned weights are in `weights/`. By default the commands run on the example walls in `images/walls`; pass `--source` to use your own images. Inference runs on CUDA, Apple Silicon (MPS) or CPU. The paper's YOLO-seg results used `--imgsz 1920`, which needs a GPU with about 24 GB of memory.

Class 0 is a hold and class 1 is a volume.

## Dataset

Training uses the **Climbing Holds and Volumes** dataset by Blackcreed (CC BY 4.0). It is not included here. To get it:

1. Download it from [Roboflow Universe](https://universe.roboflow.com/blackcreed-xpgxh/climbing-holds-and-volumes) in YOLO format.
2. Unzip it into `data/detection/`, so that `data/detection/data.yaml` exists.

The segmentation dataset is generated from it with the YOLO+SAM pipeline:

```bash
python src/construct_seg_dataset.py label      # pseudo-label every image -> data/segmentation/all
python src/construct_seg_dataset.py review     # optional manual review (d = delete, k = keep, q = quit)
python src/construct_seg_dataset.py partition  # 7:2:1 train/valid/test split + data.yaml
```

## Training and evaluation

```bash
python src/train.py detect  --epochs 500
python src/train.py segment --epochs 300
python src/main.py eval-detect  --split valid
python src/main.py eval-segment
python src/plotting.py runs/train_detect   # training curves
```

The hyperparameters are in `src/train.py`. The final models were trained on an RTX 5090.

## Layout

```
src/        code (config, inference, YOLO+SAM pipeline, dataset construction, training)
weights/    fine-tuned detection and segmentation weights
images/     example wall images
results/    outputs reported in the paper
paper/      write-up
```

## History

This started as a computer vision course project at the University of Canterbury (March–May 2026). The commits up to May 2026 are that original development. Datasets, intermediate crops and third-party test images were removed from them before publishing, so some early commits will not run as-is. Later commits clean the project up for release and continue the research.

## Acknowledgements and citations

- Dataset: Blackcreed, *Climbing Holds and Volumes Dataset*, Roboflow Universe, 2024. https://universe.roboflow.com/blackcreed-xpgxh/climbing-holds-and-volumes. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- N. Ravi et al., *SAM 2: Segment Anything in Images and Videos*, arXiv:2408.00714, 2024.
- G. Jocher et al., *Ultralytics YOLO*, https://github.com/ultralytics/ultralytics.

```bibtex
@misc{blackcreed2024climbing,
  title        = {Climbing Holds and Volumes Dataset},
  author       = {Blackcreed},
  howpublished = {Roboflow Universe},
  url          = {https://universe.roboflow.com/blackcreed-xpgxh/climbing-holds-and-volumes},
  year         = {2024},
  note         = {License: CC BY 4.0}
}
```

Supervised by Richard Green, University of Canterbury.

## License

The code is MIT licensed. The weights in `weights/` are derived from the CC BY 4.0 dataset above, so please credit it if you use them.
