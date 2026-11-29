"""Run the pretrained models on the example images in images/walls.

    python src/main.py detect        # YOLO26l boxes             -> runs/detect/
    python src/main.py yolo-sam      # YOLO26l + SAM2.1 masks     -> runs/yolo_sam/
    python src/main.py segment       # YOLO26l-seg masks          -> runs/segment/
    python src/main.py eval-detect   # metrics on data/detection test split
    python src/main.py eval-segment  # metrics on data/segmentation test split

Options: --source DIR_OR_IMAGE, --imgsz N (segment defaults to 1920, which needs a large GPU).
"""
import argparse
import time

from config import WALLS_DIR, DET_WEIGHTS, SEG_WEIGHTS, DETECTION_DATASET_DIR, SEG_DATASET_DIR


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["detect", "yolo-sam", "segment", "eval-detect", "eval-segment"])
    p.add_argument("--source", default=WALLS_DIR)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--data", help="dataset yaml for eval-* (default: data/<detection|segmentation>/data.yaml)")
    p.add_argument("--weights", help="weights for eval-* (default: weights/<detection|segmentation>.pt)")
    a = p.parse_args()

    import predict
    start = time.time()
    if a.command == "detect":
        predict.detect(a.source, imgsz=a.imgsz or predict.DET_IMGSZ)
    elif a.command == "segment":
        predict.segment(a.source, imgsz=a.imgsz or predict.SEG_IMGSZ)
    elif a.command == "yolo-sam":
        from yolo_sam import predict_directory
        predict_directory(a.source)
    elif a.command == "eval-detect":
        predict.evaluate(a.weights or DET_WEIGHTS, a.data or DETECTION_DATASET_DIR / "data.yaml", a.split, a.imgsz)
    elif a.command == "eval-segment":
        predict.evaluate(a.weights or SEG_WEIGHTS, a.data or SEG_DATASET_DIR / "data.yaml", a.split, a.imgsz,
                         is_seg=True)
    print(f"Done in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
