"""Evaluate instance segmentation methods against hand-annotated COCO masks.

Gold data: a COCO json (e.g. CVAT "COCO 1.0" export) with categories named "hold" and "volume",
plus the image folder. Reports COCO mask AP (class-aware and class-agnostic), mean latency and
peak VRAM, and saves everything to runs/eval/<name>.json.

    python experiments/eval_masks.py --gold data/gold/annotations.json --images data/gold/images \
        --method yolo-sam --sam native                 # pipeline as in the paper (SAM2.1-S, multimask)
    ... --method yolo-sam --sam sam2.1_l.pt          # any Ultralytics SAM checkpoint, incl. sam3.pt
    ... --method yolo-seg --imgsz 1920
    ... --method climbnet --climbnet-weights models/climbnet.pth   # needs detectron2

--conf is the score threshold used to collect predictions for AP (default 0.1, same for every
method). Timing is per image after one warm-up image and includes model inference + mask
post-processing, not image loading.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import DET_WEIGHTS, MODELS_DIR, RUNS_DIR, SEG_WEIGHTS, device  # noqa: E402

CLASS_NAMES = {0: "hold", 1: "volume"}


# --- methods: each returns callable(image_bgr) -> list of (class_id, score, bool mask HxW) ---

def yolo_sam(conf, sam):
    from ultralytics import YOLO
    det = YOLO(DET_WEIGHTS)

    if sam == "native":
        from yolo_sam import sam_predictor
        predictor = sam_predictor()

        def segment(img, boxes):
            with torch.inference_mode():
                predictor.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                out = []
                for b in boxes:
                    m, s, _ = predictor.predict(box=b, multimask_output=True)
                    out.append(m[np.argmax(s)] > 0.5)
                return out
    else:
        from ultralytics import SAM
        model = SAM(sam if "/" in sam else MODELS_DIR / sam)

        def segment(img, boxes):
            if len(boxes) == 0:
                return []
            r = model(img, bboxes=boxes.tolist(), verbose=False)[0]
            return list(r.masks.data.cpu().numpy() > 0.5)

    def run(img):
        r = det.predict(img, imgsz=1280, conf=conf, iou=0.7, max_det=500, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        masks = segment(img, boxes)
        return [(int(c), float(s), m) for c, s, m in
                zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), masks)]
    return run


def yolo_seg(conf, imgsz):
    from ultralytics import YOLO
    model = YOLO(SEG_WEIGHTS)

    def run(img):
        r = model.predict(img, imgsz=imgsz, conf=conf, max_det=500, retina_masks=True, verbose=False)[0]
        if r.masks is None:
            return []
        return [(int(c), float(s), m > 0.5) for c, s, m in
                zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.masks.data.cpu().numpy())]
    return run


def climbnet(conf, weights):
    # ClimbNet (github.com/cydivision/climbnet): detectron2 Mask R-CNN R50-FPN, classes
    # 0=Hold (incl. shaped volumes), 1=Volume (box volumes), 2=Downclimb (dropped here).
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 3
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = conf
    cfg.TEST.DETECTIONS_PER_IMAGE = 500
    cfg.MODEL.WEIGHTS = str(weights)
    cfg.MODEL.DEVICE = device()
    predictor = DefaultPredictor(cfg)

    def run(img):
        inst = predictor(img)["instances"].to("cpu")
        return [(int(c), float(s), m.numpy()) for c, s, m in
                zip(inst.pred_classes, inst.scores, inst.pred_masks) if int(c) in CLASS_NAMES]
    return run


# --- evaluation ---

def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def coco_eval(gold, preds, agnostic):
    if not preds:
        return {}
    dt = gold.loadRes(preds)
    ev = COCOeval(gold, dt, "segm")
    ev.params.maxDets = [100, 300, 1000]  # walls have hundreds of holds; COCO's default of 100 is too low
    ev.params.useCats = 0 if agnostic else 1
    ev.evaluate(); ev.accumulate(); ev.summarize()
    # with maxDets=[100, 300, 1000], AP rows use 1000 detections and the AR rows are AR@100/300/1000
    names = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR100", "AR300", "AR1000",
             "AR_small", "AR_medium", "AR_large"]
    return dict(zip(names, map(float, ev.stats)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--method", choices=["yolo-sam", "yolo-seg", "climbnet"], required=True)
    p.add_argument("--sam", default="native")
    p.add_argument("--imgsz", type=int, default=1920)
    p.add_argument("--climbnet-weights", type=Path)
    p.add_argument("--conf", type=float, default=0.1)
    p.add_argument("--name")
    a = p.parse_args()

    if a.method == "yolo-sam":
        run, label = yolo_sam(a.conf, a.sam), f"yolo-sam_{Path(a.sam).stem}"
    elif a.method == "yolo-seg":
        run, label = yolo_seg(a.conf, a.imgsz), f"yolo-seg_{a.imgsz}"
    else:
        run, label = climbnet(a.conf, a.climbnet_weights), "climbnet"
    name = a.name or label

    gold = COCO(str(a.gold))
    cat_ids = {c["name"].lower(): c["id"] for c in gold.loadCats(gold.getCatIds())}
    to_cat = {k: cat_ids[v] for k, v in CLASS_NAMES.items()}

    preds, times = [], []
    img_infos = gold.loadImgs(gold.getImgIds())
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for i, info in enumerate(img_infos):
        img = cv2.imread(str(a.images / Path(info["file_name"]).name))
        assert img is not None, f"missing image {info['file_name']}"
        if i == 0:
            run(img)  # warm-up
        cuda_sync(); t = time.perf_counter()
        out = run(img)
        cuda_sync(); times.append(time.perf_counter() - t)
        for cls, score, m in out:
            if m.shape != img.shape[:2]:
                m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            rle = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
            rle["counts"] = rle["counts"].decode()
            preds.append({"image_id": info["id"], "category_id": to_cat[cls], "segmentation": rle, "score": score})
        print(f"[{i + 1}/{len(img_infos)}] {info['file_name']}: {len(out)} instances, {times[-1]:.2f}s")

    result = {
        "name": name, "args": {k: str(v) for k, v in vars(a).items()},
        "n_images": len(img_infos), "n_predictions": len(preds),
        "sec_per_image": float(np.mean(times)),
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else device(),
        "class_aware": coco_eval(gold, preds, agnostic=False),
        "class_agnostic": coco_eval(gold, preds, agnostic=True),
    }
    out_dir = RUNS_DIR / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "args"}, indent=2))


if __name__ == "__main__":
    main()
