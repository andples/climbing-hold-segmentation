# v2 experiments: runbook

Everything here runs on the GPU machine (an RTX 5090 was used). Run all commands from the repo root. Each step lists its output and the part of the paper it fills.

## 0. Setup

```bash
git clone git@github.com:andples/climbing-hold-segmentation.git && cd climbing-hold-segmentation
git checkout v2-experiments
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # Blackwell needs cu128+
pip install -r requirements.txt pycocotools pyyaml
mkdir -p models && python src/fetch_models.py
nvidia-smi   # check nothing else is using the GPU before timing runs
```

Download the Blackcreed dataset from Roboflow Universe in YOLO format, and unzip it to `data/detection/`.

## 1. Duplicate check and grouped re-split (~10 min, CPU)

```bash
python experiments/check_leakage.py data/detection                                   # report only
python experiments/check_leakage.py data/detection --resplit data/detection_grouped   # new split
```

Save the printed report. Its numbers go in the paper's Data section ("N photos shared across splits; X% of test images had a copy in train/valid").

If the report says no photos are shared, skip step 2. Use `data/detection` everywhere below and keep the v1 weights.

## 2. Retrain the detector on the grouped split (~12 h at ~90 s/epoch)

```bash
python src/train.py detect --data data/detection_grouped/data.yaml --name det_grouped
python src/main.py eval-detect --data data/detection_grouped/data.yaml --weights runs/det_grouped/weights/best.pt --split valid
python src/main.py eval-detect --data data/detection_grouped/data.yaml --weights runs/det_grouped/weights/best.pt --split test
```

These fill the "Test (source-grouped)" row of Table I. The run can go in the background with `nohup ... &` or inside tmux.

## 3. Pseudo-label and retrain YOLO26l-seg (~2 h labelling + ~8 h training)

Labelling uses the grouped detector, so the teacher has never seen the test walls:

```bash
python src/construct_seg_dataset.py splits --det-data data/detection_grouped \
    --weights runs/det_grouped/weights/best.pt --out data/segmentation_grouped
python src/train.py segment --data data/segmentation_grouped/data.yaml --name seg_grouped
```

## 4. Hand-annotated mask benchmark (2–4 days, human time)

1. Pick 30–50 images:
   - roughly 2/3 from `data/detection_grouped/test/images`, spread across different gyms;
   - roughly 1/3 your own photos of local spray walls, since these are the target use case.
2. Annotate them in CVAT (self-hosted or app.cvat.ai):
   - Labels: `hold` and `volume`. Use the same definition as Blackcreed: a volume is a large feature you stand on.
   - Use the SAM-assisted polygon tool, but **correct every mask by hand**. The benchmark's whole purpose is to be independent of SAM, so write down how many masks you corrected.
3. Export as **COCO 1.0** to:
   - `data/gold/annotations.json`
   - `data/gold/images/`
4. Note the number of images, holds and volumes for the paper.

## 5. Mask evaluation (~1 h total)

Point the methods at the grouped weights first:

```bash
cp runs/det_grouped/weights/best.pt weights/detection.pt
cp runs/seg_grouped/weights/best.pt weights/segmentation.pt
```

Run every method on the gold set. Each command writes `runs/eval/<name>.json`.

```bash
G="--gold data/gold/annotations.json --images data/gold/images"
python experiments/eval_masks.py $G --method yolo-sam --sam native          # paper's pipeline (SAM2.1-S, multimask)
python experiments/eval_masks.py $G --method yolo-sam --sam sam2.1_s.pt
python experiments/eval_masks.py $G --method yolo-sam --sam sam2.1_l.pt
python experiments/eval_masks.py $G --method yolo-sam --sam sam3.pt         # see SAM3 note
python experiments/eval_masks.py $G --method yolo-seg --imgsz 640
python experiments/eval_masks.py $G --method yolo-seg --imgsz 1280
python experiments/eval_masks.py $G --method yolo-seg --imgsz 1920
python experiments/eval_masks.py $G --method climbnet --climbnet-weights models/climbnet.pth   # optional, see below
python experiments/summarize.py            # markdown table
python experiments/summarize.py --latex    # rows for Table II
```

**Settings.** AP uses `--conf 0.1` for every method. For deployment timing at the 0.5 threshold used in the demo, add `--conf 0.5 --name <x>_conf05`. Report both class-aware AP and class-agnostic ("agn.") AP. ClimbNet defines volumes differently (it counts shaped volumes as holds), so the class-agnostic column is the fair comparison for it.

**SAM3.** Ultralytics 8.4 supports SAM3 with box prompts, but the checkpoint is gated. Request access at https://huggingface.co/facebook/sam3, then download `sam3.pt` into `models/`. If the box-prompt call fails, drop that row; SAM2.1-S vs -L still gives the "does a stronger teacher help" result.

**ClimbNet (optional).** It needs detectron2, which has to be built from source for the 5090 (`pip install 'git+https://github.com/facebookresearch/detectron2.git'` with matching CUDA). Use a separate venv if it fights with the main one. The weights are on the Google Drive linked from https://github.com/cydivision/climbnet. If it won't build within an hour, leave it out, or run it on CPU (its timing then doesn't belong in the table).

## 6. Into the paper

| Result | Goes to |
|---|---|
| Step 1 report | Data section and the Table I discussion |
| Step 2 metrics | Table I, last row |
| Step 5 table | Table II, plus the Segmentation and Speed paragraphs |
| One failure mode spotted in the step 5 overlays | Limitations |

Also copy the `runs/eval/*.json` files somewhere permanent; they are the raw results.
