# Aerial Football Detector (FINAL)

**Single-class football-only detector** for drone/aerial/broadcast footage.
YOLOv8s / YOLOv9t / RT-DETR-L, tuned to detect ONLY the football and reject
all false positives on players, referees, and crowd.

---

## What's Fixed In This Final Version

| Problem | Fix Applied |
|---|---|
| Model drew 100+ boxes on players | **Size filter**: rejects boxes >0.3% of frame area (player bodies measured at 0.6-1.3%) |
| Boxes drawn on tall player shapes | **Aspect filter**: rejects width/height ratio > 3.0 (football is round, ~1.0) |
| `nc=5` instead of `nc=1` in training | `data.yaml` fixed to single class `football` |
| Labels had wrong class IDs | `fix_labels.py` keeps only the football class, drops players/refs/keepers |
| Training crashed on Windows | `workers=0` default, absolute paths, no deprecated params |
| CUDA out of memory (4GB GPU) | `imgsz=640`, `batch=8` defaults (fits RTX 3050 4GB) |
| OneDrive PermissionError crashes | All file reads wrapped in try/except, skip locked files |
| Weights saved to wrong folder | Absolute `ROOT` path used for `project=` in `model.train()` |
| 100+ box explosion in inference | `max_det=3`, `conf=0.50`, `iou=0.25` (GreedyNMS-style aggressive merge) |

---

## Quick Start

```bash
pip install -r requirements.txt
python verify_install.py
```

### Train
```bash
python train.py --model yolov9t --epochs 100 --imgsz 640 --batch 8
```
(Remove nothing extra needed — GPU auto-detected. Add `--cpu` to force CPU.)

### Run on video
```bash
python infer_video.py --model yolov9t --video videos/input/drone.mp4 \
  --conf 0.50 --iou 0.25 --max-det 3 --max-box-frac 0.003 --max-aspect 3.0
```

Output saved automatically to `videos/output/<name>_detected.mp4`

---

## Key Inference Parameters (tune these if needed)

| Flag | Default | Effect if too many false positives | Effect if ball missed |
|---|---|---|---|
| `--conf` | 0.50 | Raise to 0.60 | Lower to 0.30-0.40 |
| `--max-box-frac` | 0.003 | Lower to 0.002 | Raise to 0.005-0.008 |
| `--max-aspect` | 3.0 | Lower to 2.0 | Raise to 4.0 |
| `--max-det` | 3 | Lower to 1 | Raise to 5 |
| `--iou` | 0.25 | Lower to 0.20 | Raise to 0.35 |

---

## Datasets Used

1. **Your original dataset** — `dataset/Soccer_New.v1i.yolov8/` (Roboflow export, fixed to single class)
2. **HuggingFace `martinjolif/football-ball-detection`** — clean single-class ball dataset
   ```bash
   hf download martinjolif/football-ball-detection --repo-type dataset --local-dir dataset/hf_football
   ```
3. **HuggingFace `keremberke/football-object-detection`** — full match footage incl. goal-mouth scenes
   ```bash
   python scripts/download_keremberke.py
   ```

### Combine datasets for best results (recommended order)
```bash
# Round 1: HuggingFace clean ball data
python train.py --model yolov9t --epochs 100 --imgsz 640 --batch 8 --data dataset/hf_football/data/data.yaml

# Round 2: keremberke (adds goal-net / full-match scenarios), fine-tunes Round 1 weights
python train.py --model yolov9t --epochs 50 --imgsz 640 --batch 8 --data dataset/keremberke_football/data.yaml

# Round 3: your original dataset, final fine-tune
python train.py --model yolov9t --epochs 30 --imgsz 640 --batch 8 --data dataset/Soccer_New.v1i.yolov8/data.yaml
```
Each round automatically loads the previous `best.pt` and continues training — knowledge accumulates.

---

## Project Structure

```
aerial_football_detector/
├── train.py                 # Train YOLOv8s/YOLOv9t/RT-DETR-L
├── evaluate.py               # mAP, Precision, Recall on val set
├── infer_video.py            # Video inference WITH size+aspect filter (key fix)
├── infer_image.py            # Single image / folder inference
├── compare_models.py         # Benchmark all 3 models
├── retrain.py                # One-command retrain on new data
├── verify_install.py         # Pre-flight check
├── fix_labels.py             # One-time label cleanup to football-only
├── requirements.txt
├── setup.py
│
├── configs/
│   ├── train_config.yaml     # NMS, SAHI, ball-mode settings (all tuned)
│   └── sahi_config.yaml      # GreedyNMS profiles
│
├── dataset/
│   └── Soccer_New.v1i.yolov8/
│       ├── train/{images,labels}/
│       ├── valid/{images,labels}/
│       └── data.yaml          # nc:1, names: {0: football}
│
├── models/weights/{yolov8s,yolov9t,rtdetr-l}/   # best.pt auto-saved here
│
├── scripts/
│   ├── extract_frames.py            # Pull frames from video
│   └── download_keremberke.py       # HuggingFace dataset -> YOLO converter
│
├── utils/
│   ├── common.py              # Logger, config, weight resolver
│   ├── dataset_utils.py       # Label validation (OneDrive-safe)
│   └── visualization.py       # Boxes, trails, HUD
│
└── videos/{input,output}/
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Still seeing player boxes | Lower `--max-box-frac` to 0.002, raise `--conf` to 0.60 |
| Ball missed in goal net | Train on `keremberke` dataset (includes goal-mouth scenes) |
| CUDA out of memory | Lower `--batch 4`, keep `--imgsz 640` |
| `PermissionError` on OneDrive | Already handled — files are skipped, not crashed on |
| Training saves to wrong folder | Already fixed — uses absolute `ROOT` path |
| `nc=5` shown during training | Check `data.yaml` has `nc: 1` and `names: {0: football}` |

---

*Aerial Football Detector v2.0 - Final. Single-class. False-positive filtered. Continuous ball tracking.*
