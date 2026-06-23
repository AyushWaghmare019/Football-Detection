"""
retrain.py
Easy retraining when you add new images. Loads existing best.pt and fine-tunes.

Usage:
    python retrain.py --model yolov9t --epochs 50
    python retrain.py --model yolov9t --epochs 50 --data dataset/keremberke_football/data.yaml
"""

import argparse
import os
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from utils.common import load_config, setup_logger
from utils.dataset_utils import print_dataset_summary, validate_labels, check_tiny_objects

log = setup_logger("retrain")
SUPPORTED_MODELS = ["yolov8s", "yolov9t", "rtdetr-l"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",    default="yolov9t", choices=SUPPORTED_MODELS)
    p.add_argument("--epochs",   type=int, default=50)
    p.add_argument("--imgsz",    type=int, default=640)
    p.add_argument("--batch",    type=int, default=8)
    p.add_argument("--cpu",      action="store_true")
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--fix-labels", action="store_true")
    p.add_argument("--config",   default="configs/train_config.yaml")
    p.add_argument("--dataset",  default="dataset/Soccer_New.v1i.yolov8")
    p.add_argument("--data",     default=None, help="Override data.yaml path directly")
    return p.parse_args()


def run_cmd(cmd, label=""):
    log.info(f"\n> {label or ' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(ROOT))
    if result.returncode != 0:
        log.error(f"Command failed: {' '.join(cmd)}")
        sys.exit(result.returncode)


def validate_dataset(dataset_root, fix=False):
    all_ok = True
    for split in ["train", "valid"]:
        label_dir = os.path.join(dataset_root, split, "labels")
        if not os.path.exists(label_dir):
            continue
        bad = validate_labels(label_dir, expected_class=0)
        n_tiny = check_tiny_objects(label_dir)
        if bad:
            log.warning(f"[{split}] {len(bad)} files with non-football classes")
            if fix:
                from utils.dataset_utils import remap_labels_to_football_only
                fixed = remap_labels_to_football_only(label_dir, football_class_id=0)
                log.info(f"[{split}] Auto-fixed {fixed} files")
            else:
                all_ok = False
        else:
            log.info(f"[{split}] All labels are football-only (class 0)")
        log.info(f"[{split}] Tiny football annotations: {n_tiny}")
    return all_ok


def main():
    args = parse_args()
    cfg  = load_config(args.config)

    log.info("=" * 60)
    log.info("  AERIAL FOOTBALL DETECTOR - RETRAINING")
    log.info("=" * 60)

    dataset_root = args.dataset if not args.data else str(Path(args.data).parent)

    print_dataset_summary(dataset_root)
    ok = validate_dataset(dataset_root, fix=args.fix_labels)

    if not ok and not args.fix_labels:
        log.error("Dataset validation failed. Run with --fix-labels.")
        sys.exit(1)

    if args.validate_only:
        log.info("Validate-only mode - done.")
        return

    train_cmd = [sys.executable, "train.py", "--model", args.model,
                "--epochs", str(args.epochs), "--imgsz", str(args.imgsz),
                "--batch", str(args.batch)]
    if args.cpu:
        train_cmd.append("--cpu")
    if args.data:
        train_cmd += ["--data", args.data]

    run_cmd(train_cmd, label=f"Training {args.model} for {args.epochs} epochs")

    eval_cmd = [sys.executable, "evaluate.py", "--model", args.model,
               "--imgsz", str(args.imgsz), "--conf", "0.10", "--save-json"]
    if args.cpu:
        eval_cmd.append("--cpu")
    run_cmd(eval_cmd, label="Evaluating new weights")

    log.info("\nRETRAINING COMPLETE")
    log.info(f"Best weights: models/weights/{args.model}/best.pt")
    log.info(f"Run inference: python infer_video.py --model {args.model} "
             f"--video videos/input/drone.mp4 --conf 0.50 --iou 0.25 --max-det 3")


if __name__ == "__main__":
    main()
