"""
fix_labels.py
Fixes YOLO label files to be football-only (class 0).
Keeps ONLY annotations matching FOOTBALL_CLASS_ID, remaps to class 0,
drops all other classes (players, goalkeepers, referees).

Run:
    python fix_labels.py
"""

import os
import glob
from pathlib import Path

FOOTBALL_CLASS_ID = 0   # change if your dataset's ball is a different class
DATASET_ROOT = "dataset/Soccer_New.v1i.yolov8"
SPLITS = ["train", "valid", "test"]


def fix_split(split_dir, football_class_id):
    label_dir = os.path.join(split_dir, "labels")
    if not os.path.exists(label_dir):
        return 0, 0, 0

    fixed = kept = removed = 0
    for label_path in glob.glob(os.path.join(label_dir, "*.txt")):
        try:
            with open(label_path, "r") as f:
                lines = f.readlines()
        except (PermissionError, OSError):
            continue

        new_lines = []
        changed = False
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            try:
                cls_id = int(parts[0])
            except ValueError:
                continue
            if cls_id == football_class_id:
                parts[0] = "0"
                new_lines.append(" ".join(parts) + "\n")
                kept += 1
            else:
                removed += 1
                changed = True

        if len(new_lines) != len(lines) or changed:
            try:
                with open(label_path, "w") as f:
                    f.writelines(new_lines)
                fixed += 1
            except (PermissionError, OSError):
                continue

    return fixed, kept, removed


def main():
    print("=" * 60)
    print("  AERIAL FOOTBALL DETECTOR - Label Fixer")
    print("=" * 60)
    print(f"Football class ID: {FOOTBALL_CLASS_ID}\n")

    total_fixed = total_kept = total_removed = 0
    for split in SPLITS:
        split_dir = os.path.join(DATASET_ROOT, split)
        if not os.path.exists(split_dir):
            continue
        fixed, kept, removed = fix_split(split_dir, FOOTBALL_CLASS_ID)
        total_fixed += fixed
        total_kept += kept
        total_removed += removed
        print(f"[{split:6s}] files modified: {fixed:4d} | football kept: {kept:5d} | removed: {removed:5d}")

    print("\n" + "=" * 60)
    print(f"  TOTAL modified: {total_fixed} | kept: {total_kept} | removed: {total_removed}")
    print("=" * 60)

    if total_kept == 0:
        print("\nWARNING: 0 football annotations kept!")
        print("Check your label files - football may not be class", FOOTBALL_CLASS_ID)
    else:
        print("\nDone. Now run training:")
        print("  python train.py --model yolov9t --epochs 100 --imgsz 640 --batch 8")


if __name__ == "__main__":
    main()
