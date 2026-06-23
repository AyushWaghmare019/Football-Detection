"""
verify_install.py
Checks dependencies, GPU, file structure before training/inference.

Usage:
    python verify_install.py
"""

import sys
import os
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

GREEN, YELLOW, RED, RESET = "\033[92m", "\033[93m", "\033[91m", "\033[0m"

errors, warnings = [], []


def ok(msg):   print(f"  {GREEN}[OK] {msg}{RESET}")
def warn(msg): print(f"  {YELLOW}[!]  {msg}{RESET}"); warnings.append(msg)
def fail(msg): print(f"  {RED}[X]  {msg}{RESET}"); errors.append(msg)


print("\n=== 1. Python Version ===")
v = sys.version_info
ok(f"Python {v.major}.{v.minor}.{v.micro}") if v >= (3, 9) else fail("Need Python 3.9+")

print("\n=== 2. Core Dependencies ===")
deps = {
    "torch": "PyTorch", "ultralytics": "Ultralytics", "cv2": "OpenCV",
    "numpy": "NumPy", "PIL": "Pillow", "yaml": "PyYAML",
}
for mod, label in deps.items():
    try:
        __import__(mod)
        ok(label)
    except ImportError:
        fail(f"{label} not installed")

print("\n=== 3. GPU ===")
try:
    import torch
    if torch.cuda.is_available():
        ok(f"CUDA GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"  {YELLOW}[i]  No GPU detected - will use --cpu{RESET}")
except ImportError:
    fail("PyTorch not found")

print("\n=== 4. Project Files ===")
required = [
    "train.py", "evaluate.py", "infer_video.py", "infer_image.py",
    "configs/train_config.yaml", "configs/sahi_config.yaml",
    "dataset/Soccer_New.v1i.yolov8/data.yaml",
    "utils/common.py", "utils/dataset_utils.py", "utils/visualization.py",
]
for f in required:
    path = os.path.join(ROOT, f)
    ok(f) if os.path.exists(path) else fail(f"Missing: {f}")

print("\n=== 5. Trained Weights ===")
for model_name in ["yolov8s", "yolov9t", "rtdetr-l"]:
    best = os.path.join(ROOT, "models/weights", model_name, "best.pt")
    if os.path.exists(best):
        size_mb = os.path.getsize(best) / 1024 / 1024
        ok(f"{model_name}: best.pt ({size_mb:.1f} MB)")
    else:
        print(f"  {YELLOW}[i]  {model_name}: no best.pt yet{RESET}")

print("\n" + "=" * 55)
if not errors:
    print(f"{GREEN}ALL CHECKS PASSED{RESET}")
    print("\nQuick start:")
    print("  python train.py --model yolov9t --epochs 100 --imgsz 640 --batch 8")
    print("  python infer_video.py --model yolov9t --video videos/input/drone.mp4 --conf 0.50 --iou 0.25 --max-det 3")
else:
    print(f"{RED}{len(errors)} ERROR(S){RESET}")
    for e in errors:
        print(f"  - {e}")
print("=" * 55)

sys.exit(1 if errors else 0)
