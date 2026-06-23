"""
compare_models.py
Compare YOLOv8s, YOLOv9t, RT-DETR-L on speed, accuracy, RAM.

Usage:
    python compare_models.py --cpu --save-json
"""

import argparse
import os
import sys
import json
import time
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from utils.common import load_config, setup_logger, resolve_weights

log = setup_logger("compare_models")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["yolov8s", "yolov9t", "rtdetr-l"])
    p.add_argument("--imgsz",  type=int, default=640)
    p.add_argument("--conf",   type=float, default=0.10)
    p.add_argument("--cpu",    action="store_true")
    p.add_argument("--data",   default=None)
    p.add_argument("--config", default="configs/train_config.yaml")
    p.add_argument("--save-json", action="store_true")
    p.add_argument("--save-html", action="store_true")
    return p.parse_args()


def benchmark_speed(model, imgsz, device, n_runs=20):
    import numpy as np
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
    # warmup
    for _ in range(3):
        model(dummy, imgsz=imgsz, verbose=False, device=device)
    t0 = time.time()
    for _ in range(n_runs):
        model(dummy, imgsz=imgsz, verbose=False, device=device)
    elapsed = time.time() - t0
    return elapsed / n_runs * 1000  # ms per image


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = "cpu" if args.cpu else "0"
    data_yaml = args.data or cfg["data_yaml"]

    from ultralytics import YOLO, RTDETR

    results = []
    for model_name in args.models:
        weights = resolve_weights(model_name, cfg)
        if not os.path.exists(weights):
            log.warning(f"No trained weights for {model_name}, skipping")
            continue

        log.info(f"\nBenchmarking {model_name}...")
        model = RTDETR(weights) if model_name == "rtdetr-l" else YOLO(weights)

        ms_per_img = benchmark_speed(model, args.imgsz, device)

        metrics = model.val(data=data_yaml, imgsz=args.imgsz, conf=args.conf,
                            device=device, split="val", verbose=False)

        r = {
            "model": model_name,
            "ms_per_image": round(ms_per_img, 2),
            "fps": round(1000 / ms_per_img, 1),
            "mAP50": round(float(metrics.box.map50), 4) if hasattr(metrics, "box") else None,
            "mAP50-95": round(float(metrics.box.map), 4) if hasattr(metrics, "box") else None,
            "precision": round(float(metrics.box.mp), 4) if hasattr(metrics, "box") else None,
            "recall": round(float(metrics.box.mr), 4) if hasattr(metrics, "box") else None,
        }
        results.append(r)
        log.info(f"  {model_name}: {r['fps']} FPS | mAP50={r['mAP50']} | Recall={r['recall']}")

    log.info("\n" + "=" * 70)
    log.info(f"{'MODEL':<12}{'FPS':>8}{'mAP50':>10}{'mAP50-95':>10}{'Precision':>11}{'Recall':>8}")
    for r in results:
        log.info(f"{r['model']:<12}{r['fps']:>8}{r['mAP50']:>10}{r['mAP50-95']:>10}"
                 f"{r['precision']:>11}{r['recall']:>8}")
    log.info("=" * 70)

    if args.save_json:
        os.makedirs("logs", exist_ok=True)
        with open("logs/comparison_results.json", "w") as f:
            json.dump(results, f, indent=2)
        log.info("Saved -> logs/comparison_results.json")

    if args.save_html:
        os.makedirs("logs", exist_ok=True)
        rows = "".join(
            f"<tr><td>{r['model']}</td><td>{r['fps']}</td><td>{r['mAP50']}</td>"
            f"<td>{r['mAP50-95']}</td><td>{r['precision']}</td><td>{r['recall']}</td></tr>"
            for r in results
        )
        html = f"""<html><head><title>Model Comparison</title></head><body>
<h1>Aerial Football Detector - Model Comparison</h1>
<table border="1" cellpadding="8">
<tr><th>Model</th><th>FPS</th><th>mAP50</th><th>mAP50-95</th><th>Precision</th><th>Recall</th></tr>
{rows}
</table></body></html>"""
        with open("logs/comparison_report.html", "w") as f:
            f.write(html)
        log.info("Saved -> logs/comparison_report.html")


if __name__ == "__main__":
    main()
