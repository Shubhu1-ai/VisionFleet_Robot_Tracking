"""Evaluate the fine-tuned marker detector on the held-out test split."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

import config
from scripts import common
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=config.MARKER_MODEL_PATH)
    parser.add_argument("--imgsz", type=int, default=config.MARKER_DETECTION_IMAGE_SIZE)
    parser.add_argument("--conf", type=float, default=config.MARKER_DETECTION_CONFIDENCE)
    parser.add_argument("--runs", type=int, default=2)
    return parser.parse_args()


def timed_inference(model, image_paths, imgsz, conf, runs):
    frames = [cv2.imread(str(path)) for path in image_paths]
    frames = [frame for frame in frames if frame is not None]
    for frame in frames:
        model.predict(frame, imgsz=imgsz, conf=conf, device="cpu", verbose=False)
    times = []
    for _ in range(runs):
        for frame in frames:
            started = time.perf_counter()
            model.predict(frame, imgsz=imgsz, conf=conf, device="cpu", verbose=False)
            times.append(time.perf_counter() - started)
    milliseconds = np.asarray(times) * 1000.0
    return {
        "frames": len(times),
        "mean_ms": float(milliseconds.mean()),
        "median_ms": float(np.median(milliseconds)),
        "fps": float(1000.0 / milliseconds.mean()),
    }


def main():
    args = parse_args()
    data_yaml = common.write_resolved_yaml()
    model = YOLO(str(args.model))
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        conf=0.001,
        iou=0.6,
        device="cpu",
        project=str(common.RUNS_DIR),
        name="eval_test",
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    test_images = sorted((common.DATA_DIR / "images" / "test").glob("*.jpg"))
    speed = timed_inference(model, test_images, args.imgsz, args.conf, args.runs)
    names = list(model.names.values())
    ap50 = [float(value) for value in metrics.box.ap50]
    result = {
        "test_images": len(test_images),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "per_class_mAP50": {name: round(value, 4) for name, value in zip(names, ap50)},
        "inference_imgsz": args.imgsz,
        "cpu_mean_ms": round(speed["mean_ms"], 1),
        "cpu_median_ms": round(speed["median_ms"], 1),
        "cpu_fps": round(speed["fps"], 1),
    }
    print(json.dumps(result, indent=2))
    output = common.RUNS_DIR / "eval_results.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
