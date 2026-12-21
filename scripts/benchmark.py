"""Measure stage 3 latency and ID stability on this PC."""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

import config
from scripts.make_stage3_demo import CLIP_PATH, DEMO_MAIN_FRAMES
from src.byte_track import ByteTracker
from src.detector import Detector

RESULTS_PATH = ROOT / "runs" / "stage3_benchmark.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline-runs", type=int, default=3)
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--detector-passes", type=int, default=2)
    parser.add_argument("--obstacle-frames", type=int, default=60)
    parser.add_argument("--id-frames", type=int, default=DEMO_MAIN_FRAMES)
    return parser.parse_args()


def open_clip(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open clip: {path}")
    return capture


def read_frame(capture, path):
    ok, frame = capture.read()
    if not ok:
        capture.release()
        capture = open_clip(path)
        ok, frame = capture.read()
    if not ok:
        raise RuntimeError(f"Cannot read frames from {path}")
    if (frame.shape[1], frame.shape[0]) != config.FRAME_SIZE:
        frame = cv2.resize(frame, config.FRAME_SIZE, interpolation=cv2.INTER_AREA)
    return capture, frame


def measure_pipeline(runs, frames):
    command = [
        sys.executable,
        "main.py",
        "--headless",
        "--video",
        str(CLIP_PATH),
        "--max-frames",
        str(frames),
    ]
    values = []
    for _ in range(runs):
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip())
        match = re.search(r"Wall clock: ([\d.]+) s \| Average FPS: ([\d.]+)", result.stdout)
        if not match:
            raise RuntimeError(f"Unexpected main.py output: {result.stdout.strip()}")
        values.append(float(match.group(2)))
        print(f"pipeline run: {match.group(2)} FPS ({match.group(1)} s)", flush=True)
    return {
        "frames_per_run": frames,
        "runs": runs,
        "fps_values": values,
        "fps_mean": round(float(np.mean(values)), 2),
        "fps_min": round(float(np.min(values)), 2),
        "fps_max": round(float(np.max(values)), 2),
    }


def measure_detector(detector, path, passes, limit=None):
    probe = open_clip(path)
    clip_frames = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
    probe.release()
    per_pass = clip_frames if limit is None else limit
    capture = open_clip(path)
    times = []
    try:
        for _ in range(passes):
            for _ in range(per_pass):
                capture, frame = read_frame(capture, path)
                started = time.perf_counter()
                detector.detect(frame)
                times.append((time.perf_counter() - started) * 1000.0)
    finally:
        capture.release()
    values = np.asarray(times)
    return {
        "calls": int(values.size),
        "mean_ms": round(float(values.mean()), 1),
        "median_ms": round(float(np.median(values)), 1),
        "fps": round(float(1000.0 / values.mean()), 1),
    }


def measure_ids(detector, path, total_frames):
    tracker = ByteTracker()
    canonical = {}
    ids_by_class = {name: set() for name in config.MARKER_CLASSES}
    all_ids = set()
    switch_events = []
    missing_frames = 0
    capture = open_clip(path)
    try:
        for frame_index in range(total_frames):
            capture, frame = read_frame(capture, path)
            tracks = tracker.update(detector.detect(frame))
            active = [track for track in tracks if track.active]
            active_by_class = {}
            for track in active:
                all_ids.add(track.track_id)
                ids_by_class.setdefault(track.class_name, set()).add(track.track_id)
                active_by_class.setdefault(track.class_name, track.track_id)
            for class_name in config.MARKER_CLASSES:
                if class_name not in active_by_class:
                    missing_frames += 1
            for class_name, track_id in active_by_class.items():
                if class_name not in canonical:
                    canonical[class_name] = track_id
                elif canonical[class_name] != track_id:
                    switch_events.append(
                        {
                            "frame": frame_index,
                            "class": class_name,
                            "from": canonical[class_name],
                            "to": track_id,
                        }
                    )
                    canonical[class_name] = track_id
    finally:
        capture.release()
    return {
        "frames": total_frames,
        "unique_ids": sorted(all_ids),
        "ids_by_class": {name: sorted(ids) for name, ids in ids_by_class.items()},
        "id_switches": len(switch_events),
        "switch_events": switch_events[:10],
        "missing_class_frames": missing_frames,
    }


def run_tests():
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    output = (result.stdout + result.stderr).strip()
    match = re.search(r"(\d+) passed", output)
    return {
        "returncode": result.returncode,
        "passed": int(match.group(1)) if match else 0,
        "summary": output.splitlines()[-1] if output else "",
    }


def main():
    args = parse_args()
    print("Measuring full pipeline with main.py...", flush=True)
    pipeline = measure_pipeline(args.pipeline_runs, args.frames)
    print("Running tests...", flush=True)
    tests = run_tests()

    marker_detector = Detector(
        model_path=config.MARKER_MODEL_PATH,
        confidence=config.MARKER_DETECTION_CONFIDENCE,
        classes=config.MARKER_CLASSES,
        image_size=config.MARKER_DETECTION_IMAGE_SIZE,
        download=False,
    )
    print("Measuring marker detector...", flush=True)
    marker = measure_detector(marker_detector, CLIP_PATH, args.detector_passes)
    print("Measuring ID stability...", flush=True)
    ids = measure_ids(marker_detector, CLIP_PATH, args.id_frames)
    print("Measuring obstacle detector...", flush=True)
    obstacle = measure_detector(Detector(), CLIP_PATH, 1, limit=args.obstacle_frames)

    report = {
        "machine": "13th Gen Intel Core i5-13450HX, CPU only",
        "clip": str(CLIP_PATH.relative_to(ROOT)),
        "full_pipeline": pipeline,
        "marker_detector": marker,
        "obstacle_detector": obstacle,
        "id_stability": ids,
        "tests": tests,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
