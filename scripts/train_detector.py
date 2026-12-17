"""Fine-tune YOLO11n on the robot-marker dataset and copy the best weights to models/."""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from scripts import common
from src.detector import ensure_model
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--imgsz", type=int, default=config.MARKER_DETECTION_IMAGE_SIZE)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="robot_markers")
    return parser.parse_args()


def main():
    args = parse_args()
    data_yaml = common.write_resolved_yaml()
    base_model = common.ROOT / "yolo11n.pt"
    if not base_model.exists():
        ensure_model(base_model)
    model = YOLO(str(base_model))
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(common.RUNS_DIR),
        name=args.name,
        exist_ok=True,
        seed=0,
        deterministic=True,
        patience=10,
        mosaic=0.6,
        close_mosaic=8,
        plots=False,
        verbose=True,
    )
    best = common.RUNS_DIR / args.name / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Training did not produce {best}")
    target = Path(config.MARKER_MODEL_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, target)
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
