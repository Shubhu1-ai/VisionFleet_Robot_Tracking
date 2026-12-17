"""Shared paths and dataset files for the marker scripts."""

from pathlib import Path

import config

ROOT = config.BASE_DIR
DATA_DIR = config.DATASET_DIR
DATASET_YAML = DATA_DIR / "dataset.yaml"
RUNS_DIR = ROOT / "runs"
RESOLVED_YAML = RUNS_DIR / "robot_markers_data.yaml"


def write_resolved_yaml(source=DATASET_YAML, target=RESOLVED_YAML):
    """Copy the dataset YAML with an absolute dataset path for Ultralytics."""
    lines = Path(source).read_text(encoding="utf-8").splitlines()
    resolved = [
        f"path: {DATA_DIR.as_posix()}" if line.startswith("path:") else line
        for line in lines
    ]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(resolved) + "\n", encoding="utf-8")
    return target
