"""YOLO11n object detection."""

import os
from dataclasses import dataclass
from pathlib import Path

import config

from ultralytics import YOLO


@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]


def ensure_model(path=config.MODEL_PATH):
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = Path.cwd()
    os.chdir(path.parent)
    try:
        YOLO(path.name)
    finally:
        os.chdir(previous)
    if not path.exists():
        raise FileNotFoundError(f"Could not download {path.name}")
    return path


class Detector:
    def __init__(
        self,
        model_path=config.MODEL_PATH,
        confidence=config.CONFIDENCE_THRESHOLD,
        classes=config.DETECT_CLASSES,
        image_size=config.DETECTION_IMAGE_SIZE,
        download=True,
    ):
        if download:
            self.model_path = ensure_model(model_path)
        else:
            self.model_path = Path(model_path)
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Model weights not found: {self.model_path}. "
                    "Run scripts/train_detector.py to create them."
                )
        self.confidence = confidence
        self.image_size = image_size
        self._model = YOLO(str(self.model_path))
        names = self._model.names
        self._class_ids = [index for index, name in names.items() if name in classes]
        self.class_names = [names[index] for index in self._class_ids]

    def detect(self, frame):
        results = self._model.predict(
            frame,
            conf=self.confidence,
            classes=self._class_ids,
            imgsz=self.image_size,
            device="cpu",
            verbose=False,
        )
        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = (float(value) for value in box.xyxy[0])
                class_id = int(box.cls.item())
                detections.append(
                    Detection(
                        class_name=result.names[class_id],
                        confidence=float(box.conf.item()),
                        bbox=(x1, y1, x2, y2),
                    )
                )
        return detections
