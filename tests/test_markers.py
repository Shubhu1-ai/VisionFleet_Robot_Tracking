import cv2
import pytest

import config
from src.detector import Detector


def _label_files(split):
    return sorted((config.DATASET_DIR / "labels" / split).glob("*.txt"))


def test_dataset_has_expected_splits_and_classes():
    assert config.DATASET_DIR.is_dir()
    expected = {"train": 200, "val": 40, "test": 40}
    totals = {name: 0 for name in config.MARKER_CLASSES}

    for split, count in expected.items():
        images = sorted((config.DATASET_DIR / "images" / split).glob("*.jpg"))
        labels = _label_files(split)
        assert len(images) == count
        assert len(labels) == count
        classes = set()
        for label in labels:
            lines = [line for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert 2 <= len(lines) <= 4
            for line in lines:
                parts = line.split()
                assert len(parts) == 5
                class_id = int(parts[0])
                xc, yc, width, height = (float(value) for value in parts[1:5])
                assert 0 <= class_id < len(config.MARKER_CLASSES)
                assert 0.0 < width <= 1.0 and 0.0 < height <= 1.0
                assert xc - width / 2.0 >= -0.01 and xc + width / 2.0 <= 1.01
                assert yc - height / 2.0 >= -0.01 and yc + height / 2.0 <= 1.01
                classes.add(class_id)
                totals[config.MARKER_CLASSES[class_id]] += 1
        assert classes == {0, 1, 2}

    assert sum(totals.values()) == 840
    assert len(set(totals.values())) == 1


def test_dataset_yaml_names_match_config():
    text = (config.DATASET_DIR / "dataset.yaml").read_text(encoding="utf-8")

    for index, name in enumerate(config.MARKER_CLASSES):
        assert f"  {index}: {name}" in text
    assert "test: images/test" in text


def test_marker_detector_loads_weights_with_marker_classes():
    detector = Detector(
        model_path=config.MARKER_MODEL_PATH,
        confidence=config.MARKER_DETECTION_CONFIDENCE,
        classes=config.MARKER_CLASSES,
        image_size=config.MARKER_DETECTION_IMAGE_SIZE,
        download=False,
    )
    assert detector.class_names == list(config.MARKER_CLASSES)

    image = cv2.imread(str(config.DATASET_DIR / "images" / "test" / "test_000.jpg"))
    assert image is not None
    detections = detector.detect(image)
    assert detections
    assert all(detection.class_name in config.MARKER_CLASSES for detection in detections)


def test_missing_marker_weights_raise_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_detector"):
        Detector(model_path=tmp_path / "missing.pt", download=False)
