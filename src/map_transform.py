"""Perspective mapping between camera pixels and the table floor."""

import json
from pathlib import Path

import cv2
import numpy as np

import config


class TableMap:
    def __init__(self, corners_px, width_m=config.TABLE_WIDTH_M, depth_m=config.TABLE_DEPTH_M):
        corners = np.asarray(corners_px, dtype=np.float32)
        if corners.shape != (4, 2):
            raise ValueError("corners_px must contain four (x, y) points")
        self.corners_px = corners
        self.width_m = float(width_m)
        self.depth_m = float(depth_m)
        floor = np.array(
            [
                [0.0, 0.0],
                [self.width_m, 0.0],
                [self.width_m, self.depth_m],
                [0.0, self.depth_m],
            ],
            dtype=np.float32,
        )
        self._to_floor = cv2.getPerspectiveTransform(corners, floor)
        self._to_image = np.linalg.inv(self._to_floor)

    @staticmethod
    def _apply(matrix, point):
        points = np.array([[point]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(points, matrix)[0, 0]
        return float(mapped[0]), float(mapped[1])

    def image_to_floor(self, point):
        return self._apply(self._to_floor, point)

    def floor_to_image(self, point):
        return self._apply(self._to_image, point)

    def contains_image_point(self, point, margin_m=0.0):
        x, y = self.image_to_floor(point)
        return (
            -margin_m <= x <= self.width_m + margin_m
            and -margin_m <= y <= self.depth_m + margin_m
        )

    def floor_circle_to_image(self, center, radius, segments=24):
        angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
        points = np.column_stack(
            (
                center[0] + radius * np.cos(angles),
                center[1] + radius * np.sin(angles),
            )
        ).astype(np.float32)
        mapped = cv2.perspectiveTransform(points.reshape(-1, 1, 2), self._to_image)
        return np.round(mapped.reshape(-1, 2)).astype(np.int32)


def load_corners(path=config.CALIBRATION_PATH):
    path = Path(path)
    if not path.exists():
        return config.TABLE_CORNERS_PX
    data = json.loads(path.read_text(encoding="utf-8"))
    corners = [tuple(point) for point in data["corners_px"]]
    saved_size = data.get("frame_size")
    if saved_size and tuple(saved_size) != config.FRAME_SIZE:
        sx = config.FRAME_SIZE[0] / saved_size[0]
        sy = config.FRAME_SIZE[1] / saved_size[1]
        corners = [(x * sx, y * sy) for x, y in corners]
    return tuple(corners)


def save_corners(points, path=config.CALIBRATION_PATH):
    data = {
        "frame_size": [int(config.FRAME_SIZE[0]), int(config.FRAME_SIZE[1])],
        "corners_px": [[int(x), int(y)] for x, y in points],
    }
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
