"""Create the stage 2 demo clip: three robot markers moving on the test-clip desk."""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2

import config
from scripts.markers import SceneLight, add_marker
from src.map_transform import TableMap

OUTPUT_PATH = ROOT / "assets" / "stage2_clip.mp4"
SOURCE_PATH = ROOT / "assets" / "test_clip.mp4"
FRAMES = 240
FPS = 30.0
MARKER_HALF_SIZE_M = 0.085
# (class index, centre x, centre y, radius x, radius y, phase, direction)
PATHS = (
    (0, 0.28, 0.40, 0.14, 0.22, 0.6, 1),
    (1, 0.80, 0.45, 0.16, 0.03, 0.0, 1),
    (2, 1.27, 0.28, 0.13, 0.115, 0.8, -1),
)


def marker_states(table_map, frame_index):
    """Return (class index, image centre, pixel size, heading in degrees) per marker."""
    t = frame_index / FRAMES
    states = []
    for class_index, cx, cy, rx, ry, phase, direction in PATHS:
        theta = direction * 2.0 * math.pi * t + phase * math.pi
        x = cx + rx * math.cos(theta)
        y = cy + ry * math.sin(theta)
        dx = -direction * rx * math.sin(theta)
        dy = direction * ry * math.cos(theta)
        heading = math.degrees(math.atan2(dy, dx))
        ax, ay = table_map.floor_to_image((x - MARKER_HALF_SIZE_M, y))
        bx, by = table_map.floor_to_image((x + MARKER_HALF_SIZE_M, y))
        size_px = math.hypot(bx - ax, by - ay)
        states.append((class_index, table_map.floor_to_image((x, y)), size_px, heading))
    return states


def main():
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"Missing {SOURCE_PATH}")
    capture = cv2.VideoCapture(str(SOURCE_PATH))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Cannot read a frame from {SOURCE_PATH}")
    frame = cv2.resize(frame, config.FRAME_SIZE, interpolation=cv2.INTER_AREA)
    table_map = TableMap(config.TABLE_CORNERS_PX, config.TABLE_WIDTH_M, config.TABLE_DEPTH_M)
    light = SceneLight(
        brightness=1.0,
        tint=(1.0, 1.0, 1.0),
        shadow_dx=0.055,
        shadow_dy=0.075,
        shadow_alpha=0.42,
        shadow_blur=0.05,
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(OUTPUT_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (int(config.FRAME_SIZE[0]), int(config.FRAME_SIZE[1])),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write {OUTPUT_PATH}")
    try:
        for index in range(FRAMES):
            canvas = frame.copy()
            for class_index, center, size_px, heading in marker_states(table_map, index):
                add_marker(canvas, class_index, center, size_px, heading, light)
            writer.write(canvas)
    finally:
        writer.release()
    print(f"Wrote {OUTPUT_PATH} ({FRAMES} frames at {FPS:.0f} FPS)")


if __name__ == "__main__":
    main()
