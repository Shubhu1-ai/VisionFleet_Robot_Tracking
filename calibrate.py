"""Click the four table corners to save calibration.json."""

import argparse
from pathlib import Path

import cv2
import numpy as np

import config
from src.camera import Camera
from src.map_transform import save_corners
from src.render import ACCENT, DARK, TEXT

WINDOW_NAME = "VisionFleet calibration"
LABELS = ("1 far-left", "2 far-right", "3 near-right", "4 near-left")


def parse_args():
    parser = argparse.ArgumentParser(description="Click the four table corners")
    parser.add_argument("--video", type=Path, help="use a video file instead of the webcam")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    return parser.parse_args()


def draw_interface(frame, points, saved):
    display = frame.copy()
    if len(points) >= 2:
        polygon = np.array(points, dtype=np.int32)
        cv2.polylines(display, [polygon], len(points) == 4, ACCENT, 2, cv2.LINE_AA)
    for index, (x, y) in enumerate(points):
        cv2.circle(display, (x, y), 8, DARK, -1, cv2.LINE_AA)
        cv2.circle(display, (x, y), 5, ACCENT, -1, cv2.LINE_AA)
        cv2.putText(
            display,
            LABELS[index],
            (x + 12, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            DARK,
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            LABELS[index],
            (x + 12, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            TEXT,
            1,
            cv2.LINE_AA,
        )
    status = (
        f"Saved {config.CALIBRATION_PATH.name}. Press Q to quit, R to reset."
        if saved
        else "Click corners in order: far-left, far-right, near-right, near-left. R: reset, Q: quit."
    )
    cv2.rectangle(display, (0, 0), (display.shape[1], 42), DARK, -1)
    cv2.putText(display, status, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, TEXT, 1, cv2.LINE_AA)
    return display


def main():
    args = parse_args()
    source = args.video if args.video is not None else args.camera
    if args.video is not None and not args.video.exists():
        raise FileNotFoundError(f"Video not found: {args.video}")

    points = []
    saved = False

    def on_mouse(event, x, y, _flags, _param):
        nonlocal saved
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
            if len(points) == 4:
                save_corners(points)
                saved = True

    camera = Camera(source, config.FRAME_SIZE)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 960, 540)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            display = draw_interface(frame, points, saved)
            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("r"):
                points.clear()
                if saved and config.CALIBRATION_PATH.exists():
                    config.CALIBRATION_PATH.unlink()
                saved = False
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
