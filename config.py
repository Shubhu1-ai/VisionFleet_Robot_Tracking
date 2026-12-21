"""VisionFleet settings. Edit this file to tune the demo."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_NAME = "yolo11n.pt"
MODEL_PATH = BASE_DIR / MODEL_NAME
CALIBRATION_PATH = BASE_DIR / "calibration.json"

# Keep Ultralytics settings inside the project.
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".ultralytics"))
# Ultralytics defaults OMP_NUM_THREADS to 1; use four threads for CPU inference.
os.environ.setdefault("OMP_NUM_THREADS", "4")

# Camera and display.
CAMERA_INDEX = 0
FRAME_SIZE = (1280, 720)
TARGET_FPS = 30

# Detector. "box" is used only if the model has that class.
DETECT_CLASSES = (
    "bottle",
    "cup",
    "book",
    "cell phone",
    "keyboard",
    "mouse",
    "laptop",
    "box",
)
CONFIDENCE_THRESHOLD = 0.4
DETECTION_IMAGE_SIZE = 640
DETECT_EVERY_N_FRAMES = 3

# Robot markers (stage 2).
MARKER_MODEL_PATH = BASE_DIR / "models" / "robot_markers.pt"
DATASET_DIR = BASE_DIR / "data" / "robot_markers"
MARKER_CLASSES = ("round_bot", "square_bot", "tri_bot")
# BGR colors shared by the marker art, boxes and labels.
MARKER_COLORS = {
    "round_bot": (176, 178, 24),
    "square_bot": (36, 138, 240),
    "tri_bot": (220, 92, 140),
}
MARKER_DETECTION_CONFIDENCE = 0.15
MARKER_DETECTION_IMAGE_SIZE = 480
TRACK_HIGH_THRESHOLD = 0.5
TRACK_LOW_THRESHOLD = 0.15
TRACK_IOU_THRESHOLD = 0.25
TRACK_SECOND_IOU_THRESHOLD = 0.20
TRACK_BUFFER_FRAMES = 30

# Table map. Corners are ordered far-left, far-right, near-right, near-left.
TABLE_CORNERS_PX = ((140, 200), (1140, 200), (1140, 700), (140, 700))
TABLE_WIDTH_M = 1.6
TABLE_DEPTH_M = 0.8

# Floor grid and obstacle tracks.
CELL_SIZE_M = 0.10
OBSTACLE_RADIUS_MIN_M = 0.05
OBSTACLE_RADIUS_MAX_M = 0.14
OBSTACLE_TRACK_DISTANCE_M = 0.15
OBSTACLE_SMOOTHING = 0.45
OBSTACLE_CONFIRM_HITS = 1
OBSTACLE_MAX_MISSES = 8

# Robots.
ROBOT_COUNT = 4
ROBOT_RADIUS_M = 0.06
ROBOT_SPEED_MPS = 0.26
ROBOT_TURN_RATE_DEG = 360.0
ROBOT_WAIT_DISTANCE_M = 0.24
ROBOT_WAIT_LATERAL_M = 0.14
ROBOT_WAIT_REPLAN_S = 0.7
ROBOT_START_SPACING_M = 0.36
MIN_GOAL_DISTANCE_M = 0.55
TRAIL_LENGTH_M = 0.55
GOAL_SEED = 7

# BGR colors: cyan, green, violet, gold, pink.
ROBOT_COLORS = (
    (235, 190, 40),
    (122, 220, 116),
    (240, 120, 178),
    (64, 198, 255),
    (168, 118, 250),
)
