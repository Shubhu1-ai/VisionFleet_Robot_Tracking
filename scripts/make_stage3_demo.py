"""Build the 60-second stage 3 showcase video from the real pipeline."""

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

import config
from src.camera import Camera
from src.detector import Detector
from src.map_transform import TableMap, load_corners
from src.pipeline import FpsMeter, Pipeline
from src.render import ACCENT, DARK, pill, rounded_rect

WIDTH, HEIGHT = 1280, 720
OUTPUT_FPS = 30
TITLE_SECONDS = 3.5
MAIN_SECONDS = 53.0
CLOSING_SECONDS = 3.5
DEMO_MAIN_FRAMES = int(MAIN_SECONDS * OUTPUT_FPS)
CLIP_PATH = ROOT / "assets" / "stage2_clip.mp4"
OUTPUT_PATH = ROOT / "output" / "stage3_demo.mp4"
STATS_PATH = ROOT / "runs" / "stage3_demo_stats.json"

# Layout in pixels.
CAM_X, CAM_Y, CAM_W, CAM_H = 24, 78, 828, 466
STATS_X, STATS_Y, STATS_W, STATS_H = 24, 558, 828, 146
SIDE_X, SIDE_W = 868, 388
MAP_CARD_Y, MAP_CARD_H = 78, 264
IDS_CARD_Y, IDS_CARD_H = 354, 136
PIPE_CARD_Y, PIPE_CARD_H = 502, 202
MAP_X, MAP_Y, MAP_W, MAP_H = 882, 112, 360, 180
STATS_TILES = ((24, 180), (180, 370), (370, 696), (696, 852))

# Palette in BGR.
BG = (26, 20, 16)
CARD = (42, 33, 26)
CARD_EDGE = (70, 58, 46)
MAP_BG = (22, 18, 15)
MAP_FREE = (38, 31, 26)
MAP_LINE = (56, 47, 39)
MAP_BLOCKED = (62, 46, 94)
TEXT = (246, 242, 236)
MUTED = (176, 160, 146)
GOOD = (122, 220, 116)
OBSTACLE_FILL = (64, 84, 240)
OBSTACLE_LINE = (52, 72, 240)
OBSTACLE_TEXT = (86, 104, 246)
TABLE_LINE = (248, 240, 226)
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

PIPELINE_STEPS = (
    ("Detect", "YOLO11n markers + COCO objects"),
    ("Track", "ByteTrack gives each marker one ID"),
    ("Map", "16 x 8 occupancy grid, 10 cm cells"),
    ("Plan", "A* route per robot around obstacles"),
    ("Move", "4 robots share the floor and replan"),
)

_CAMERA_MASK = None


def text_width(text, scale, thickness=1, font=FONT):
    return cv2.getTextSize(text, font, scale, thickness)[0][0]


def fit_scale(text, max_width, preferred, thickness=1, font=FONT, minimum=0.3):
    scale = preferred
    while scale > minimum and text_width(text, scale, thickness, font) > max_width:
        scale -= 0.02
    return round(scale, 2)


def put_right(frame, text, right_x, y, scale, color, thickness=1, font=FONT):
    width = text_width(text, scale, thickness, font)
    cv2.putText(frame, text, (int(right_x - width), int(y)), font, scale, color, thickness, cv2.LINE_AA)


def put_center(frame, text, center_x, y, scale, color, thickness=1, font=FONT):
    width = text_width(text, scale, thickness, font)
    cv2.putText(frame, text, (int(center_x - width / 2), int(y)), font, scale, color, thickness, cv2.LINE_AA)


def draw_card(frame, x, y, w, h, radius=12):
    rounded_rect(frame, x, y, x + w, y + h, radius, CARD_EDGE, 1.0)
    rounded_rect(frame, x + 1, y + 1, x + w - 1, y + h - 1, radius - 1, CARD, 1.0)


def fill_polygon_alpha(frame, polygon, color, alpha):
    x1, y1 = polygon.min(axis=0)
    x2, y2 = polygon.max(axis=0)
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(frame.shape[1], int(x2) + 1), min(frame.shape[0], int(y2) + 1)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon - np.array([x1, y1])], 255, cv2.LINE_AA)
    weight = (mask.astype(np.float32) / 255.0 * alpha)[:, :, None]
    blended = np.full_like(roi, color) * weight + roi.astype(np.float32) * (1.0 - weight)
    roi[:] = blended.astype(np.uint8)


def camera_mask():
    global _CAMERA_MASK
    if _CAMERA_MASK is None:
        mask = np.zeros((CAM_H, CAM_W), dtype=np.uint8)
        radius = 12
        cv2.rectangle(mask, (radius, 0), (CAM_W - radius - 1, CAM_H - 1), 255, -1)
        cv2.rectangle(mask, (0, radius), (CAM_W - 1, CAM_H - radius - 1), 255, -1)
        for cx, cy in (
            (radius, radius),
            (CAM_W - radius - 1, radius),
            (radius, CAM_H - radius - 1),
            (CAM_W - radius - 1, CAM_H - radius - 1),
        ):
            cv2.circle(mask, (cx, cy), radius, 255, -1, cv2.LINE_AA)
        _CAMERA_MASK = mask
    return _CAMERA_MASK


def build_template():
    frame = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
    cv2.circle(frame, (36, 40), 7, ACCENT, -1, cv2.LINE_AA)
    cv2.putText(frame, "VisionFleet", (52, 50), FONT_BOLD, 0.86, TEXT, 2, cv2.LINE_AA)
    put_right(frame, "Stage 3 showcase  |  one camera  |  CPU only", WIDTH - 24, 47, 0.5, MUTED)
    cv2.line(frame, (24, 64), (WIDTH - 24, 64), CARD_EDGE, 1, cv2.LINE_AA)

    draw_card(frame, CAM_X, CAM_Y, CAM_W, CAM_H)
    draw_card(frame, STATS_X, STATS_Y, STATS_W, STATS_H)
    draw_card(frame, SIDE_X, MAP_CARD_Y, SIDE_W, MAP_CARD_H)
    draw_card(frame, SIDE_X, IDS_CARD_Y, SIDE_W, IDS_CARD_H)
    draw_card(frame, SIDE_X, PIPE_CARD_Y, SIDE_W, PIPE_CARD_H)

    cv2.putText(frame, "TOP-DOWN MAP", (MAP_X, 101), FONT_BOLD, 0.52, TEXT, 1, cv2.LINE_AA)
    put_right(frame, "1.6 x 0.8 m", MAP_X + MAP_W, 101, 0.45, MUTED)
    legend_y = 318
    cv2.circle(frame, (MAP_X + 8, legend_y - 4), 5, ACCENT, -1, cv2.LINE_AA)
    cv2.putText(frame, "robots", (MAP_X + 18, legend_y), FONT, 0.4, MUTED, 1, cv2.LINE_AA)
    cv2.line(frame, (MAP_X + 76, legend_y - 4), (MAP_X + 96, legend_y - 4), ACCENT, 2, cv2.LINE_AA)
    cv2.putText(frame, "routes", (MAP_X + 102, legend_y), FONT, 0.4, MUTED, 1, cv2.LINE_AA)
    cv2.circle(frame, (MAP_X + 164, legend_y - 4), 5, OBSTACLE_LINE, -1, cv2.LINE_AA)
    cv2.putText(frame, "obstacles", (MAP_X + 174, legend_y), FONT, 0.4, MUTED, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (MAP_X + 248, legend_y - 10), (MAP_X + 260, legend_y + 2), MAP_BLOCKED, -1)
    cv2.rectangle(frame, (MAP_X + 248, legend_y - 10), (MAP_X + 260, legend_y + 2), CARD_EDGE, 1)
    cv2.putText(frame, "blocked cell", (MAP_X + 266, legend_y), FONT, 0.4, MUTED, 1, cv2.LINE_AA)

    cv2.putText(frame, "TRACKED ROBOT IDs", (MAP_X, 379), FONT_BOLD, 0.52, TEXT, 1, cv2.LINE_AA)

    cv2.putText(frame, "PIPELINE", (MAP_X, 526), FONT_BOLD, 0.52, TEXT, 1, cv2.LINE_AA)
    for index, (label, description) in enumerate(PIPELINE_STEPS):
        y = 554 + index * 31
        cv2.putText(frame, str(index + 1), (MAP_X, y), FONT_BOLD, 0.52, ACCENT, 1, cv2.LINE_AA)
        cv2.putText(frame, label, (MAP_X + 22, y), FONT, 0.48, TEXT, 1, cv2.LINE_AA)
        desc_x = MAP_X + 92
        scale = fit_scale(description, SIDE_X + SIDE_W - 14 - desc_x, 0.44)
        cv2.putText(frame, description, (desc_x, y), FONT, scale, MUTED, 1, cv2.LINE_AA)

    labels = ("PIPELINE FPS", "MARKER DETECTOR", "TRACKED IDs", "OBSTACLES")
    for (x0, _x1), label in zip(STATS_TILES, labels):
        cv2.putText(frame, label, (x0 + 16, 586), FONT, 0.45, MUTED, 1, cv2.LINE_AA)
    for x in (180, 370, 696):
        cv2.line(frame, (x, 576), (x, 686), CARD_EDGE, 1, cv2.LINE_AA)
    return frame


def build_title_card(total_seconds):
    image = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
    put_center(image, "STAGE 3 SHOWCASE", WIDTH // 2, 232, 0.52, ACCENT)
    put_center(image, "VisionFleet", WIDTH // 2, 336, 1.95, TEXT, thickness=3, font=FONT_BOLD)
    cv2.line(image, (WIDTH // 2 - 48, 372), (WIDTH // 2 + 48, 372), ACCENT, 4, cv2.LINE_AA)
    put_center(image, "Robot detection, tracking and routing from one camera", WIDTH // 2, 424, 0.66, TEXT)
    put_center(image, "YOLO11n  |  ByteTrack  |  A*  |  CPU only", WIDTH // 2, 476, 0.5, MUTED)
    put_center(image, f"{total_seconds:.0f} second demo  |  no sound", WIDTH // 2, 660, 0.45, MUTED)
    return image


def build_closing_card(ids_count, switches, fps, detector_ms, frames):
    image = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
    put_center(image, "VisionFleet", WIDTH // 2, 268, 0.62, ACCENT, thickness=2, font=FONT_BOLD)
    put_center(image, "Vision only. Runs on a laptop CPU.", WIDTH // 2, 352, 0.96, TEXT, thickness=2, font=FONT_BOLD)
    cv2.line(image, (WIDTH // 2 - 48, 386), (WIDTH // 2 + 48, 386), ACCENT, 4, cv2.LINE_AA)
    id_text = f"{ids_count} stable IDs" if switches == 0 else f"{ids_count} IDs"
    switch_text = "1 ID switch" if switches == 1 else f"{switches} ID switches"
    stats = (
        f"{id_text}  |  {switch_text}  |  {fps:.1f} FPS full pipeline  |  "
        f"{detector_ms:.1f} ms per marker frame"
    )
    scale = fit_scale(stats, WIDTH - 160, 0.54)
    put_center(image, stats, WIDTH // 2, 436, scale, MUTED)
    put_center(
        image,
        f"Measured on this laptop during the {frames}-frame demo run (CPU only)",
        WIDTH // 2,
        480,
        0.44,
        MUTED,
    )
    return image


def draw_camera(canvas, frame, tracks, obstacles, table_map):
    resized = cv2.resize(frame, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)
    roi = canvas[CAM_Y:CAM_Y + CAM_H, CAM_X:CAM_X + CAM_W]
    cv2.copyTo(resized, camera_mask(), roi)

    sx = CAM_W / frame.shape[1]
    sy = CAM_H / frame.shape[0]
    corners = np.round(table_map.corners_px * [sx, sy]).astype(np.int32) + [CAM_X, CAM_Y]
    cv2.polylines(canvas, [corners], True, DARK, 4, cv2.LINE_AA)
    cv2.polylines(canvas, [corners], True, TABLE_LINE, 2, cv2.LINE_AA)

    for obstacle in obstacles:
        polygon = table_map.floor_circle_to_image((obstacle.x, obstacle.y), obstacle.radius, segments=28)
        polygon = np.round(polygon * [sx, sy]).astype(np.int32) + [CAM_X, CAM_Y]
        fill_polygon_alpha(canvas, polygon, OBSTACLE_FILL, 0.30)
        cv2.polylines(canvas, [polygon], True, DARK, 4, cv2.LINE_AA)
        cv2.polylines(canvas, [polygon], True, OBSTACLE_LINE, 2, cv2.LINE_AA)

    left, top = CAM_X + 2, CAM_Y + 2
    right, bottom = CAM_X + CAM_W - 3, CAM_Y + CAM_H - 3
    for track in tracks:
        if not track.active:
            continue
        x1, y1, x2, y2 = track.bbox
        x1 = int(round(CAM_X + x1 * sx))
        x2 = int(round(CAM_X + x2 * sx))
        y1 = int(round(CAM_Y + y1 * sy))
        y2 = int(round(CAM_Y + y2 * sy))
        x1, x2 = max(left, min(x1, right)), max(left, min(x2, right))
        y1, y2 = max(top, min(y1, bottom)), max(top, min(y2, bottom))
        if x2 <= x1 or y2 <= y1:
            continue
        color = config.MARKER_COLORS.get(track.class_name, ACCENT)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), DARK, 4, cv2.LINE_AA)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f"#{track.track_id} {track.class_name} {track.confidence:.2f}"
        pill(canvas, label, x1, y1 - 25, scale=0.48, text_color=color, alpha=0.90)

    pill(canvas, "CAMERA VIEW", CAM_X + 12, CAM_Y + 12, scale=0.45, alpha=0.82)


def build_map(grid, obstacles, fleet, table_map):
    image = np.full((MAP_H, MAP_W, 3), MAP_BG, dtype=np.uint8)
    cell_w = MAP_W / grid.cols
    cell_h = MAP_H / grid.rows
    for row in range(grid.rows):
        y0, y1 = int(round(row * cell_h)), int(round((row + 1) * cell_h))
        for col in range(grid.cols):
            x0, x1 = int(round(col * cell_w)), int(round((col + 1) * cell_w))
            color = MAP_BLOCKED if grid.blocked[row, col] else MAP_FREE
            cv2.rectangle(image, (x0, y0), (x1, y1), color, -1)
    for col in range(grid.cols + 1):
        x = int(round(col * cell_w))
        cv2.line(image, (x, 0), (x, MAP_H - 1), MAP_LINE, 1)
    for row in range(grid.rows + 1):
        y = int(round(row * cell_h))
        cv2.line(image, (0, y), (MAP_W - 1, y), MAP_LINE, 1)

    sx = MAP_W / table_map.width_m
    sy = MAP_H / table_map.depth_m

    for obstacle in obstacles:
        center = (int(round(obstacle.x * sx)), int(round(obstacle.y * sy)))
        radius = max(2, int(round(obstacle.radius * sx)))
        overlay = image.copy()
        cv2.circle(overlay, center, radius, OBSTACLE_FILL, -1, cv2.LINE_AA)
        image[:] = cv2.addWeighted(overlay, 0.30, image, 0.70, 0.0)
        cv2.circle(image, center, radius, DARK, 4, cv2.LINE_AA)
        cv2.circle(image, center, radius, OBSTACLE_LINE, 2, cv2.LINE_AA)

    for robot in fleet.robots:
        points = [(robot.x, robot.y)] + list(robot.path[robot.path_index:])
        if len(points) >= 2:
            pixels = np.array(
                [(int(round(x * sx)), int(round(y * sy))) for x, y in points], dtype=np.int32
            )
            cv2.polylines(image, [pixels], False, DARK, 5, cv2.LINE_AA)
            cv2.polylines(image, [pixels], False, robot.color, 2, cv2.LINE_AA)

    for robot in fleet.robots:
        if robot.goal is None:
            continue
        goal = (int(round(robot.goal[0] * sx)), int(round(robot.goal[1] * sy)))
        cv2.circle(image, goal, 8, DARK, 4, cv2.LINE_AA)
        cv2.circle(image, goal, 8, robot.color, 2, cv2.LINE_AA)
        cv2.circle(image, goal, 2, robot.color, -1, cv2.LINE_AA)

    for robot in fleet.robots:
        center = (int(round(robot.x * sx)), int(round(robot.y * sy)))
        radius = max(4, int(round(robot.radius * sx)))
        cv2.circle(image, center, radius, robot.color, -1, cv2.LINE_AA)
        cv2.circle(image, center, radius, DARK, 3, cv2.LINE_AA)
        front = (
            int(round(center[0] + robot.radius * 0.78 * math.cos(robot.heading) * sx)),
            int(round(center[1] + robot.radius * 0.78 * math.sin(robot.heading) * sy)),
        )
        cv2.line(image, center, front, DARK, 4, cv2.LINE_AA)
        cv2.line(image, center, front, TEXT, 2, cv2.LINE_AA)
        cv2.circle(image, center, 2, DARK, -1, cv2.LINE_AA)
    return image


def draw_map(canvas, grid, obstacles, fleet, table_map):
    image = build_map(grid, obstacles, fleet, table_map)
    canvas[MAP_Y:MAP_Y + MAP_H, MAP_X:MAP_X + MAP_W] = image
    cv2.rectangle(canvas, (MAP_X - 1, MAP_Y - 1), (MAP_X + MAP_W, MAP_Y + MAP_H), CARD_EDGE, 1)


def draw_ids(canvas, active_tracks, switches):
    label = "1 switch" if switches == 1 else f"{switches} switches"
    put_right(canvas, label, SIDE_X + SIDE_W - 14, 379, 0.46, GOOD if switches == 0 else OBSTACLE_TEXT)
    ordered = sorted(active_tracks, key=lambda item: item.track_id)[:3]
    for index, track in enumerate(ordered):
        y = 392 + index * 30
        color = config.MARKER_COLORS.get(track.class_name, ACCENT)
        rounded_rect(canvas, MAP_X, y, MAP_X + 5, y + 20, 2, color, 1.0)
        cv2.putText(canvas, f"#{track.track_id}", (MAP_X + 14, y + 16), FONT_BOLD, 0.52, TEXT, 1, cv2.LINE_AA)
        cv2.putText(canvas, track.class_name, (MAP_X + 62, y + 16), FONT, 0.52, TEXT, 1, cv2.LINE_AA)
        put_right(canvas, f"{track.confidence:.2f}", SIDE_X + SIDE_W - 14, y + 16, 0.5, color)


def draw_stats(canvas, fps, detector_ms, active_tracks, obstacles):
    fps_text = f"{fps:.1f}" if fps > 0 else "-"
    cv2.putText(canvas, fps_text, (40, 646), FONT_BOLD, 1.0, ACCENT, 2, cv2.LINE_AA)
    cv2.putText(canvas, "full pipeline", (40, 682), FONT, 0.42, MUTED, 1, cv2.LINE_AA)

    cv2.putText(canvas, f"{detector_ms:.1f} ms", (196, 646), FONT_BOLD, 1.0, TEXT, 2, cv2.LINE_AA)
    sub = "YOLO11n - 480 px - CPU"
    cv2.putText(canvas, sub, (196, 682), FONT, fit_scale(sub, 158, 0.42), MUTED, 1, cv2.LINE_AA)

    cv2.putText(canvas, str(len(active_tracks)), (386, 646), FONT_BOLD, 1.0, GOOD, 2, cv2.LINE_AA)
    ordered = sorted(active_tracks, key=lambda item: item.track_id)
    sub = "  ".join(f"#{track.track_id} {track.class_name}" for track in ordered) or "no markers"
    cv2.putText(canvas, sub, (386, 682), FONT, fit_scale(sub, 294, 0.42), MUTED, 1, cv2.LINE_AA)

    cv2.putText(canvas, str(len(obstacles)), (712, 646), FONT_BOLD, 1.0, OBSTACLE_TEXT, 2, cv2.LINE_AA)
    sub = ", ".join(sorted({obstacle.class_name for obstacle in obstacles})) or "none"
    cv2.putText(canvas, sub, (712, 682), FONT, fit_scale(sub, 124, 0.42), MUTED, 1, cv2.LINE_AA)


def open_writer(path, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write video: {path}")
    return writer


def write_card(writer, card, frames, background, fade=12):
    for index in range(frames):
        alpha = min(1.0, (index + 1) / fade, (frames - index) / fade)
        writer.write(cv2.addWeighted(card, alpha, background, 1.0 - alpha, 0.0))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, default=CLIP_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--main-seconds", type=float, default=MAIN_SECONDS)
    parser.add_argument("--preview", type=Path, help="write one frame from the main section as JPEG")
    parser.add_argument("--stats", type=Path, default=STATS_PATH)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.clip.exists():
        raise FileNotFoundError(f"Missing clip: {args.clip}")
    main_frames = max(1, int(round(args.main_seconds * OUTPUT_FPS)))
    title_frames = int(round(TITLE_SECONDS * OUTPUT_FPS))
    closing_frames = int(round(CLOSING_SECONDS * OUTPUT_FPS))
    total_seconds = (title_frames + main_frames + closing_frames) / OUTPUT_FPS
    preview_at = int(main_frames * 0.62)

    table_map = TableMap(load_corners(), config.TABLE_WIDTH_M, config.TABLE_DEPTH_M)
    obstacle_detector = Detector()
    marker_detector = Detector(
        model_path=config.MARKER_MODEL_PATH,
        confidence=config.MARKER_DETECTION_CONFIDENCE,
        classes=config.MARKER_CLASSES,
        image_size=config.MARKER_DETECTION_IMAGE_SIZE,
        download=False,
    )
    pipeline = Pipeline(obstacle_detector, marker_detector, table_map)
    fps_meter = FpsMeter()
    template = build_template()
    background = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
    camera = Camera(str(args.clip), config.FRAME_SIZE)
    writer = open_writer(args.out, OUTPUT_FPS)

    active_tracks = []
    canonical = {}
    seen = {}
    switches = 0
    missing_frames = 0
    detector_times = deque(maxlen=20)
    all_detector_times = []
    fps_history = []
    preview_written = False
    step_dt = 1.0 / OUTPUT_FPS

    try:
        write_card(writer, build_title_card(total_seconds), title_frames, background)
        main_started = time.perf_counter()
        for frame_index in range(main_frames):
            ok, frame = camera.read()
            if not ok:
                camera.release()
                camera = Camera(str(args.clip), config.FRAME_SIZE)
                ok, frame = camera.read()
            if not ok:
                raise RuntimeError(f"Cannot read frames from {args.clip}")

            detector_ms = pipeline.step(frame, step_dt)
            detector_times.append(detector_ms)
            all_detector_times.append(detector_ms)

            active_tracks = [track for track in pipeline.tracks if track.active]
            active_by_class = {}
            for track in active_tracks:
                seen[track.track_id] = track.class_name
                active_by_class.setdefault(track.class_name, track.track_id)
            for class_name in config.MARKER_CLASSES:
                if class_name not in active_by_class:
                    missing_frames += 1
            for class_name, track_id in active_by_class.items():
                if class_name not in canonical:
                    canonical[class_name] = track_id
                elif canonical[class_name] != track_id:
                    switches += 1
                    canonical[class_name] = track_id

            fps = fps_meter.tick()
            fps_history.append(fps)

            canvas = template.copy()
            draw_camera(canvas, frame, active_tracks, pipeline.obstacles, table_map)
            draw_map(canvas, pipeline.grid, pipeline.obstacles, pipeline.fleet, table_map)
            draw_ids(canvas, active_tracks, switches)
            draw_stats(
                canvas,
                fps,
                sum(detector_times) / len(detector_times),
                active_tracks,
                pipeline.obstacles,
            )
            writer.write(canvas)

            if args.preview is not None and not preview_written and frame_index >= preview_at:
                args.preview.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.preview), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
                preview_written = True
        main_duration = time.perf_counter() - main_started

        warmup = min(40, main_frames // 4)
        steady_fps = fps_history[warmup:] or fps_history
        mean_fps = sum(steady_fps) / len(steady_fps)
        mean_ms = sum(all_detector_times) / len(all_detector_times)
        sorted_ms = sorted(all_detector_times)
        median_ms = sorted_ms[len(sorted_ms) // 2]

        closing = build_closing_card(len(seen), switches, mean_fps, mean_ms, main_frames)
        write_card(writer, closing, closing_frames, background)
    finally:
        camera.release()
        writer.release()

    stats = {
        "clip": str(args.clip),
        "main_frames": main_frames,
        "main_seconds": round(main_frames / OUTPUT_FPS, 1),
        "main_wall_seconds": round(main_duration, 1),
        "pipeline_fps_mean": round(mean_fps, 2),
        "marker_detector_ms_mean": round(mean_ms, 1),
        "marker_detector_ms_median": round(median_ms, 1),
        "unique_ids": sorted(seen),
        "ids_by_class": {
            name: sorted(track_id for track_id, cls in seen.items() if cls == name)
            for name in config.MARKER_CLASSES
        },
        "id_switches": switches,
        "missing_class_frames": missing_frames,
        "obstacles_final": len(pipeline.obstacles),
    }
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Wrote {args.out} ({title_frames + main_frames + closing_frames} frames at {OUTPUT_FPS} FPS)")


if __name__ == "__main__":
    main()
