"""Run the VisionFleet demo from a webcam or a video file."""

import argparse
from collections import deque
from pathlib import Path
import random
import time

import cv2

import config
from src.byte_track import ByteTracker
from src.camera import Camera
from src.detector import Detector
from src.map_transform import TableMap, load_corners
from src.occupancy import OccupancyGrid, ObstacleTracker, detections_to_obstacles
from src.render import Renderer
from src.robots import Fleet

WINDOW_NAME = "VisionFleet"


class FpsMeter:
    def __init__(self, window_frames=40):
        self._times = deque(maxlen=window_frames)

    def tick(self):
        self._times.append(time.perf_counter())
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        if elapsed <= 0.0:
            return 0.0
        return (len(self._times) - 1) / elapsed


def parse_args():
    parser = argparse.ArgumentParser(description="VisionFleet demo")
    parser.add_argument("--video", type=Path, help="use a video file instead of the webcam")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="camera index")
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    parser.add_argument("--save", type=Path, help="write the annotated video to this path")
    return parser.parse_args()


def open_writer(path, size, fps):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (int(size[0]), int(size[1])),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write video: {path}")
    return writer


def main():
    args = parse_args()
    if args.video is not None and not args.video.exists():
        raise FileNotFoundError(f"Video not found: {args.video}")

    table_map = TableMap(load_corners(), config.TABLE_WIDTH_M, config.TABLE_DEPTH_M)
    detector = Detector()
    marker_detector = Detector(
        model_path=config.MARKER_MODEL_PATH,
        confidence=config.MARKER_DETECTION_CONFIDENCE,
        classes=config.MARKER_CLASSES,
        image_size=config.MARKER_DETECTION_IMAGE_SIZE,
        download=False,
    )
    print("Obstacle classes: " + ", ".join(detector.class_names), flush=True)
    print("Marker classes: " + ", ".join(marker_detector.class_names), flush=True)
    grid = OccupancyGrid(table_map.width_m, table_map.depth_m, config.CELL_SIZE_M)
    tracker = ObstacleTracker()
    marker_tracker = ByteTracker()
    rng = random.Random(config.GOAL_SEED)
    renderer = Renderer(table_map)
    fps_meter = FpsMeter()

    video_mode = args.video is not None
    source = args.video if video_mode else args.camera
    camera = Camera(source, config.FRAME_SIZE)
    step_dt = 1.0 / camera.fps
    writer = open_writer(args.save, config.FRAME_SIZE, camera.fps) if args.save else None

    fleet = None
    detections = []
    obstacles = []
    tracks = []
    seen_markers = {}
    frame_count = 0
    target_frames = args.max_frames
    started = time.perf_counter()
    last_tick = started

    try:
        while target_frames is None or frame_count < target_frames:
            loop_started = time.perf_counter()
            ok, frame = camera.read()
            if not ok:
                break

            now = time.perf_counter()
            if args.headless or video_mode:
                dt = step_dt
            else:
                dt = min(max(now - last_tick, 0.0), 0.1)
            last_tick = now

            if frame_count % config.DETECT_EVERY_N_FRAMES == 0:
                detections = detector.detect(frame)
                raw_obstacles = detections_to_obstacles(detections, table_map)
                obstacles = tracker.update(raw_obstacles)
                grid_changed = grid.set_obstacles(
                    obstacles, clearance_m=config.ROBOT_RADIUS_M
                )
            else:
                grid_changed = False

            marker_detections = marker_detector.detect(frame)
            tracks = marker_tracker.update(marker_detections)
            for track in tracks:
                if track.active:
                    seen_markers.setdefault(track.track_id, track.class_name)

            if fleet is None:
                try:
                    fleet = Fleet.create(config.ROBOT_COUNT, grid, rng)
                except ValueError as exc:
                    raise SystemExit(f"VisionFleet: {exc}") from exc
            elif grid_changed:
                fleet.replan_blocked(grid)

            fleet.update(dt, grid)
            fps = fps_meter.tick()
            frame = renderer.draw(
                frame,
                detections,
                obstacles,
                fleet,
                fps,
                tracks=tracks,
                show_hint=not args.headless,
            )
            frame_count += 1

            if writer is not None:
                writer.write(frame)
            if not args.headless:
                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if video_mode:
                    remaining = step_dt - (time.perf_counter() - loop_started)
                    if remaining > 0:
                        time.sleep(remaining)
    finally:
        camera.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - started
    if frame_count > 0:
        marker_total = sum(1 for track in tracks if track.active)
        marker_ids = ", ".join(
            f"#{track_id} {name}" for track_id, name in sorted(seen_markers.items())
        ) or "none"
        print(
            f"Frames: {frame_count} | Wall clock: {elapsed:.2f} s | "
            f"Average FPS: {frame_count / elapsed:.1f} | "
            f"Robots: {len(fleet.robots) if fleet else 0} | Obstacles: {len(obstacles)} | "
            f"Markers: {marker_total} active, {len(seen_markers)} seen ({marker_ids})"
        )
    else:
        print("No frames processed.")


if __name__ == "__main__":
    main()
