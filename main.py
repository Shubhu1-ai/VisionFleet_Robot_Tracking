"""Run the VisionFleet demo from a webcam or a video file."""

import argparse
from pathlib import Path
import time

import cv2

import config
from src.camera import Camera
from src.detector import Detector
from src.map_transform import TableMap, load_corners
from src.pipeline import FpsMeter, Pipeline
from src.render import Renderer

WINDOW_NAME = "VisionFleet"


def parse_args():
    parser = argparse.ArgumentParser(description="VisionFleet demo")
    parser.add_argument("--video", type=Path, help="use a video file instead of the webcam")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="camera index")
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    parser.add_argument("--save", type=Path, help="write the annotated video to this path")
    return parser.parse_args()


def open_source(args):
    if args.video is not None and not args.video.exists():
        raise SystemExit(f"VisionFleet: video not found: {args.video}")
    source = args.video if args.video is not None else args.camera
    try:
        return Camera(source, config.FRAME_SIZE)
    except RuntimeError as exc:
        if args.video is not None:
            raise SystemExit(f"VisionFleet: cannot open video: {args.video}") from exc
        raise SystemExit(
            f"VisionFleet: no camera found at index {args.camera}. "
            "Connect a camera or use --video PATH."
        ) from exc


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
    video_mode = args.video is not None
    camera = open_source(args)
    step_dt = 1.0 / camera.fps
    writer = None
    pipeline = None
    seen_markers = {}
    frame_count = 0
    target_frames = args.max_frames
    started = time.perf_counter()

    try:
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
        pipeline = Pipeline(detector, marker_detector, table_map)
        renderer = Renderer(table_map)
        fps_meter = FpsMeter()

        writer = open_writer(args.save, config.FRAME_SIZE, camera.fps) if args.save else None
        started = time.perf_counter()
        last_tick = started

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

            try:
                pipeline.step(frame, dt)
            except ValueError as exc:
                raise SystemExit(f"VisionFleet: {exc}") from exc
            for track in pipeline.tracks:
                if track.active:
                    seen_markers.setdefault(track.track_id, track.class_name)

            fps = fps_meter.tick()
            frame = renderer.draw(
                frame,
                pipeline.detections,
                pipeline.obstacles,
                pipeline.fleet,
                fps,
                tracks=pipeline.tracks,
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
        marker_total = sum(1 for track in pipeline.tracks if track.active)
        marker_ids = ", ".join(
            f"#{track_id} {name}" for track_id, name in sorted(seen_markers.items())
        ) or "none"
        print(
            f"Frames: {frame_count} | Wall clock: {elapsed:.2f} s | "
            f"Average FPS: {frame_count / elapsed:.1f} | "
            f"Robots: {len(pipeline.fleet.robots) if pipeline.fleet else 0} | "
            f"Obstacles: {len(pipeline.obstacles)} | "
            f"Markers: {marker_total} active, {len(seen_markers)} seen ({marker_ids})"
        )
    else:
        print("No frames processed.")


if __name__ == "__main__":
    main()
