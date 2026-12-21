# VisionFleet stage 3 - latency and stability report

Measured on 21 December 2026 on this laptop: 13th Gen Intel Core i5-13450HX, CPU only (no GPU), Python 3.14.2. Input clip: `assets/stage2_clip.mp4` (1280x720, 30 FPS, 240 frames, 3 robot markers). The benchmark rows come from `.venv\Scripts\python.exe -m scripts.benchmark`, which runs the real pipeline, detectors, ID check and test suite. The demo row comes from the 1590-frame run that built `output/stage3_demo.mp4` (`scripts.make_stage3_demo`). The webcam rows come from the checks below. `config.py` sets `OMP_NUM_THREADS=4` for CPU inference (Ultralytics defaults it to 1).

## Results

| Check | Result |
| --- | --- |
| Full pipeline FPS (3 runs x 240 frames, `main.py --headless`, no `--save`) | 9.7 FPS mean (runs: 9.6, 9.6, 9.9) |
| Marker detector per frame (fine-tuned YOLO11n, 480 px, conf 0.15) | 44.5 ms mean, 46.3 ms median (480 timed frames) |
| Obstacle detector per call (YOLO11n COCO, 640 px, runs every 3rd frame) | 28.8 ms mean, 27.3 ms median (60 calls, about 9.6 ms per frame amortized) |
| ID switches over the stage 3 demo run (1590 frames = 6.6 loops of the clip) | 0 |
| Unique marker IDs | 3: #1 round_bot, #2 square_bot, #3 tri_bot |
| Frames where a marker class had no active track | 0 |
| Stage 3 demo run, live stats panel in the video (loop time, no drawing or encoding) | 12.8 FPS mean, 47.2 ms per marker frame |
| Tests (`pytest -q`) | 37 passed |

## Method

- **Full pipeline FPS:** `main.py --headless --video assets\stage2_clip.mp4 --max-frames 240` runs 3 times as a separate process. Each run reports wall clock and average FPS after the models load. No video is written. The loop covers camera read, obstacle detection every 3rd frame, marker detection every frame, ByteTrack update, grid update, fleet update and the 1280x720 overlay.
- **Detector ms per frame:** the marker detector (`models/robot_markers.pt`, 480 px) runs on 480 clip frames (2 passes); only `detect()` time is counted. The obstacle detector (COCO yolo11n, 640 px) runs every 3rd frame in the pipeline, so its per-call time is shown too.
- **ID switches:** a switch is counted when the active ID of a marker class changes from its first ID. The marker detector and `ByteTracker` run over 1590 frames of the clip looped - the same 53 s of pipeline used in the stage 3 video. A missing frame is counted when a marker class has no active track.
- **Two FPS numbers:** the benchmark's 9.7 FPS covers the whole `main.py` loop, including the 1280x720 overlay draw. The demo's live stats panel uses the same meter as the `main.py` HUD: it times camera read, detection, tracking, grid and robot updates, but not the layout drawing or video encoding. That is why the panel reads a little higher (12.8 FPS mean during the 1590-frame demo run).
- Other apps on the PC change FPS and ms. Raw numbers are written to `runs\stage3_benchmark.json` and `runs\stage3_demo_stats.json` (ignored by git); rerun the commands above to refresh them.

## Live webcam check

- `main.py --camera 0 --max-frames 12` (windowed) started cleanly, opened camera 0 with DirectShow at 30 FPS and exited with code 0 after 12 frames in 3.37 s.
- `main.py --camera 0 --headless --max-frames 10` ran 10 frames and exited with code 0. After the final pipeline change, `main.py --camera 0 --headless --max-frames 5` also ran cleanly.
- The webcam view had 0 marker detections and 0 obstacle detections in those frames (no markers in front of the camera), so live marker tracking on a real desk was not checked.
- `main.py --camera 99 --headless` printed `VisionFleet: no camera found at index 99. Connect a camera or use --video PATH.` and exited with code 1. OpenCV prints its own backend warnings before this message.
