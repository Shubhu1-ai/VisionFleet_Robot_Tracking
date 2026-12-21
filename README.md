# VisionFleet

VisionFleet turns a webcam view of a table into a small warehouse floor. A fine-tuned YOLO11n detector finds three robot marker types. A small ByteTrack-style tracker gives each marker one stable ID. Real objects on the table become round obstacles on a 10 cm occupancy grid. Four virtual robots plan A* routes, replan around obstacles, and wait for each other. One camera, CPU only, with OpenCV, NumPy and Ultralytics.

![VisionFleet stage 3 demo](docs/demo_preview.jpg)

*One frame from the stage 3 demo video (`output/stage3_demo.mp4`). Left: the camera view with marker boxes, classes and stable IDs. Right: the top-down map with the occupancy grid, obstacles, planned routes and moving robots.*

## Stage 3 showcase

- **Demo video:** `output/stage3_demo.mp4` - 60 s, 1280x720, 30 FPS, no sound. It has a short title card, 53 s of the pipeline running on `assets/stage2_clip.mp4` (looped), and the closing line "Vision only. Runs on a laptop CPU." The live stats panel shows the measured pipeline FPS, marker detector time, tracked IDs and obstacle count. The file uses the `mp4v` (MPEG-4 Part 2) codec: it plays in VLC and desktop media players, but some web browsers cannot play it. `output/` is ignored by git; rebuild the video with the command below.
- **Latency and stability report:** [docs/stage3_report.md](docs/stage3_report.md) - measured on this laptop, CPU only.
- **Webcam check:** `main.py` opens camera 0 by default. If no camera is found, it prints a clear message and exits with code 1:
  `VisionFleet: no camera found at index 0. Connect a camera or use --video PATH.`
- **Real camera check:** camera 0 started cleanly and exited with code 0, but the view had no markers, so live tracking on a desk is not checked yet. Details are in the [stage 3 report](docs/stage3_report.md).

## Results

Measured on this laptop (13th Gen Intel Core i5-13450HX, CPU only). See the [stage 3 report](docs/stage3_report.md) for the method.

| Check | Result |
| --- | --- |
| Full pipeline FPS (`main.py --headless --video assets\stage2_clip.mp4 --max-frames 240`, no save) | 9.7 FPS mean (3 runs: 9.6, 9.6, 9.9) |
| Marker detector per frame (fine-tuned YOLO11n, 480 px, CPU) | 44.5 ms mean, 46.3 ms median |
| ID switches over the stage 3 demo run (1590 frames, clip looped) | 0 switches; 3 unique IDs, one per class |
| Held-out test split mAP@50 (40 images, 120 markers) | 1.00 (mAP@50-95 0.978) |
| Tests | 37 passed |

- The FPS row covers the full loop: camera read, obstacle detection every 3rd frame, marker detection every frame, tracking, grid update, robot update and overlay. The demo video is encoded at 30 FPS; encoding time is not in the FPS.
- The demo's live stats panel uses the same meter as the in-app HUD, which does not count overlay drawing or video encoding. Over the 1590-frame demo run it averaged 12.8 FPS and 47.2 ms per marker frame.
- FPS and detector time change with CPU load from other apps.
- The mAP row is from stage 2. The test images come from the same generator as the training data, so they are easier than a new camera view.

## Run

From `D:\Buff_AI\VisionFleet`:

```powershell
# live webcam (use --camera N for another camera)
.venv\Scripts\python.exe main.py

# stage 2 clip, headless, no window
.venv\Scripts\python.exe main.py --headless --video assets\stage2_clip.mp4 --max-frames 240

# build the 60 s stage 3 video and its preview frame
.venv\Scripts\python.exe -m scripts.make_stage3_demo --preview docs\demo_preview.jpg

# latency and stability numbers (also runs the tests)
.venv\Scripts\python.exe -m scripts.benchmark

# tests
.venv\Scripts\python.exe -m pytest -q
```

Save an annotated clip with `--save`, for example:
`.venv\Scripts\python.exe main.py --headless --video assets\stage2_clip.mp4 --max-frames 240 --save output\stage2_demo.mp4`

Controls and settings:
- `Q` or `Esc` closes the window. `--camera N` picks another camera. `--video path\clip.mp4` runs from a file at its own frame rate.
- `config.py` holds the table corners, table size, robot count, confidence thresholds, marker classes and colors, tracker thresholds and robot speed.
- Optional calibration: run `.venv\Scripts\python.exe calibrate.py`, then click the four table corners: far-left, far-right, near-right, near-left. Press `R` to reset and `Q` to quit. The corners are saved to `calibration.json` and loaded on the next run. Delete that file to use the rectangle in `config.py`.

## Markers, dataset and model (stage 2)

- Classes: `round_bot`, `square_bot` and `tri_bot`. White direction marks, dark rims and wheels help the detector separate them.
- Dataset: 280 images at 960x540 in `data/robot_markers` (train 200, val 40, test 40) with 840 markers, 280 per class. Half are markers on the test-clip desk and half are procedural top-down tabletops with varied lighting, angles, props and rotations. The test split uses its own seed range.
- Model: `models/robot_markers.pt`, fine-tuned from `yolo11n.pt` for 22 epochs at 480 px on CPU.
- Tracker: `src/byte_track.py` - a Kalman box filter, high and low score matching, greedy IoU matching and a 30-frame lost-track buffer.
- Demo clip: `assets/stage2_clip.mp4` (1280x720, 30 FPS, 240 frames) shows the three markers moving on the test-clip desk.
- Rebuild from `D:\Buff_AI\VisionFleet`:

```powershell
.venv\Scripts\python.exe -m scripts.build_dataset
.venv\Scripts\python.exe -m scripts.make_demo_clip
.venv\Scripts\python.exe -m scripts.train_detector
.venv\Scripts\python.exe -m scripts.eval_detector
```

## How it compares

- A plain YOLO demo draws boxes on a camera view and stops there.
- Defect detection says if a product is good or bad; pose estimation finds object orientation or gripper pose; SLAM builds a map and localizes a moving camera or robot in it.
- VisionFleet maps one fixed camera to a 1.6 x 0.8 m floor, plans A* routes on a 10 cm occupancy grid, and moves four robots around the detected objects.
- Stage 2 adds a small fine-tuned marker detector and a ByteTrack-style tracker, so each robot marker keeps one ID.
- Everything runs on a laptop CPU with OpenCV, NumPy and Ultralytics. No robot, GPU or extra framework is needed.

## Tests

`.venv\Scripts\python.exe -m pytest -q` runs 37 tests. They cover the perspective transform and calibration, occupancy grid, detection mapping and tracking, the pipeline step, camera FPS and the no-camera message, A*, robot waiting and recovery, crowded-table startup, selective replanning, the ByteTrack-style tracker, the dataset layout and the fine-tuned marker model.

## Fresh setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The first run downloads `yolo11n.pt` into the project if it is missing. The test clip is a static frame from a free Pexels photo by Katrin Bolovtsova (photo 6193649).
