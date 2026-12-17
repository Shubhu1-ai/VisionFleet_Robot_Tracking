# VisionFleet

VisionFleet turns a webcam view of a table into a small warehouse floor. Real objects on the table become round obstacles. Virtual robots drive between goals, plan routes with A* on a 10 cm grid, and replan around the detected objects. Robots wait when another robot is close ahead, and they reroute or pick a new goal if the wait continues. This is the stage 1 demo: one camera, four robots by default, CPU only.

Stage 2 adds robot markers. A fine-tuned YOLO11n finds three marker types, and a small ByteTrack-style tracker gives each marker one stable ID across frames.

## Robot markers (stage 2)

Three top-down marker types are supported: `round_bot`, `square_bot` and `tri_bot`. The marker detector (`models/robot_markers.pt`, fine-tuned from `yolo11n.pt`) runs on every frame. `src/byte_track.py` is a small ByteTrack-style tracker: a Kalman box filter, high and low score matching, greedy IoU association and a 30-frame lost-track buffer. The overlay shows the box, ID, class and score of each marker next to the stage 1 robots.

- Dataset: 280 images at 960x540 in `data/robot_markers` (train 200, val 40, test 40) with 840 markers, 280 per class. Half are markers on the project test clip desk, half are markers on procedural top-down tabletops with varied lighting, angles, props and marker rotations. The test split uses its own seed range.
- Demo clip: `assets/stage2_clip.mp4` (1280x720, 30 FPS, 240 frames) shows the three markers moving on the test clip desk.
- No extra packages: only OpenCV, NumPy, Ultralytics and pytest.

Rebuild or retrain from `D:\Buff_AI\VisionFleet`:

```powershell
.venv\Scripts\python.exe -m scripts.build_dataset
.venv\Scripts\python.exe -m scripts.make_demo_clip
.venv\Scripts\python.exe -m scripts.train_detector
.venv\Scripts\python.exe -m scripts.eval_detector
.venv\Scripts\python.exe main.py --headless --video assets\stage2_clip.mp4 --max-frames 240 --save output\stage2_demo.mp4
```

Results (this PC, CPU only, 13th Gen Intel Core i5-13450HX):

| Check | Result |
| --- | --- |
| Test split mAP@50 (40 held-out images, 120 markers) | 1.00 (mAP@50-95 0.978, precision 0.998, recall 1.00) |
| Marker detector on CPU, 480 px input | about 52 ms per frame mean (47 ms median), about 19 FPS |
| Full pipeline, stage 2 demo, 240 frames | about 11 FPS without `--save`, about 10 FPS with `--save` |
| Demo tracking | 3 markers, 3 IDs for the whole clip |

The test numbers come from held-out images made by the same generator as the training data, so they are easier than a new camera view. Expect lower scores on a real desk with new lighting.

## Run

From `D:\Buff_AI\VisionFleet`:

```powershell
.venv\Scripts\python.exe main.py
```

Use `--video path\to\clip.mp4` to run from a video file at its source frame rate. Use `--camera N` to pick another camera. The first run downloads `yolo11n.pt` into the project if it is missing.

## Controls

- `Q` or `Esc`: quit.
- `config.py`: edit the default table corners, table size in metres, robot count, confidence threshold, classes and robot speed. It also holds the marker confidence, image size, tracker thresholds and lost-track buffer.
- Optional calibration: run `.venv\Scripts\python.exe calibrate.py`, then left-click the four table corners in order: far-left, far-right, near-right, near-left. Press `R` to reset and `Q` to quit. The corners are saved to `calibration.json` and loaded on the next run. Delete that file to use the default rectangle in `config.py` again.

## Headless test (no webcam)

```powershell
.venv\Scripts\python.exe main.py --headless --video assets\test_clip.mp4 --max-frames 240
```

- Use `--save output\stage1_demo.mp4` to write the annotated video.
- Stage 1 alone measured **32.8 FPS** without `--save` and **28.3 FPS** with `--save` for 240 frames at 1280x720 with 4 robots and 3 detected obstacles. Stage 2 adds marker detection on every frame; the full pipeline now runs at about 11 FPS (see the stage 2 table). FPS drops when other apps load the machine.
- Obstacle detection runs every 3rd frame (`DETECT_EVERY_N_FRAMES` in `config.py`); stage 2 marker detection runs on every frame. YOLO11n is trained on COCO classes; it has no `box` class, so that config entry is ignored.
- The test clip is a static frame from a free Pexels photo by Katrin Bolovtsova (photo 6193649).

## Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

The tests cover the perspective transform and calibration, occupancy grid, detection mapping and tracking, camera FPS, A*, robot waiting and recovery, crowded-table startup, selective replanning, the ByteTrack-style tracker (stable IDs, lost tracks, low-score matching, thresholds), the dataset layout and the fine-tuned marker model.

## Fresh setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## How it compares

- This is more than a YOLO demo: detections become obstacles that change the robots' routes.
- Defect detection classifies a product as good or bad.
- Pose and grasp estimation estimate object orientation or a gripper pose.
- SLAM builds a map and localizes a moving camera or robot in it.
- VisionFleet maps a fixed camera to a metric floor, plans routes on that floor, and lets several robots share the space.
- Stage 2 adds a small fine-tuned marker detector and a ByteTrack-style ID tracker, so each robot marker keeps one ID over time.
