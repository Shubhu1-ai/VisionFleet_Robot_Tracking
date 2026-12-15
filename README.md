# VisionFleet

VisionFleet turns a webcam view of a table into a small warehouse floor. Real objects on the table become round obstacles. Virtual robots drive between goals, plan routes with A* on a 10 cm grid, and replan around the detected objects. Robots wait when another robot is close ahead, and they reroute or pick a new goal if the wait continues. This is the stage 1 demo: one camera, four robots by default, CPU only.

## Run

From `D:\Buff_AI\VisionFleet`:

```powershell
.venv\Scripts\python.exe main.py
```

Use `--video path\to\clip.mp4` to run from a video file at its source frame rate. Use `--camera N` to pick another camera. The first run downloads `yolo11n.pt` into the project if it is missing.

## Controls

- `Q` or `Esc`: quit.
- `config.py`: edit the default table corners, table size in metres, robot count, confidence threshold, classes and robot speed.
- Optional calibration: run `.venv\Scripts\python.exe calibrate.py`, then left-click the four table corners in order: far-left, far-right, near-right, near-left. Press `R` to reset and `Q` to quit. The corners are saved to `calibration.json` and loaded on the next run. Delete that file to use the default rectangle in `config.py` again.

## Headless test (no webcam)

```powershell
.venv\Scripts\python.exe main.py --headless --video assets\test_clip.mp4 --max-frames 240
```

- Use `--save output\stage1_demo.mp4` to write the annotated video.
- On this PC (quiet CPU): 240 frames at 1280x720, 4 robots and 3 detected obstacles. Measured **32.8 FPS** without `--save` and **28.3 FPS** with `--save`. FPS drops when other apps load the machine.
- Detection runs every 3rd frame (`DETECT_EVERY_N_FRAMES` in `config.py`) to keep the overlay near 30 FPS. YOLO11n is trained on COCO classes; it has no `box` class, so that config entry is ignored.
- The test clip is a static frame from a free Pexels photo by Katrin Bolovtsova (photo 6193649).

## Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

The tests cover the perspective transform and calibration, occupancy grid, detection mapping and tracking, camera FPS, A*, robot waiting and recovery, crowded-table startup, and selective replanning.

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
