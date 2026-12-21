import subprocess
import sys

import pytest

import config
from src.camera import Camera


def test_video_camera_reads_clip_and_reports_fps():
    clip = config.BASE_DIR / "assets" / "test_clip.mp4"
    with Camera(str(clip), config.FRAME_SIZE) as camera:
        assert camera.is_video_file
        assert camera.fps == pytest.approx(30.0, abs=0.5)
        ok, frame = camera.read()
        assert ok
        assert frame.shape == (720, 1280, 3)


def test_missing_camera_raises_clear_error():
    with pytest.raises(RuntimeError, match="Cannot open camera or video"):
        Camera(99, config.FRAME_SIZE)


def test_main_exits_cleanly_when_no_camera_is_found():
    result = subprocess.run(
        [sys.executable, "main.py", "--camera", "99", "--headless"],
        cwd=config.BASE_DIR,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 1
    assert "VisionFleet: no camera found at index 99." in result.stderr
    assert "Traceback" not in result.stderr

