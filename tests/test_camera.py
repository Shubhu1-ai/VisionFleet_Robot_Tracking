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
