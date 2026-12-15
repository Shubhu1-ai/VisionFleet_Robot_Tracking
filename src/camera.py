"""Webcam and video capture."""

import os

import cv2

import config


class Camera:
    def __init__(self, source=None, size=config.FRAME_SIZE):
        self.source = config.CAMERA_INDEX if source is None else source
        self.size = (int(size[0]), int(size[1]))
        self.is_video_file = not isinstance(self.source, int)
        self._capture = self._open()
        self.fps = self._read_fps()

    def _open(self):
        if not self.is_video_file and os.name == "nt":
            capture = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            if capture.isOpened():
                self._configure_camera(capture)
                return capture
            capture.release()
        source = str(self.source) if self.is_video_file else self.source
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise RuntimeError(
                f"Cannot open camera or video: {self.source}. "
                "Check the camera index or use --video PATH."
            )
        if not self.is_video_file:
            self._configure_camera(capture)
        return capture

    def _configure_camera(self, capture):
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        capture.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)

    def _read_fps(self):
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        if 1.0 <= fps <= 120.0:
            return float(fps)
        return float(config.TARGET_FPS)

    def read(self):
        ok, frame = self._capture.read()
        if not ok or frame is None:
            return False, None
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return True, frame

    def release(self):
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.release()
