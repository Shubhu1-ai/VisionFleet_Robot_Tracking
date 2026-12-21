import numpy as np

import config
from src.detector import Detection
from src.map_transform import TableMap
from src.pipeline import Pipeline


class FakeDetector:
    def __init__(self, detections):
        self.detections = detections
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return list(self.detections)


def test_pipeline_detects_every_nth_frame_and_keeps_marker_id():
    table_map = TableMap(config.TABLE_CORNERS_PX, config.TABLE_WIDTH_M, config.TABLE_DEPTH_M)
    obstacles = FakeDetector([])
    markers = FakeDetector([Detection("round_bot", 0.9, (400.0, 420.0, 480.0, 500.0))])
    pipeline = Pipeline(obstacles, markers, table_map)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    for _ in range(6):
        marker_ms = pipeline.step(frame, 1.0 / 30.0)

    assert obstacles.calls == 2
    assert markers.calls == 6
    assert marker_ms >= 0.0
    active = [track for track in pipeline.tracks if track.active]
    assert [track.track_id for track in active] == [1]
    assert pipeline.fleet is not None
    assert len(pipeline.fleet.robots) == config.ROBOT_COUNT
