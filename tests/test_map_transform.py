import json

import pytest

import config
from src.map_transform import TableMap, load_corners, save_corners

CORNERS = ((160, 240), (1120, 240), (1220, 620), (60, 620))
TABLE = TableMap(CORNERS, 1.6, 0.8)


def test_corners_map_to_table_corners():
    assert TABLE.image_to_floor(CORNERS[0]) == pytest.approx((0.0, 0.0), abs=1e-4)
    assert TABLE.image_to_floor(CORNERS[1]) == pytest.approx((1.6, 0.0), abs=1e-4)
    assert TABLE.image_to_floor(CORNERS[2]) == pytest.approx((1.6, 0.8), abs=1e-4)
    assert TABLE.image_to_floor(CORNERS[3]) == pytest.approx((0.0, 0.8), abs=1e-4)


def test_image_and_floor_round_trip():
    for floor_point in ((0.2, 0.3), (0.8, 0.4), (1.45, 0.72)):
        image_point = TABLE.floor_to_image(floor_point)
        assert TABLE.image_to_floor(image_point) == pytest.approx(floor_point, abs=1e-4)


def test_contains_image_point():
    assert TABLE.contains_image_point((700, 420))
    assert not TABLE.contains_image_point((40, 100))


def test_load_corners_falls_back_to_config(tmp_path):
    assert load_corners(tmp_path / "missing.json") == config.TABLE_CORNERS_PX


def test_save_and_load_corners_round_trip(tmp_path):
    path = tmp_path / "calibration.json"
    points = [(10, 20), (300, 20), (300, 200), (10, 200)]

    save_corners(points, path)

    assert load_corners(path) == tuple(points)


def test_load_corners_scales_saved_frame_size(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FRAME_SIZE", (640, 360))
    path = tmp_path / "calibration.json"
    path.write_text(
        json.dumps(
            {
                "frame_size": [1280, 720],
                "corners_px": [[100, 50], [900, 50], [900, 650], [100, 650]],
            }
        ),
        encoding="utf-8",
    )

    corners = load_corners(path)

    assert corners == ((50.0, 25.0), (450.0, 25.0), (450.0, 325.0), (50.0, 325.0))
