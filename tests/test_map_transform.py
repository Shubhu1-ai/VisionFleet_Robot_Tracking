import pytest

from src.map_transform import TableMap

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
