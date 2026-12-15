from types import SimpleNamespace

import pytest

from src.map_transform import TableMap
from src.occupancy import Obstacle, ObstacleTracker, OccupancyGrid, detections_to_obstacles


def test_obstacles_block_cells_and_report_changes():
    grid = OccupancyGrid(0.5, 0.5, 0.1)
    assert grid.blocked.shape == (5, 5)

    assert grid.set_obstacles([Obstacle(0.05, 0.05, 0.04)])
    assert grid.blocked[0, 0]
    assert not grid.blocked[0, 1]
    assert not grid.set_obstacles([Obstacle(0.05, 0.05, 0.04)])

    assert grid.set_obstacles([Obstacle(0.45, 0.45, 0.04)])
    assert not grid.blocked[0, 0]
    assert grid.blocked[4, 4]


def test_clearance_blocks_nearby_cells():
    grid = OccupancyGrid(0.5, 0.5, 0.1)
    grid.set_obstacles([Obstacle(0.05, 0.05, 0.02)], clearance_m=0.09)
    assert grid.blocked[0, 0]
    assert grid.blocked[0, 1]
    assert not grid.blocked[0, 2]


def test_world_to_cell_and_center():
    grid = OccupancyGrid(1.0, 0.8, 0.1)
    assert grid.world_to_cell((0.0, 0.0)) == (0, 0)
    assert grid.world_to_cell((0.19, 0.31)) == (1, 3)
    assert grid.cell_center((1, 3)) == pytest.approx((0.15, 0.35))


def test_detection_maps_to_floor_obstacle_inside_table():
    table = TableMap(((0, 0), (100, 0), (100, 80), (0, 80)), 1.0, 0.8)
    detections = [
        SimpleNamespace(class_name="cup", confidence=0.9, bbox=(40.0, 20.0, 60.0, 50.0)),
        SimpleNamespace(class_name="cup", confidence=0.9, bbox=(120.0, 20.0, 140.0, 50.0)),
    ]

    obstacles = detections_to_obstacles(detections, table)

    assert len(obstacles) == 1
    assert (obstacles[0].x, obstacles[0].y) == pytest.approx((0.5, 0.5))
    assert obstacles[0].radius == pytest.approx(0.1)
    assert obstacles[0].class_name == "cup"


def test_tracker_keeps_ids_smooths_and_drops_old_tracks():
    tracker = ObstacleTracker(
        match_distance=0.15, smoothing=0.5, confirm_hits=1, max_misses=2
    )
    first = tracker.update([Obstacle(0.20, 0.20, 0.05, "cup")])[0]
    moved = tracker.update([Obstacle(0.22, 0.20, 0.05, "cup")])[0]

    assert moved.track_id == first.track_id
    assert moved.x == pytest.approx(0.21)
    assert tracker.update([])
    assert tracker.update([])
    assert tracker.update([]) == []
