import pytest

from src.occupancy import Obstacle, OccupancyGrid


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
