import math
import random

import pytest

from src.occupancy import Obstacle, ObstacleTracker, OccupancyGrid
from src.robots import Fleet, Robot, is_ahead


def make_robot(robot_id, x, y, heading=0.0):
    return Robot(robot_id, x, y, heading, color=(255, 255, 255), speed=0.3)


def test_robot_waits_when_another_robot_is_close_ahead():
    grid = OccupancyGrid(1.0, 0.5, 0.1)
    robot = make_robot(0, 0.25, 0.05)
    assert robot.set_route(grid, (7, 0))
    other = make_robot(1, 0.45, 0.05, heading=math.pi)

    assert is_ahead(robot, other)
    status = robot.update(1.0 / 30.0, [robot, other])

    assert status == "waiting"
    assert robot.waiting
    assert (robot.x, robot.y) == (0.25, 0.05)


def test_robot_moves_when_other_robot_is_behind_or_far():
    grid = OccupancyGrid(1.0, 0.5, 0.1)
    robot = make_robot(0, 0.25, 0.05)
    assert robot.set_route(grid, (8, 0))
    behind = make_robot(1, 0.05, 0.05)
    far_ahead = make_robot(2, 0.65, 0.05)

    assert not is_ahead(robot, behind)
    assert not is_ahead(robot, far_ahead)
    status = robot.update(1.0 / 30.0, [robot, behind, far_ahead])

    assert status == "moving"
    assert robot.x > 0.25


def test_wait_zone_catches_crossing_robot_but_not_side_robot():
    robot = make_robot(0, 0.25, 0.05)
    crossing = make_robot(1, 0.35, 0.15, heading=-math.pi / 2)
    beside = make_robot(2, 0.40, 0.25)

    assert is_ahead(robot, crossing)
    assert not is_ahead(robot, beside)


def test_head_on_wait_resolves_in_a_narrow_corridor():
    grid = OccupancyGrid(0.8, 0.3, 0.1)
    grid.blocked[0, :] = True
    grid.blocked[2, :] = True
    first = make_robot(0, 0.25, 0.15)
    second = make_robot(1, 0.55, 0.15, heading=math.pi)
    assert first.set_route(grid, (6, 1))
    assert second.set_route(grid, (0, 1))
    fleet = Fleet([first, second], random.Random(0))
    initial_goals = (first.goal_cell, second.goal_cell)

    for _ in range(45):
        fleet.update(1.0 / 30.0, grid)

    assert (first.goal_cell, second.goal_cell) != initial_goals
    assert not (first.waiting and second.waiting)


def test_replan_only_the_blocked_robot():
    grid = OccupancyGrid(1.0, 0.5, 0.1)
    first = make_robot(0, 0.05, 0.05)
    second = make_robot(1, 0.05, 0.45)
    assert first.set_route(grid, (8, 0))
    assert second.set_route(grid, (8, 4))
    second_route = (list(second.path_cells), list(second.path))
    fleet = Fleet([first, second], random.Random(0))

    tracker = ObstacleTracker()
    obstacles = tracker.update([Obstacle(0.55, 0.05, 0.04, "cup")])
    grid.set_obstacles(obstacles)
    replanned = fleet.replan_blocked(grid)

    assert replanned == [0]
    assert (5, 0) not in first.path_cells
    assert (list(second.path_cells), list(second.path)) == second_route


def test_create_rejects_crowded_table_instead_of_overlapping_spawns():
    grid = OccupancyGrid(0.4, 0.1, 0.1)
    with pytest.raises(ValueError):
        Fleet.create(4, grid, random.Random(0))
