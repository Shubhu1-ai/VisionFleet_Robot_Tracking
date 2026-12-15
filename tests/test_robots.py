import math
import random

from src.occupancy import Obstacle, OccupancyGrid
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


def test_replan_only_the_blocked_robot():
    grid = OccupancyGrid(1.0, 0.5, 0.1)
    first = make_robot(0, 0.05, 0.05)
    second = make_robot(1, 0.05, 0.45)
    assert first.set_route(grid, (8, 0))
    assert second.set_route(grid, (8, 4))
    second_route = (list(second.path_cells), list(second.path))
    fleet = Fleet([first, second], random.Random(0))

    grid.set_obstacles([Obstacle(0.55, 0.05, 0.04)])
    replanned = fleet.replan_blocked(grid)

    assert replanned == [0]
    assert (5, 0) not in first.path_cells
    assert (list(second.path_cells), list(second.path)) == second_route
