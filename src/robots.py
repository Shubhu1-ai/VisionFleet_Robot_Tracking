"""Virtual robots, their routes, and simple traffic handling."""

import math
import random
from dataclasses import dataclass, field

import config
from src.planner import astar


def angle_difference(a, b):
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def _turn_toward(current, target, max_step):
    difference = angle_difference(target, current)
    if abs(difference) <= max_step:
        return target
    return current + math.copysign(max_step, difference)


def is_ahead(
    robot,
    other,
    heading=None,
    distance=config.ROBOT_WAIT_DISTANCE_M,
    clearance=config.ROBOT_WAIT_LATERAL_M,
):
    dx = other.x - robot.x
    dy = other.y - robot.y
    facing = robot.heading if heading is None else heading
    forward = dx * math.cos(facing) + dy * math.sin(facing)
    lateral = abs(-dx * math.sin(facing) + dy * math.cos(facing))
    return 0.0 < forward <= distance and lateral <= clearance


@dataclass
class Robot:
    robot_id: int
    x: float
    y: float
    heading: float
    color: tuple[int, int, int]
    radius: float = config.ROBOT_RADIUS_M
    speed: float = config.ROBOT_SPEED_MPS
    goal_cell: tuple[int, int] | None = None
    goal: tuple[float, float] | None = None
    path: list[tuple[float, float]] = field(default_factory=list)
    path_cells: list[tuple[int, int]] = field(default_factory=list)
    path_index: int = 0
    waiting: bool = False
    wait_time: float = 0.0

    def set_route(self, grid, goal_cell):
        start_cell = grid.world_to_cell((self.x, self.y))
        cells = astar(grid, start_cell, goal_cell)
        if not cells:
            return False
        self.goal_cell = goal_cell
        self.goal = grid.cell_center(goal_cell)
        self.path_cells = cells[1:]
        self.path = [grid.cell_center(cell) for cell in self.path_cells]
        self.path_index = 0
        self.wait_time = 0.0
        return True

    def replan(self, grid):
        if self.goal_cell is None:
            return False
        return self.set_route(grid, self.goal_cell)

    def route_blocked(self, grid):
        if self.goal_cell is None or not grid.is_free(self.goal_cell):
            return True
        if not grid.is_free(grid.world_to_cell((self.x, self.y))):
            return True
        return any(not grid.is_free(cell) for cell in self.path_cells[self.path_index:])

    def blocker(self, robots, heading=None):
        closest = None
        closest_gap = math.inf
        for other in robots:
            if other.robot_id == self.robot_id:
                continue
            gap = math.hypot(other.x - self.x, other.y - self.y)
            if gap < closest_gap and is_ahead(self, other, heading=heading):
                closest = other
                closest_gap = gap
        return closest

    def _next_waypoint(self):
        while self.path_index < len(self.path):
            target = self.path[self.path_index]
            if math.hypot(target[0] - self.x, target[1] - self.y) > 1e-6:
                return target
            self.path_index += 1
        return None

    def _advance(self, dt):
        target = self.path[self.path_index]
        dx = target[0] - self.x
        dy = target[1] - self.y
        gap = math.hypot(dx, dy)
        step = self.speed * dt
        if gap <= step:
            self.x, self.y = target
            self.path_index += 1
        else:
            self.x += dx / gap * step
            self.y += dy / gap * step

    def update(self, dt, robots):
        self.waiting = False
        target = self._next_waypoint()
        if target is None:
            self.path = []
            self.path_cells = []
            self.path_index = 0
            self.wait_time = 0.0
            return "arrived"

        desired = math.atan2(target[1] - self.y, target[0] - self.x)
        turn_step = math.radians(config.ROBOT_TURN_RATE_DEG) * dt
        self.heading = _turn_toward(self.heading, desired, turn_step)
        if abs(angle_difference(desired, self.heading)) > math.radians(20.0):
            return "turning"

        if self.blocker(robots, heading=desired) is not None:
            self.waiting = True
            self.wait_time += dt
            return "waiting"

        self.wait_time = 0.0
        self._advance(dt)
        if self._next_waypoint() is None:
            self.path = []
            self.path_cells = []
            self.path_index = 0
            return "arrived"
        return "moving"


class Fleet:
    def __init__(self, robots, rng=None):
        self.robots = robots
        self.rng = rng or random.Random(config.GOAL_SEED)
        self.last_replanned = []

    @classmethod
    def create(cls, count, grid, rng=None):
        rng = rng or random.Random(config.GOAL_SEED)
        cells = _choose_start_cells(grid, count, rng)
        if len(cells) < count:
            raise ValueError(
                f"Not enough free space on the table for {count} robots. "
                "Remove objects or lower ROBOT_COUNT in config.py."
            )
        robots = []
        for index, cell in enumerate(cells):
            x, y = grid.cell_center(cell)
            robots.append(
                Robot(
                    robot_id=index,
                    x=x,
                    y=y,
                    heading=rng.uniform(-math.pi, math.pi),
                    color=config.ROBOT_COLORS[index % len(config.ROBOT_COLORS)],
                )
            )
        fleet = cls(robots, rng)
        for robot in robots:
            fleet.assign_goal(robot, grid)
        return fleet

    def assign_goal(self, robot, grid):
        candidates = grid.free_cells()
        self.rng.shuffle(candidates)
        start_cell = grid.world_to_cell((robot.x, robot.y))
        other_goals = [
            other.goal_cell
            for other in self.robots
            if other.robot_id != robot.robot_id and other.goal_cell is not None
        ]

        for cell in candidates:
            if cell == start_cell:
                continue
            cx, cy = grid.cell_center(cell)
            if math.hypot(cx - robot.x, cy - robot.y) < config.MIN_GOAL_DISTANCE_M:
                continue
            if any(abs(cell[0] - g[0]) + abs(cell[1] - g[1]) < 3 for g in other_goals):
                continue
            if robot.set_route(grid, cell):
                return True

        for cell in candidates:
            if cell != start_cell and robot.set_route(grid, cell):
                return True

        robot.goal_cell = None
        robot.goal = None
        robot.path = []
        robot.path_cells = []
        robot.path_index = 0
        return False

    def replan_blocked(self, grid):
        self.last_replanned = []
        for robot in self.robots:
            if not robot.route_blocked(grid):
                continue
            if not robot.replan(grid):
                self.assign_goal(robot, grid)
            self.last_replanned.append(robot.robot_id)
        return self.last_replanned

    def _grid_without_robots(self, robot, grid):
        clearance = robot.radius * 2.6
        circles = [
            (other.x, other.y, clearance)
            for other in self.robots
            if other.robot_id != robot.robot_id
        ]
        return grid.with_circles(circles)

    def _resolve_wait(self, robot, grid):
        temporary_grid = self._grid_without_robots(robot, grid)
        resolved = robot.replan(temporary_grid)
        if not resolved:
            resolved = self.assign_goal(robot, temporary_grid)
        robot.wait_time = 0.0
        return resolved

    def update(self, dt, grid):
        for robot in self.robots:
            status = robot.update(dt, self.robots)
            if status == "arrived":
                self.assign_goal(robot, grid)
            elif status == "waiting" and robot.wait_time >= config.ROBOT_WAIT_REPLAN_S:
                self._resolve_wait(robot, grid)


def _choose_start_cells(grid, count, rng):
    free = grid.free_cells()
    if len(free) < count:
        return []
    minimum_spacing = 2.0 * config.ROBOT_RADIUS_M + 0.01
    spacings = {max(config.ROBOT_START_SPACING_M, minimum_spacing), minimum_spacing}
    if 0.2 >= minimum_spacing:
        spacings.add(0.2)
    for min_distance in sorted(spacings, reverse=True):
        cells = []
        for cell in rng.sample(free, len(free)):
            cx, cy = grid.cell_center(cell)
            if all(
                math.hypot(cx - grid.cell_center(other)[0], cy - grid.cell_center(other)[1])
                >= min_distance
                for other in cells
            ):
                cells.append(cell)
                if len(cells) == count:
                    return cells
    return []
