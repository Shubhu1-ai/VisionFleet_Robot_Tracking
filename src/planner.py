"""A* route planning on the occupancy grid."""

import heapq
import math

_STEP = 1.0
_DIAGONAL = math.sqrt(2.0)
_MOVES = (
    (1, 0, _STEP),
    (-1, 0, _STEP),
    (0, 1, _STEP),
    (0, -1, _STEP),
    (1, 1, _DIAGONAL),
    (1, -1, _DIAGONAL),
    (-1, 1, _DIAGONAL),
    (-1, -1, _DIAGONAL),
)


def _octile(cell, goal):
    dx = abs(cell[0] - goal[0])
    dy = abs(cell[1] - goal[1])
    return max(dx, dy) + (_DIAGONAL - 1.0) * min(dx, dy)


def _reconstruct(came_from, start, goal):
    path = [goal]
    cell = goal
    while cell != start:
        cell = came_from[cell]
        path.append(cell)
    path.reverse()
    return path


def astar(grid, start, goal):
    """Return cells from start to goal, or [] if no route exists.

    The start cell may be blocked so a robot can plan out of a newly covered cell.
    """
    if not grid.in_bounds(start) or not grid.is_free(goal):
        return []
    if start == goal:
        return [start]

    open_heap = [(_octile(start, goal), 0.0, start)]
    came_from = {}
    cost_so_far = {start: 0.0}

    while open_heap:
        _estimate, cost, current = heapq.heappop(open_heap)
        if cost > cost_so_far.get(current, math.inf):
            continue
        if current == goal:
            return _reconstruct(came_from, start, goal)

        for dx, dy, step_cost in _MOVES:
            neighbor = (current[0] + dx, current[1] + dy)
            if not grid.is_free(neighbor):
                continue
            if dx != 0 and dy != 0:
                side_a = (current[0] + dx, current[1])
                side_b = (current[0], current[1] + dy)
                if not (grid.is_free(side_a) and grid.is_free(side_b)):
                    continue
            new_cost = cost + step_cost
            if new_cost < cost_so_far.get(neighbor, math.inf):
                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = current
                priority = new_cost + _octile(neighbor, goal)
                heapq.heappush(open_heap, (priority, new_cost, neighbor))
    return []
