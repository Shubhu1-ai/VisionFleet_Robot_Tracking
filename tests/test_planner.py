from src.occupancy import OccupancyGrid
from src.planner import astar


def test_astar_goes_around_wall():
    grid = OccupancyGrid(0.6, 0.4, 0.1)
    for row in (0, 2, 3):
        grid.blocked[row, 2] = True

    path = astar(grid, (0, 0), (5, 0))

    assert path[0] == (0, 0)
    assert path[-1] == (5, 0)
    assert (2, 1) in path
    assert all(grid.is_free(cell) for cell in path)
    for first, second in zip(path, path[1:]):
        assert abs(first[0] - second[0]) <= 1
        assert abs(first[1] - second[1]) <= 1


def test_astar_returns_empty_for_unreachable_goal():
    grid = OccupancyGrid(0.5, 0.4, 0.1)
    for row in range(grid.rows):
        grid.blocked[row, 2] = True

    assert astar(grid, (0, 0), (4, 0)) == []
    assert astar(grid, (0, 0), (2, 2)) == []


def test_astar_does_not_cut_blocked_corner():
    grid = OccupancyGrid(0.3, 0.3, 0.1)
    grid.blocked[0, 1] = True
    grid.blocked[1, 0] = True

    assert astar(grid, (0, 0), (1, 1)) == []


def test_astar_can_leave_a_blocked_start_cell():
    grid = OccupancyGrid(0.5, 0.3, 0.1)
    grid.blocked[0, 0] = True

    path = astar(grid, (0, 0), (4, 0))

    assert path[0] == (0, 0)
    assert path[-1] == (4, 0)
    assert all(grid.is_free(cell) for cell in path[1:])
