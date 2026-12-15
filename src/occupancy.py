"""Obstacles and the coarse floor occupancy grid."""

import math
from dataclasses import dataclass, replace

import numpy as np

import config


@dataclass
class Obstacle:
    x: float
    y: float
    radius: float
    class_name: str = "object"
    track_id: int = -1


def detections_to_obstacles(detections, table_map):
    obstacles = []
    for detection in detections:
        x1, y1, x2, y2 = detection.bbox
        base = ((x1 + x2) / 2.0, y2)
        if not table_map.contains_image_point(base):
            continue
        fx, fy = table_map.image_to_floor(base)
        left = table_map.image_to_floor((x1, y2))
        right = table_map.image_to_floor((x2, y2))
        radius = 0.5 * math.hypot(right[0] - left[0], right[1] - left[1])
        radius = min(max(radius, config.OBSTACLE_RADIUS_MIN_M), config.OBSTACLE_RADIUS_MAX_M)
        obstacles.append(Obstacle(fx, fy, radius, detection.class_name))
    return obstacles


@dataclass
class _Track:
    obstacle: Obstacle
    hits: int
    misses: int = 0


class ObstacleTracker:
    """Assigns IDs to detections and smooths their floor positions."""

    def __init__(
        self,
        match_distance=config.OBSTACLE_TRACK_DISTANCE_M,
        smoothing=config.OBSTACLE_SMOOTHING,
        confirm_hits=config.OBSTACLE_CONFIRM_HITS,
        max_misses=config.OBSTACLE_MAX_MISSES,
    ):
        self.match_distance = match_distance
        self.smoothing = smoothing
        self.confirm_hits = confirm_hits
        self.max_misses = max_misses
        self._tracks = []
        self._next_id = 0

    def update(self, detections):
        pairs = []
        for detection_index, detection in enumerate(detections):
            for track_index, track in enumerate(self._tracks):
                if track.obstacle.class_name != detection.class_name:
                    continue
                distance = math.hypot(
                    track.obstacle.x - detection.x,
                    track.obstacle.y - detection.y,
                )
                if distance <= self.match_distance:
                    pairs.append((distance, detection_index, track_index))
        pairs.sort()

        used_detections = set()
        used_tracks = set()
        for _distance, detection_index, track_index in pairs:
            if detection_index in used_detections or track_index in used_tracks:
                continue
            used_detections.add(detection_index)
            used_tracks.add(track_index)
            track = self._tracks[track_index]
            detection = detections[detection_index]
            alpha = self.smoothing
            obstacle = track.obstacle
            obstacle.x = (1.0 - alpha) * obstacle.x + alpha * detection.x
            obstacle.y = (1.0 - alpha) * obstacle.y + alpha * detection.y
            obstacle.radius = (1.0 - alpha) * obstacle.radius + alpha * detection.radius
            track.hits += 1
            track.misses = 0

        new_tracks = []
        for detection_index, detection in enumerate(detections):
            if detection_index in used_detections:
                continue
            obstacle = replace(detection, track_id=self._next_id)
            new_tracks.append(_Track(obstacle, hits=1))
            self._next_id += 1

        surviving = []
        for track_index, track in enumerate(self._tracks):
            if track_index not in used_tracks:
                track.misses += 1
                if track.misses > self.max_misses:
                    continue
            surviving.append(track)
        self._tracks = surviving + new_tracks

        return [
            replace(track.obstacle)
            for track in self._tracks
            if track.hits >= self.confirm_hits
        ]


class OccupancyGrid:
    def __init__(self, width_m, depth_m, cell_size_m=config.CELL_SIZE_M):
        self.width_m = float(width_m)
        self.depth_m = float(depth_m)
        self.cell_size = float(cell_size_m)
        self.cols = int(round(self.width_m / self.cell_size))
        self.rows = int(round(self.depth_m / self.cell_size))
        self.blocked = np.zeros((self.rows, self.cols), dtype=bool)

    def copy(self):
        grid = OccupancyGrid(self.width_m, self.depth_m, self.cell_size)
        grid.blocked = self.blocked.copy()
        return grid

    def in_bounds(self, cell):
        col, row = cell
        return 0 <= col < self.cols and 0 <= row < self.rows

    def is_free(self, cell):
        return self.in_bounds(cell) and not bool(self.blocked[cell[1], cell[0]])

    def world_to_cell(self, point):
        col = int(point[0] // self.cell_size)
        row = int(point[1] // self.cell_size)
        col = min(max(col, 0), self.cols - 1)
        row = min(max(row, 0), self.rows - 1)
        return col, row

    def cell_center(self, cell):
        return ((cell[0] + 0.5) * self.cell_size, (cell[1] + 0.5) * self.cell_size)

    def free_cells(self):
        return [
            (col, row)
            for row in range(self.rows)
            for col in range(self.cols)
            if not self.blocked[row, col]
        ]

    def _mark(self, mask, x, y, radius):
        for row in range(self.rows):
            cy = (row + 0.5) * self.cell_size
            for col in range(self.cols):
                cx = (col + 0.5) * self.cell_size
                if math.hypot(cx - x, cy - y) < radius:
                    mask[row, col] = True

    def set_obstacles(self, obstacles, clearance_m=0.0):
        new_blocked = np.zeros_like(self.blocked)
        for obstacle in obstacles:
            self._mark(
                new_blocked,
                obstacle.x,
                obstacle.y,
                obstacle.radius + clearance_m,
            )
        changed = not np.array_equal(new_blocked, self.blocked)
        self.blocked = new_blocked
        return changed

    def with_circles(self, circles):
        grid = self.copy()
        for x, y, radius in circles:
            self._mark(grid.blocked, x, y, radius)
        return grid
