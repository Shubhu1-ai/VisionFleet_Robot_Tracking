"""One VisionFleet pipeline step: detect, track, map and move robots."""

from collections import deque
import random
import time

import config
from src.byte_track import ByteTracker
from src.occupancy import OccupancyGrid, ObstacleTracker, detections_to_obstacles
from src.robots import Fleet


class FpsMeter:
    def __init__(self, window_frames=40):
        self._times = deque(maxlen=window_frames)

    def tick(self):
        self._times.append(time.perf_counter())
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        if elapsed <= 0.0:
            return 0.0
        return (len(self._times) - 1) / elapsed


class Pipeline:
    """Obstacles every Nth frame, markers every frame, then grid and fleet updates."""

    def __init__(self, obstacle_detector, marker_detector, table_map):
        self.obstacle_detector = obstacle_detector
        self.marker_detector = marker_detector
        self.table_map = table_map
        self.grid = OccupancyGrid(table_map.width_m, table_map.depth_m, config.CELL_SIZE_M)
        self.obstacle_tracker = ObstacleTracker()
        self.marker_tracker = ByteTracker()
        self.rng = random.Random(config.GOAL_SEED)
        self.fleet = None
        self.detections = []
        self.obstacles = []
        self.tracks = []
        self.frame_index = 0
        self.marker_ms = 0.0

    def step(self, frame, dt):
        if self.frame_index % config.DETECT_EVERY_N_FRAMES == 0:
            self.detections = self.obstacle_detector.detect(frame)
            raw_obstacles = detections_to_obstacles(self.detections, self.table_map)
            self.obstacles = self.obstacle_tracker.update(raw_obstacles)
            grid_changed = self.grid.set_obstacles(
                self.obstacles, clearance_m=config.ROBOT_RADIUS_M
            )
        else:
            grid_changed = False

        started = time.perf_counter()
        marker_detections = self.marker_detector.detect(frame)
        self.marker_ms = (time.perf_counter() - started) * 1000.0
        self.tracks = self.marker_tracker.update(marker_detections)

        if self.fleet is None:
            self.fleet = Fleet.create(config.ROBOT_COUNT, self.grid, self.rng)
        elif grid_changed:
            self.fleet.replan_blocked(self.grid)

        self.fleet.update(dt, self.grid)
        self.frame_index += 1
        return self.marker_ms
