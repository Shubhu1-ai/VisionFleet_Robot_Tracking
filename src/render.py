"""Drawing robots, obstacles, routes, and the status overlay."""

import math

import cv2
import numpy as np

import config

DARK = (32, 24, 20)
TEXT = (248, 246, 244)
MUTED = (200, 190, 180)
ACCENT = (235, 190, 40)
HUD_BG = (36, 28, 22)
TABLE_LINE = (248, 240, 226)
OBSTACLE_FILL = (64, 84, 240)
OBSTACLE_LINE = (42, 58, 220)
DETECTION_LINE = (225, 240, 245)
GOAL_RADIUS = 11
TRACK_COLORS = config.MARKER_COLORS


def _rounded_rect(frame, x1, y1, x2, y2, radius, color, alpha):
    height, width = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    panel = roi.copy()
    radius = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(panel, (radius, 0), (x2 - x1 - radius - 1, y2 - y1 - 1), color, -1)
    cv2.rectangle(panel, (0, radius), (x2 - x1 - 1, y2 - y1 - radius - 1), color, -1)
    for cx, cy in (
        (radius, radius),
        (x2 - x1 - radius - 1, radius),
        (radius, y2 - y1 - radius - 1),
        (x2 - x1 - radius - 1, y2 - y1 - radius - 1),
    ):
        cv2.circle(panel, (cx, cy), radius, color, -1, cv2.LINE_AA)
    frame[y1:y2, x1:x2] = cv2.addWeighted(panel, alpha, roi, 1.0 - alpha, 0.0)


def _pill(frame, text, x, y, scale=0.45, text_color=TEXT, bg=HUD_BG, alpha=0.82):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (text_width, text_height), _ = cv2.getTextSize(text, font, scale, thickness)
    pad_x, pad_y = 7, 5
    width = text_width + 2 * pad_x
    height = text_height + 2 * pad_y
    x = max(4, min(x, frame.shape[1] - width - 4))
    y = max(4, min(y, frame.shape[0] - height - 4))
    _rounded_rect(frame, x, y, x + width, y + height, 6, bg, alpha)
    cv2.putText(
        frame,
        text,
        (x + pad_x, y + pad_y + text_height),
        font,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


class Renderer:
    def __init__(self, table_map):
        self.table_map = table_map

    def draw(self, frame, detections, obstacles, fleet, fps, tracks=(), show_hint=True):
        self._draw_table(frame)
        self._draw_obstacles(frame, obstacles)
        self._draw_detections(frame, detections)
        self._draw_robots(frame, fleet.robots)
        self._draw_tracks(frame, tracks)
        marker_count = sum(1 for track in tracks if track.active)
        self._draw_hud(frame, fps, len(fleet.robots), marker_count, len(obstacles))
        if show_hint:
            self._draw_hint(frame)
        return frame

    def _draw_robots(self, frame, robots):
        for robot in robots:
            self._draw_goal(frame, robot)
        for robot in robots:
            self._draw_trail(frame, robot)
        for robot in robots:
            self._draw_robot(frame, robot)

    def _draw_table(self, frame):
        points = np.round(self.table_map.corners_px).astype(np.int32)
        cv2.polylines(frame, [points], True, DARK, 4, cv2.LINE_AA)
        cv2.polylines(frame, [points], True, TABLE_LINE, 2, cv2.LINE_AA)
        for x, y in points:
            cv2.circle(frame, (int(x), int(y)), 7, DARK, -1, cv2.LINE_AA)
            cv2.circle(frame, (int(x), int(y)), 4, ACCENT, -1, cv2.LINE_AA)
        label = (
            f"TABLE  {self.table_map.width_m:.1f} x {self.table_map.depth_m:.1f} m"
        )
        _pill(frame, label, int(points[0][0]), int(points[0][1]) - 30, scale=0.44)

    def _draw_obstacles(self, frame, obstacles):
        if not obstacles:
            return
        overlay = frame.copy()
        outlines = []
        for obstacle in obstacles:
            polygon = self.table_map.floor_circle_to_image(
                (obstacle.x, obstacle.y), obstacle.radius, segments=28
            )
            cv2.fillPoly(overlay, [polygon], OBSTACLE_FILL, cv2.LINE_AA)
            outlines.append(polygon)
        frame[:] = cv2.addWeighted(overlay, 0.30, frame, 0.70, 0.0)
        for polygon in outlines:
            cv2.polylines(frame, [polygon], True, DARK, 4, cv2.LINE_AA)
            cv2.polylines(frame, [polygon], True, OBSTACLE_LINE, 2, cv2.LINE_AA)

    def _draw_detections(self, frame, detections):
        height, width = frame.shape[:2]
        for detection in detections:
            x1, y1, x2, y2 = (int(round(value)) for value in detection.bbox)
            x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width - 1))
            y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height - 1))
            if x2 <= x1 or y2 <= y1:
                continue
            cv2.rectangle(frame, (x1, y1), (x2, y2), DARK, 3, cv2.LINE_AA)
            cv2.rectangle(frame, (x1, y1), (x2, y2), DETECTION_LINE, 1, cv2.LINE_AA)
            label = f"{detection.class_name} {detection.confidence:.2f}"
            _pill(frame, label, x1, y1 - 27, scale=0.43, alpha=0.86)

    def _draw_tracks(self, frame, tracks):
        height, width = frame.shape[:2]
        for track in tracks:
            if not track.active:
                continue
            x1, y1, x2, y2 = (int(round(value)) for value in track.bbox)
            x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width - 1))
            y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height - 1))
            if x2 <= x1 or y2 <= y1:
                continue
            color = TRACK_COLORS.get(track.class_name, ACCENT)
            cv2.rectangle(frame, (x1, y1), (x2, y2), DARK, 4, cv2.LINE_AA)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            label = f"#{track.track_id} {track.class_name} {track.confidence:.2f}"
            _pill(frame, label, x1, y1 - 27, scale=0.43, text_color=color, alpha=0.88)

    def _draw_goal(self, frame, robot):
        if robot.goal is None:
            return
        gx, gy = self.table_map.floor_to_image(robot.goal)
        center = (int(round(gx)), int(round(gy)))
        cv2.circle(frame, center, GOAL_RADIUS, DARK, 4, cv2.LINE_AA)
        cv2.circle(frame, center, GOAL_RADIUS, robot.color, 2, cv2.LINE_AA)
        cv2.circle(frame, center, 3, DARK, -1, cv2.LINE_AA)
        cv2.circle(frame, center, 2, robot.color, -1, cv2.LINE_AA)

    def _trail_points(self, robot):
        remaining = [point for point in robot.path[robot.path_index:]]
        if not remaining:
            return []
        points = [(robot.x, robot.y)] + remaining
        clipped = [points[0]]
        budget = config.TRAIL_LENGTH_M
        for start, end in zip(points, points[1:]):
            length = math.hypot(end[0] - start[0], end[1] - start[1])
            if length <= 1e-9:
                continue
            if length <= budget:
                clipped.append(end)
                budget -= length
            else:
                ratio = budget / length
                clipped.append(
                    (
                        start[0] + (end[0] - start[0]) * ratio,
                        start[1] + (end[1] - start[1]) * ratio,
                    )
                )
                break
            if budget <= 1e-9:
                break
        return clipped

    def _draw_trail(self, frame, robot):
        points = self._trail_points(robot)
        if len(points) < 2:
            return
        pixels = np.array(
            [
                np.round(self.table_map.floor_to_image(point)).astype(np.int32)
                for point in points
            ],
            dtype=np.int32,
        )
        cv2.polylines(frame, [pixels], False, DARK, 6, cv2.LINE_AA)
        cv2.polylines(frame, [pixels], False, robot.color, 3, cv2.LINE_AA)

    def _draw_robot(self, frame, robot):
        body = self.table_map.floor_circle_to_image(
            (robot.x, robot.y), robot.radius, segments=32
        )
        cv2.fillPoly(frame, [body], robot.color, cv2.LINE_AA)
        cv2.polylines(frame, [body], True, DARK, 3, cv2.LINE_AA)

        cx, cy = self.table_map.floor_to_image((robot.x, robot.y))
        front_floor = (
            robot.x + robot.radius * 0.78 * math.cos(robot.heading),
            robot.y + robot.radius * 0.78 * math.sin(robot.heading),
        )
        fx, fy = self.table_map.floor_to_image(front_floor)
        center = (int(round(cx)), int(round(cy)))
        front = (int(round(fx)), int(round(fy)))
        cv2.line(frame, center, front, DARK, 5, cv2.LINE_AA)
        cv2.line(frame, center, front, TEXT, 2, cv2.LINE_AA)
        cv2.circle(frame, center, 4, DARK, -1, cv2.LINE_AA)
        cv2.circle(frame, center, 2, TEXT, -1, cv2.LINE_AA)

        if robot.waiting:
            radius_px = int(
                np.mean(np.linalg.norm(body - np.array([cx, cy]), axis=1))
            )
            self._draw_wait_badge(frame, center[0], center[1] - radius_px - 17, robot.color)

    @staticmethod
    def _draw_wait_badge(frame, cx, cy, color):
        _rounded_rect(frame, cx - 13, cy - 10, cx + 13, cy + 10, 6, HUD_BG, 0.88)
        cv2.rectangle(frame, (cx - 5, cy - 5), (cx - 2, cy + 5), color, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (cx + 2, cy - 5), (cx + 5, cy + 5), color, -1, cv2.LINE_AA)

    def _draw_hud(self, frame, fps, robot_count, marker_count, obstacle_count):
        title = "VisionFleet"
        stats = (
            f"FPS {fps:4.1f}   |   Robots {robot_count}   |   "
            f"Markers {marker_count}   |   Obstacles {obstacle_count}"
        )
        title_font = cv2.FONT_HERSHEY_DUPLEX
        stats_font = cv2.FONT_HERSHEY_SIMPLEX
        title_width = cv2.getTextSize(title, title_font, 0.78, 2)[0][0]
        stats_width = cv2.getTextSize(stats, stats_font, 0.55, 1)[0][0]
        panel_width = max(title_width + 40, stats_width) + 66
        _rounded_rect(frame, 20, 18, 20 + panel_width, 100, 14, HUD_BG, 0.80)
        cv2.circle(frame, (42, 47), 5, ACCENT, -1, cv2.LINE_AA)
        cv2.putText(frame, title, (56, 54), title_font, 0.78, TEXT, 2, cv2.LINE_AA)
        cv2.putText(frame, stats, (38, 84), stats_font, 0.55, MUTED, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_hint(frame):
        _pill(frame, "Q / ESC: quit", 20, frame.shape[0] - 42, scale=0.45, alpha=0.72)
