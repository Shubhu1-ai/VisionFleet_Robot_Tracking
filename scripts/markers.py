"""Procedural robot-marker sprites and compositing on top-down scenes."""

import math
from dataclasses import dataclass

import cv2
import numpy as np

import config

CLASSES = config.MARKER_CLASSES
MARKER_COLORS = config.MARKER_COLORS
SPRITE_SIZE = 512

DARK = (32, 28, 26)
LIGHT = (246, 243, 238)
HUB = (86, 82, 78)


def _lighten(color, amount):
    return tuple(min(255, int(channel + amount)) for channel in color)


class _Canvas:
    """Draws one sprite at 2x size; color and alpha mask stay in step."""

    def __init__(self, supersample=2):
        self.ss = supersample
        self.size = SPRITE_SIZE * supersample
        self.half = self.size / 2.0
        self.color = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        self.mask = np.zeros((self.size, self.size), dtype=np.uint8)

    def _point(self, point):
        x = int(round(self.half + point[0] * self.ss))
        y = int(round(self.half + point[1] * self.ss))
        return x, y

    def _scaled(self, radius):
        return max(1, int(round(radius * self.ss)))

    def circle(self, center, radius, color, thickness=-1):
        center = self._point(center)
        radius = self._scaled(radius)
        thickness = -1 if thickness < 0 else self._scaled(thickness)
        cv2.circle(self.color, center, radius, color, thickness)
        cv2.circle(self.mask, center, radius, 255, thickness)

    def polygon(self, points, color, round_radius=0.0):
        pixels = np.array([self._point(point) for point in points], dtype=np.int32)
        cv2.fillPoly(self.color, [pixels], color)
        cv2.fillPoly(self.mask, [pixels], 255)
        if round_radius > 0:
            for point in points:
                self.circle(point, round_radius, color)

    def rounded_rect(self, center, half_w, half_h, radius, color):
        cx, cy = center
        radius = min(radius, half_w, half_h)
        points = []
        corners = (
            (cx + half_w - radius, cy - half_h + radius, -90.0, 0.0),
            (cx + half_w - radius, cy + half_h - radius, 0.0, 90.0),
            (cx - half_w + radius, cy + half_h - radius, 90.0, 180.0),
            (cx - half_w + radius, cy - half_h + radius, 180.0, 270.0),
        )
        for x, y, start, end in corners:
            for step in range(7):
                angle = math.radians(start + (end - start) * step / 6.0)
                points.append((x + radius * math.cos(angle), y + radius * math.sin(angle)))
        self.polygon(points, color)

    def finish(self):
        color = cv2.resize(self.color, (SPRITE_SIZE, SPRITE_SIZE), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(self.mask, (SPRITE_SIZE, SPRITE_SIZE), interpolation=cv2.INTER_AREA)
        return np.dstack([color, alpha])


def _build_round_bot():
    base = MARKER_COLORS["round_bot"]
    light = _lighten(base, 52)
    canvas = _Canvas()
    for side in (-1, 1):
        canvas.rounded_rect((-12, 168 * side), 58, 20, 16, DARK)
        canvas.circle((-12, 168 * side), 8, HUB)
    canvas.circle((0, 0), 186, DARK)
    canvas.circle((0, 0), 170, base)
    canvas.circle((0, 0), 118, light, thickness=14)
    canvas.polygon(((4, -50), (128, 0), (4, 50), (40, 0)), LIGHT)
    canvas.circle((-84, 0), 30, DARK)
    canvas.circle((-84, 0), 13, LIGHT)
    return canvas.finish()


def _build_square_bot():
    base = MARKER_COLORS["square_bot"]
    canvas = _Canvas()
    for side in (-1, 1):
        canvas.rounded_rect((-10, 172 * side), 60, 20, 16, DARK)
        canvas.circle((-10, 172 * side), 8, HUB)
    canvas.rounded_rect((0, 0), 180, 180, 54, DARK)
    canvas.rounded_rect((0, 0), 162, 162, 40, base)
    canvas.polygon(((-70, -48), (48, 0), (-70, 48), (-34, 0)), LIGHT)
    canvas.rounded_rect((122, 0), 11, 76, 8, LIGHT)
    canvas.circle((-118, -64), 12, LIGHT)
    canvas.circle((-118, 64), 12, LIGHT)
    return canvas.finish()


def _build_tri_bot():
    base = MARKER_COLORS["tri_bot"]
    light = _lighten(base, 50)
    canvas = _Canvas()
    for side in (-1, 1):
        canvas.rounded_rect((-34, 112 * side), 50, 18, 14, DARK)
        canvas.circle((-34, 112 * side), 8, HUB)
    centroid = (-25.33, 0.0)
    triangle = ((176.0, 0.0), (-126.0, -136.0), (-126.0, 136.0))

    def scale(factor):
        return tuple(
            (centroid[0] + (x - centroid[0]) * factor, centroid[1] + (y - centroid[1]) * factor)
            for x, y in triangle
        )

    canvas.polygon(scale(1.15), DARK, round_radius=40)
    canvas.polygon(triangle, base, round_radius=28)
    canvas.polygon(scale(0.72), light, round_radius=18)
    canvas.polygon(scale(0.60), base, round_radius=12)
    canvas.polygon(((8, -34), (88, 0), (8, 34), (36, 0)), LIGHT)
    canvas.circle((-64, 0), 20, DARK)
    canvas.circle((-64, 0), 9, LIGHT)
    return canvas.finish()


_BUILDERS = (_build_round_bot, _build_square_bot, _build_tri_bot)
_SPRITES = None


def make_sprite(class_index):
    """Return the cached RGBA sprite for one marker class."""
    global _SPRITES
    if _SPRITES is None:
        _SPRITES = tuple(builder() for builder in _BUILDERS)
    return _SPRITES[class_index]


@dataclass(frozen=True)
class SceneLight:
    brightness: float = 1.0
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    shadow_dx: float = 0.06
    shadow_dy: float = 0.08
    shadow_alpha: float = 0.40
    shadow_blur: float = 0.055


def render_marker(class_index, center, size_px, direction_deg):
    """Return premultiplied BGR, alpha, and top-left corner of one rotated marker."""
    sprite = make_sprite(class_index).astype(np.float32)
    side = int(math.ceil(size_px * 1.08))
    if side % 2 == 0:
        side += 1
    resized = cv2.resize(sprite, (int(round(size_px)), int(round(size_px))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((side, side, 4), dtype=np.float32)
    dx = (side - resized.shape[1]) // 2
    dy = (side - resized.shape[0]) // 2
    canvas[dy:dy + resized.shape[0], dx:dx + resized.shape[1]] = resized
    matrix = cv2.getRotationMatrix2D((side / 2.0, side / 2.0), -direction_deg, 1.0)
    warped = cv2.warpAffine(
        canvas, matrix, (side, side), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0)
    )
    alpha = np.clip(warped[:, :, 3] / 255.0, 0.0, 1.0)
    rgb = np.clip(warped[:, :, :3], 0.0, 255.0)
    origin = (int(round(center[0] - side / 2.0)), int(round(center[1] - side / 2.0)))
    return rgb, alpha, origin


def add_marker(image, class_index, center, size_px, direction_deg, light=None):
    """Draw one marker and its soft shadow onto a float or uint8 BGR image in place.

    Returns the clipped pixel box (x1, y1, x2, y2), or None when it is off frame.
    """
    light = light or SceneLight()
    rgb, alpha, (x0, y0) = render_marker(class_index, center, size_px, direction_deg)
    side = alpha.shape[0]
    pad = int(
        math.ceil(light.shadow_blur * size_px * 3.0 + max(abs(light.shadow_dx), abs(light.shadow_dy)) * size_px)
    ) + 2
    layer_size = side + 2 * pad
    height, width = image.shape[:2]
    rx1, ry1 = max(0, x0 - pad), max(0, y0 - pad)
    rx2, ry2 = min(width, x0 + side + pad), min(height, y0 + side + pad)
    if rx2 <= rx1 or ry2 <= ry1:
        return None

    layer_rgb = np.zeros((layer_size, layer_size, 3), dtype=np.float32)
    layer_alpha = np.zeros((layer_size, layer_size), dtype=np.float32)
    layer_rgb[pad:pad + side, pad:pad + side] = rgb
    layer_alpha[pad:pad + side, pad:pad + side] = alpha

    shadow = np.zeros((layer_size, layer_size), dtype=np.float32)
    shadow[pad:pad + side, pad:pad + side] = alpha
    shift = np.float32([[1.0, 0.0, light.shadow_dx * size_px], [0.0, 1.0, light.shadow_dy * size_px]])
    shadow = cv2.warpAffine(shadow, shift, (layer_size, layer_size), flags=cv2.INTER_LINEAR)
    shadow = cv2.GaussianBlur(shadow, (0, 0), max(0.1, light.shadow_blur * size_px))
    shadow = np.clip(shadow * light.shadow_alpha, 0.0, 1.0)[:, :, None]

    lx1, ly1 = rx1 - (x0 - pad), ry1 - (y0 - pad)
    lx2, ly2 = lx1 + (rx2 - rx1), ly1 + (ry2 - ry1)
    shadow = shadow[ly1:ly2, lx1:lx2]
    a = layer_alpha[ly1:ly2, lx1:lx2, None]
    tint = np.asarray(light.tint, dtype=np.float32)
    color = layer_rgb[ly1:ly2, lx1:lx2] * tint * light.brightness

    region = image[ry1:ry2, rx1:rx2].astype(np.float32)
    region = region * (1.0 - shadow * 0.9)
    region = region * (1.0 - a) + np.clip(color, 0.0, 255.0)
    image[ry1:ry2, rx1:rx2] = np.clip(region, 0.0, 255.0).astype(image.dtype)

    rows, cols = np.nonzero(alpha > 0.35)
    if len(cols) == 0:
        return None
    bx1 = max(0, x0 + int(cols.min()))
    by1 = max(0, y0 + int(rows.min()))
    bx2 = min(width, x0 + int(cols.max()) + 1)
    by2 = min(height, y0 + int(rows.max()) + 1)
    if bx2 - bx1 < 8 or by2 - by1 < 8:
        return None
    return bx1, by1, bx2, by2
