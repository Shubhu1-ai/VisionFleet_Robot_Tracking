"""Build the VisionFleet robot-marker dataset.

Half of the scenes place markers on the project test clip desk, and half place
them on procedural top-down tabletops. Seeds are fixed per split, and the test
split uses its own seed range.
"""

import math
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from scripts import common
from scripts.markers import CLASSES, MARKER_COLORS, SceneLight, add_marker

IMAGE_WIDTH = 960
IMAGE_HEIGHT = 540
SPLITS = (("train", 200, 10000), ("val", 40, 20000), ("test", 40, 30000))
LABEL_SEED = 4242
COUNT_PATTERN = (3, 2, 4, 3, 3, 4, 2)
CLIP_CENTER = (640.0, 360.0)
CLIP_TABLE = ((140.0, 200.0), (1140.0, 200.0), (1140.0, 700.0), (140.0, 700.0))
# Laptop and notebook boxes in test-clip pixels. Markers prefer the open desk.
CLIP_BUSY = ((440.0, 0.0, 900.0, 340.0), (475.0, 362.0, 860.0, 636.0))

# BGR surface colors and styles.
SURFACES = (
    ((128, 156, 190), "wood"),
    ((168, 190, 212), "wood"),
    ((96, 92, 88), "wood"),
    ((128, 128, 128), "mat"),
    ((56, 60, 64), "mat"),
    ((208, 212, 210), "plain"),
    ((78, 118, 70), "mat"),
    ((152, 98, 56), "mat"),
)
PAPER_COLORS = ((236, 234, 228), (222, 228, 238), (206, 230, 240), (214, 222, 198))
NOTEBOOK_COLORS = ((92, 76, 58), (72, 64, 60), (86, 60, 46), (60, 78, 96))
COASTER_COLORS = ((120, 116, 112), (152, 148, 136), (98, 104, 116), (64, 70, 74))
PEN_COLORS = ((70, 50, 40), (80, 60, 50), (52, 52, 86), (48, 48, 48))


def _local_rng(rng):
    return np.random.default_rng(rng.randrange(1 << 30))


def _load_clip_frame():
    clip = common.ROOT / "assets" / "test_clip.mp4"
    capture = cv2.VideoCapture(str(clip))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Cannot read a frame from {clip}")
    return frame


def _transform_points(matrix, points):
    array = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.transform(array, matrix).reshape(-1, 2)


def _shrink_polygon(points, factor):
    center = points.mean(axis=0)
    return center + (points - center) * factor


def _inside(polygon, point):
    contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0


def _clip_scene(clip_frame, rng):
    """Warp the test clip to dataset size. Returns image, table polygon, busy polygons."""
    angle = rng.uniform(-3.0, 3.0)
    zoom = rng.uniform(1.15, 1.24)
    scale = zoom * IMAGE_WIDTH / clip_frame.shape[1]
    matrix = cv2.getRotationMatrix2D(CLIP_CENTER, angle, scale)
    matrix[:, 2] += (
        IMAGE_WIDTH / 2.0 + rng.uniform(-16.0, 16.0) - CLIP_CENTER[0],
        IMAGE_HEIGHT / 2.0 + rng.uniform(-9.0, 9.0) - CLIP_CENTER[1],
    )
    warped = cv2.warpAffine(
        clip_frame,
        matrix,
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    table = _transform_points(matrix, CLIP_TABLE)
    busy = []
    for x1, y1, x2, y2 in CLIP_BUSY:
        corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        busy.append(_shrink_polygon(_transform_points(matrix, corners), 0.93))
    return warped.astype(np.float32), table, busy


def _rect_mask(side, half_w, half_h, corner, center_x=0.0, center_y=0.0):
    mask = np.zeros((side, side), dtype=np.float32)
    middle = side // 2
    cx, cy = middle + center_x, middle + center_y
    x1, y1 = int(round(cx - half_w)), int(round(cy - half_h))
    x2, y2 = int(round(cx + half_w)), int(round(cy + half_h))
    radius = int(round(min(corner, half_w, half_h)))
    if radius > 0:
        cv2.rectangle(mask, (x1 + radius, y1), (x2 - radius, y2), 1.0, -1)
        cv2.rectangle(mask, (x1, y1 + radius), (x2, y2 - radius), 1.0, -1)
        for px, py in (
            (x1 + radius, y1 + radius),
            (x2 - radius, y1 + radius),
            (x1 + radius, y2 - radius),
            (x2 - radius, y2 - radius),
        ):
            cv2.circle(mask, (px, py), radius, 1.0, -1, cv2.LINE_AA)
    else:
        cv2.rectangle(mask, (x1, y1), (x2, y2), 1.0, -1)
    return mask


def _circle_mask(side, radius):
    mask = np.zeros((side, side), dtype=np.float32)
    cv2.circle(mask, (side // 2, side // 2), int(round(radius)), 1.0, -1, cv2.LINE_AA)
    return mask


def _lines_mask(side, half_w, half_h, rng):
    mask = np.zeros((side, side), dtype=np.float32)
    middle = side // 2
    spacing = rng.uniform(14.0, 20.0)
    y = middle - half_h + spacing + 4.0
    while y < middle + half_h - 8.0:
        cv2.line(
            mask,
            (int(middle - half_w + 12), int(y)),
            (int(middle + half_w - 12), int(y)),
            1.0,
            2,
            cv2.LINE_AA,
        )
        y += spacing
    return mask


def _apply_layer(image, x0, y0, alpha, color):
    height, width = image.shape[:2]
    side = alpha.shape[0]
    ix1, iy1 = max(0, x0), max(0, y0)
    ix2, iy2 = min(width, x0 + side), min(height, y0 + side)
    if ix2 <= ix1 or iy2 <= iy1:
        return
    a = alpha[iy1 - y0:iy2 - y0, ix1 - x0:ix2 - x0, None]
    region = image[iy1:iy2, ix1:ix2]
    if color is None:
        region *= 1.0 - a
    else:
        region[:] = region * (1.0 - a) + np.asarray(color, dtype=np.float32) * a


def _stamp(image, mask, center, angle_deg, color=None, offset=(0.0, 0.0), blur=0.0, strength=1.0):
    side = mask.shape[0]
    matrix = cv2.getRotationMatrix2D((side / 2.0, side / 2.0), angle_deg, 1.0)
    layer = cv2.warpAffine(mask, matrix, (side, side), flags=cv2.INTER_LINEAR, borderValue=0.0)
    if offset != (0.0, 0.0):
        move = np.float32([[1.0, 0.0, offset[0]], [0.0, 1.0, offset[1]]])
        layer = cv2.warpAffine(layer, move, (side, side), flags=cv2.INTER_LINEAR, borderValue=0.0)
    if blur > 0.0:
        layer = cv2.GaussianBlur(layer, (0, 0), blur)
    layer = np.clip(layer * strength, 0.0, 1.0)
    x0 = int(round(center[0] - side / 2.0))
    y0 = int(round(center[1] - side / 2.0))
    _apply_layer(image, x0, y0, layer, color)


def _wood_surface(rng, base):
    image = np.empty((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.float32)
    image[:] = base
    horizontal = rng.random() < 0.65
    length = IMAGE_WIDTH if horizontal else IMAGE_HEIGHT
    coords = np.arange(length, dtype=np.float32)
    grain = np.zeros(length, dtype=np.float32)
    for _ in range(rng.randint(3, 5)):
        grain += np.sin(coords * rng.uniform(0.02, 0.11) + rng.uniform(0.0, 6.28)) * rng.uniform(3.0, 8.0)
    blotch = cv2.resize(
        _local_rng(rng).normal(0.0, 1.0, (10, 10)).astype(np.float32),
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        interpolation=cv2.INTER_CUBIC,
    ) * 11.0
    image += (grain[None, :, None] if horizontal else grain[:, None, None]) + blotch[:, :, None]
    span = IMAGE_HEIGHT if horizontal else IMAGE_WIDTH
    step = rng.uniform(130.0, 230.0)
    seam = rng.uniform(20.0, step)
    while seam < span:
        index = int(seam)
        if horizontal:
            image[max(0, index - 1):index + 1, :, :] *= 0.82
            image[min(IMAGE_HEIGHT, index + 1):min(IMAGE_HEIGHT, index + 3), :, :] *= 1.05
        else:
            image[:, max(0, index - 1):index + 1, :] *= 0.82
            image[:, min(IMAGE_WIDTH, index + 1):min(IMAGE_WIDTH, index + 3), :] *= 1.05
        seam += step * rng.uniform(0.85, 1.2)
    return image


def _mat_surface(rng, base):
    image = np.empty((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.float32)
    image[:] = base
    spacing = rng.uniform(32.0, 50.0)
    line = np.clip(np.array(base, dtype=np.float32) + 32.0, 0.0, 255.0)
    for x in np.arange(spacing / 2.0, IMAGE_WIDTH, spacing):
        xi = int(x)
        image[:, xi:xi + 1, :] = image[:, xi:xi + 1, :] * 0.5 + line * 0.5
    for y in np.arange(spacing / 2.0, IMAGE_HEIGHT, spacing):
        yi = int(y)
        image[yi:yi + 1, :, :] = image[yi:yi + 1, :, :] * 0.5 + line * 0.5
    return image


def _add_prop(image, rng, shadow_vec):
    kind = rng.choices(("paper", "notebook", "coaster", "pen"), weights=(5, 3, 3, 2))[0]
    center = (rng.uniform(60.0, IMAGE_WIDTH - 60.0), rng.uniform(50.0, IMAGE_HEIGHT - 50.0))
    angle = rng.uniform(-180.0, 180.0) if kind == "pen" else rng.uniform(-35.0, 35.0)
    if kind == "coaster":
        radius = rng.uniform(26.0, 46.0)
        side = int(math.ceil(2.0 * radius)) + 55
        disc = _circle_mask(side, radius)
        color = COASTER_COLORS[rng.randrange(len(COASTER_COLORS))]
        _stamp(image, disc, center, 0.0, None, (shadow_vec[0] * 0.8, shadow_vec[1] * 0.8), 4.0, 0.30)
        _stamp(image, disc, center, 0.0, color)
        ring = np.clip(_circle_mask(side, radius * 0.78) - _circle_mask(side, radius * 0.78 - 4.0), 0.0, 1.0)
        _stamp(image, ring, center, 0.0, tuple(channel + 32 for channel in color), strength=0.7)
        inner = _circle_mask(side, radius * 0.70)
        _stamp(image, inner, center, 0.0, tuple(channel * 0.86 for channel in color))
        return
    if kind == "pen":
        half_w = rng.uniform(46.0, 78.0)
        half_h = rng.uniform(4.0, 6.5)
        side = int(math.ceil(2.0 * math.hypot(half_w, half_h))) + 42
        body = _rect_mask(side, half_w, half_h, corner=half_h)
        color = PEN_COLORS[rng.randrange(len(PEN_COLORS))]
        _stamp(image, body, center, angle, None, (shadow_vec[0] * 0.5, shadow_vec[1] * 0.5), 2.5, 0.30)
        _stamp(image, body, center, angle, color)
        tip = _rect_mask(side, half_w * 0.2, half_h * 0.9, corner=half_h * 0.5, center_x=half_w * 0.72)
        _stamp(image, tip, center, angle, (196, 200, 204))
        return
    if kind == "paper":
        half_w = rng.uniform(70.0, 118.0)
        half_h = rng.uniform(50.0, 88.0)
        side = int(math.ceil(2.0 * math.hypot(half_w, half_h))) + 62
        sheet = _rect_mask(side, half_w, half_h, corner=3.0)
        color = PAPER_COLORS[rng.randrange(len(PAPER_COLORS))]
        _stamp(image, sheet, center, angle, None, shadow_vec, 5.0, 0.32)
        _stamp(image, sheet, center, angle, color)
        if rng.random() < 0.6:
            lines = _lines_mask(side, half_w, half_h, rng) * sheet
            _stamp(image, lines, center, angle, (128, 136, 146), strength=0.65)
        inner = _rect_mask(side, half_w - 4.0, half_h - 4.0, corner=2.0)
        edge = np.clip(sheet - inner, 0.0, 1.0)
        _stamp(image, edge, center, angle, (64, 64, 64), strength=0.35)
        return
    half_w = rng.uniform(58.0, 88.0)
    half_h = rng.uniform(82.0, 118.0)
    side = int(math.ceil(2.0 * math.hypot(half_w, half_h))) + 62
    cover = _rect_mask(side, half_w, half_h, corner=rng.uniform(6.0, 14.0))
    color = NOTEBOOK_COLORS[rng.randrange(len(NOTEBOOK_COLORS))]
    _stamp(image, cover, center, angle, None, shadow_vec, 5.5, 0.34)
    _stamp(image, cover, center, angle, color)
    spine = _rect_mask(side, 5.0, half_h - 8.0, corner=3.0, center_x=-half_w + 12.0) * cover
    _stamp(image, spine, center, angle, (150, 150, 150), strength=0.35)
    band = _rect_mask(side, half_w - 6.0, 4.0, corner=2.0, center_y=half_h * rng.uniform(0.35, 0.7)) * cover
    _stamp(image, band, center, angle, (180, 180, 180), strength=0.30)


def _synthetic_table(rng, light_angle):
    base, style = SURFACES[rng.randrange(len(SURFACES))]
    if style == "wood":
        image = _wood_surface(rng, base)
    elif style == "mat":
        image = _mat_surface(rng, base)
    else:
        image = np.empty((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.float32)
        image[:] = base
    shadow_vec = (-math.cos(light_angle) * 7.0, -math.sin(light_angle) * 7.0)
    for _ in range(rng.randint(1, 3)):
        _add_prop(image, rng, shadow_vec)
    return image


def _far_enough(center, size_px, placed):
    return all(
        math.hypot(center[0] - other[0], center[1] - other[1]) >= 0.47 * (size_px + other_size)
        for other, other_size in placed
    )


def _sample_clip_center(rng, size_px, placed, table, busy):
    inset = 0.52 * size_px + 8.0
    x_min = max(inset, float(table[:, 0].min()))
    x_max = min(IMAGE_WIDTH - inset, float(table[:, 0].max()))
    y_min = max(inset, float(table[:, 1].min()))
    y_max = min(IMAGE_HEIGHT - inset, float(table[:, 1].max()))
    contour = table.astype(np.float32).reshape(-1, 1, 2)
    fallback = None
    for _ in range(260):
        center = (rng.uniform(x_min, x_max), rng.uniform(y_min, y_max))
        if cv2.pointPolygonTest(contour, center, True) < inset:
            continue
        if not _far_enough(center, size_px, placed):
            continue
        fallback = center
        if any(_inside(polygon, center) for polygon in busy):
            continue
        return center
    return fallback


def _sample_free_center(rng, size_px, placed):
    margin = 0.5 * size_px + 12.0
    for _ in range(160):
        center = (rng.uniform(margin, IMAGE_WIDTH - margin), rng.uniform(margin, IMAGE_HEIGHT - margin))
        if _far_enough(center, size_px, placed):
            return center
    return None


def _finish_scene(image, rng, light_angle, brightness, tint):
    ys, xs = np.mgrid[0:IMAGE_HEIGHT, 0:IMAGE_WIDTH].astype(np.float32)
    gx = (xs - IMAGE_WIDTH / 2.0) / (IMAGE_WIDTH / 2.0)
    gy = (ys - IMAGE_HEIGHT / 2.0) / (IMAGE_HEIGHT / 2.0)
    strength = rng.uniform(0.05, 0.16)
    gradient = 1.0 + strength * (gx * math.cos(light_angle) + gy * math.sin(light_angle))
    tone = brightness * np.asarray(tint, dtype=np.float32)
    image = image * tone[None, None, :] * gradient[:, :, None]
    vignette = rng.uniform(0.04, 0.24)
    image = image * (1.0 - vignette * np.clip((gx * gx + gy * gy) / 2.0, 0.0, 1.0))[:, :, None]
    image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.25, 0.65))
    noise = _local_rng(rng).normal(0.0, rng.uniform(1.2, 3.5), image.shape).astype(np.float32)
    return np.clip(image + noise, 0.0, 255.0).astype(np.uint8)


def _make_scene(index, clip_frame, rng, class_ids):
    light_angle = rng.uniform(0.0, 2.0 * math.pi)
    if index % 2 == 0:
        image, table, busy = _clip_scene(clip_frame, rng)
    else:
        image = _synthetic_table(rng, light_angle)
        table, busy = None, ()
    brightness = rng.uniform(0.84, 1.12)
    warm = rng.uniform(-0.07, 0.07)
    tint = (1.0 - 0.55 * warm, 1.0, 1.0 + warm)
    shadow_scale = rng.uniform(0.065, 0.11)
    marker_light = SceneLight(
        brightness=rng.uniform(0.93, 1.04),
        tint=(1.0, 1.0, 1.0),
        shadow_dx=-math.cos(light_angle) * shadow_scale,
        shadow_dy=-math.sin(light_angle) * shadow_scale,
        shadow_alpha=rng.uniform(0.32, 0.52),
        shadow_blur=rng.uniform(0.045, 0.072),
    )
    placed = []
    annotations = []
    for class_id in class_ids:
        size_px = rng.uniform(58.0, 100.0)
        if table is not None:
            center = _sample_clip_center(rng, size_px, placed, table, busy)
        else:
            center = _sample_free_center(rng, size_px, placed)
        if center is None:
            continue
        direction = rng.uniform(0.0, 360.0)
        box = add_marker(image, class_id, center, size_px, direction, marker_light)
        if box is None:
            continue
        placed.append((center, size_px))
        annotations.append((class_id, box))
    image = _finish_scene(image, rng, light_angle, brightness, tint)
    return image, annotations


def _label_plan():
    counts = []
    for _, amount, _ in SPLITS:
        for index in range(amount):
            counts.append(COUNT_PATTERN[index % len(COUNT_PATTERN)])
    pool = [index % len(CLASSES) for index in range(sum(counts))]
    random.Random(LABEL_SEED).shuffle(pool)
    plan = []
    cursor = 0
    for count in counts:
        plan.append(pool[cursor:cursor + count])
        cursor += count
    return plan


def _prepare_dirs():
    for split, _, _ in SPLITS:
        for folder in ("images", "labels"):
            target = common.DATA_DIR / folder / split
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True, exist_ok=True)


def _write_label(path, annotations):
    lines = []
    for class_id, (x1, y1, x2, y2) in annotations:
        xc = (x1 + x2) / (2.0 * IMAGE_WIDTH)
        yc = (y1 + y2) / (2.0 * IMAGE_HEIGHT)
        width = (x2 - x1) / IMAGE_WIDTH
        height = (y2 - y1) / IMAGE_HEIGHT
        lines.append(f"{class_id} {xc:.6f} {yc:.6f} {width:.6f} {height:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_dataset_yaml():
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(CLASSES))
    common.DATASET_YAML.write_text(
        "path: data/robot_markers\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        f"{names}\n",
        encoding="utf-8",
    )


def _write_preview():
    samples = [
        (split, index)
        for split, _, _ in SPLITS
        for index in range(4)
    ]
    tile_w, tile_h = 480, 270
    sheet = np.full((tile_h * 3, tile_w * 4, 3), 24, dtype=np.uint8)
    for slot, (split, index) in enumerate(samples):
        name = f"{split}_{index:03d}"
        image = cv2.imread(str(common.DATA_DIR / "images" / split / f"{name}.jpg"))
        label = common.DATA_DIR / "labels" / split / f"{name}.txt"
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            xc, yc, w, h = (float(value) for value in parts[1:5])
            x1 = int((xc - w / 2.0) * IMAGE_WIDTH)
            y1 = int((yc - h / 2.0) * IMAGE_HEIGHT)
            x2 = int((xc + w / 2.0) * IMAGE_WIDTH)
            y2 = int((yc + h / 2.0) * IMAGE_HEIGHT)
            color = MARKER_COLORS[CLASSES[class_id]]
            cv2.rectangle(image, (x1, y1), (x2, y2), (20, 20, 20), 4, cv2.LINE_AA)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            text_y = max(14, y1 - 6)
            cv2.putText(image, CLASSES[class_id], (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 3, cv2.LINE_AA)
            cv2.putText(image, CLASSES[class_id], (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (250, 250, 250), 1, cv2.LINE_AA)
        tile = cv2.resize(image, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        row, col = divmod(slot, 4)
        sheet[row * tile_h:(row + 1) * tile_h, col * tile_w:(col + 1) * tile_w] = tile
    cv2.imwrite(str(common.DATA_DIR / "preview.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def build_dataset():
    clip_frame = _load_clip_frame()
    _prepare_dirs()
    plan = _label_plan()
    cursor = 0
    class_totals = [0] * len(CLASSES)
    stats = {}
    for split, amount, base_seed in SPLITS:
        split_counts = [0] * len(CLASSES)
        for index in range(amount):
            rng = random.Random(base_seed + index)
            image, annotations = _make_scene(index, clip_frame, rng, plan[cursor])
            cursor += 1
            name = f"{split}_{index:03d}"
            cv2.imwrite(
                str(common.DATA_DIR / "images" / split / f"{name}.jpg"),
                image,
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
            _write_label(common.DATA_DIR / "labels" / split / f"{name}.txt", annotations)
            for class_id, _ in annotations:
                split_counts[class_id] += 1
                class_totals[class_id] += 1
        stats[split] = split_counts
    _write_dataset_yaml()
    common.write_resolved_yaml()
    _write_preview()
    return stats, class_totals


def main():
    stats, class_totals = build_dataset()
    print(f"Images: {sum(amount for _, amount, _ in SPLITS)} in {common.DATA_DIR}")
    for split, counts in stats.items():
        print(f"  {split:5s}: {sum(counts)} markers {dict(zip(CLASSES, counts))}")
    print(f"  total: {sum(class_totals)} markers {dict(zip(CLASSES, class_totals))}")


if __name__ == "__main__":
    main()
