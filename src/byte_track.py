"""ByteTrack-style tracker for robot markers (NumPy only)."""

import numpy as np

import config

_STD_POSITION = 1.0 / 20.0
_STD_VELOCITY = 1.0 / 160.0
_TRANSITION = np.eye(8, dtype=np.float32)
_TRANSITION[:4, 4:] = np.eye(4, dtype=np.float32)
_OBSERVATION = np.eye(4, 8, dtype=np.float32)


def _state_std(height, position, aspect, velocity):
    return np.array(
        [
            position * height,
            position * height,
            aspect,
            position * height,
            velocity * height,
            velocity * height,
            1e-5,
            velocity * height,
        ],
        dtype=np.float32,
    )


def _to_center(bbox):
    x1, y1, x2, y2 = (float(value) for value in bbox)
    width = max(x2 - x1, 1.0)
    height = max(y2 - y1, 1.0)
    return x1 + width / 2.0, y1 + height / 2.0, width, height


def iou_matrix(boxes_a, boxes_b):
    """IoU between two lists of (x1, y1, x2, y2) boxes."""
    if not len(boxes_a) or not len(boxes_b):
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    intersection = np.clip(x2 - x1, 0.0, None) * np.clip(y2 - y1, 0.0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - intersection
    return np.where(union > 0.0, intersection / np.maximum(union, 1e-9), 0.0).astype(np.float32)


class KalmanBoxFilter:
    """Constant-velocity Kalman filter on (cx, cy, aspect, height)."""

    def __init__(self, bbox):
        cx, cy, width, height = _to_center(bbox)
        self.mean = np.array([cx, cy, width / height, height, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        std = _state_std(height, 2.0 * _STD_POSITION, 1e-2, 10.0 * _STD_VELOCITY)
        self.covariance = np.diag(std ** 2)

    @property
    def bbox(self):
        cx, cy, aspect, height = (float(value) for value in self.mean[:4])
        width = aspect * height
        return (cx - width / 2.0, cy - height / 2.0, cx + width / 2.0, cy + height / 2.0)

    def predict(self):
        height = float(self.mean[3])
        std = _state_std(height, _STD_POSITION, 1e-2, _STD_VELOCITY)
        self.mean = _TRANSITION @ self.mean
        self.covariance = _TRANSITION @ self.covariance @ _TRANSITION.T + np.diag(std ** 2)

    def update(self, bbox):
        cx, cy, width, height = _to_center(bbox)
        measurement = np.array([cx, cy, width / height, height], dtype=np.float32)
        std = np.array(
            [_STD_POSITION * height, _STD_POSITION * height, 1e-1, _STD_POSITION * height],
            dtype=np.float32,
        )
        observation = _OBSERVATION
        innovation_cov = observation @ self.covariance @ observation.T + np.diag(std ** 2)
        gain = self.covariance @ observation.T @ np.linalg.inv(innovation_cov)
        residual = measurement - observation @ self.mean
        self.mean = self.mean + gain @ residual
        self.covariance = (np.eye(8, dtype=np.float32) - gain @ observation) @ self.covariance


class Track:
    """One tracked marker with a stable ID and a filtered box."""

    def __init__(self, track_id, detection):
        self.track_id = track_id
        self.class_name = detection.class_name
        self.confidence = float(detection.confidence)
        self.bbox = tuple(float(value) for value in detection.bbox)
        self.active = True
        self.hits = 1
        self.misses = 0
        self._filter = KalmanBoxFilter(self.bbox)
        self._predicted = self.bbox

    def predict(self):
        self._filter.predict()
        self._predicted = self._filter.bbox

    def update(self, detection, keep_class=False):
        self._filter.update(detection.bbox)
        self.bbox = self._filter.bbox
        self._predicted = self.bbox
        self.confidence = float(detection.confidence)
        if not keep_class:
            self.class_name = detection.class_name
        self.active = True
        self.hits += 1
        self.misses = 0

    def mark_lost(self):
        self.active = False
        self.misses += 1


class ByteTracker:
    """Two-stage IoU tracker: high-score detections first, then low-score ones."""

    def __init__(
        self,
        high_threshold=config.TRACK_HIGH_THRESHOLD,
        low_threshold=config.TRACK_LOW_THRESHOLD,
        iou_threshold=config.TRACK_IOU_THRESHOLD,
        second_iou_threshold=config.TRACK_SECOND_IOU_THRESHOLD,
        buffer_frames=config.TRACK_BUFFER_FRAMES,
    ):
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.iou_threshold = iou_threshold
        self.second_iou_threshold = second_iou_threshold
        self.buffer_frames = buffer_frames
        self._tracks = []
        self._next_id = 1

    @staticmethod
    def _match(iou, threshold):
        pairs = []
        rows, cols = np.nonzero(iou >= threshold)
        for row, col in zip(rows.tolist(), cols.tolist()):
            pairs.append((float(iou[row, col]), row, col))
        pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
        matched = {}
        used_cols = set()
        for _score, row, col in pairs:
            if row in matched or col in used_cols:
                continue
            matched[row] = col
            used_cols.add(col)
        return matched

    def update(self, detections):
        detections = list(detections)
        high = [det for det in detections if det.confidence >= self.high_threshold]
        low = [det for det in detections if self.low_threshold <= det.confidence < self.high_threshold]

        for track in self._tracks:
            track.predict()

        matched_tracks = set()
        matched_high = set()
        if self._tracks and high:
            iou = iou_matrix([track._predicted for track in self._tracks], [det.bbox for det in high])
            for track_index, det_index in self._match(iou, self.iou_threshold).items():
                self._tracks[track_index].update(high[det_index])
                matched_tracks.add(track_index)
                matched_high.add(det_index)

        open_tracks = [
            index for index, track in enumerate(self._tracks)
            if index not in matched_tracks and track.active
        ]
        if open_tracks and low:
            iou = iou_matrix([self._tracks[index]._predicted for index in open_tracks], [det.bbox for det in low])
            for row, det_index in self._match(iou, self.second_iou_threshold).items():
                track_index = open_tracks[row]
                self._tracks[track_index].update(low[det_index], keep_class=True)
                matched_tracks.add(track_index)

        for index, track in enumerate(self._tracks):
            if index not in matched_tracks:
                track.mark_lost()

        for det_index, detection in enumerate(high):
            if det_index in matched_high:
                continue
            self._tracks.append(Track(self._next_id, detection))
            self._next_id += 1

        self._tracks = [track for track in self._tracks if track.misses <= self.buffer_frames]
        return sorted(self._tracks, key=lambda track: track.track_id)
