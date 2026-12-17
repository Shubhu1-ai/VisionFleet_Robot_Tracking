from dataclasses import dataclass

import pytest

from src.byte_track import ByteTracker, iou_matrix


@dataclass(frozen=True)
class FakeDetection:
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]


def box(cx, cy, size=60.0):
    half = size / 2.0
    return (cx - half, cy - half, cx + half, cy + half)


def active_ids(tracks):
    return [track.track_id for track in tracks if track.active]


def test_iou_matrix_matches_expected_values():
    iou = iou_matrix([(0, 0, 10, 10)], [(5, 0, 15, 10), (0, 0, 10, 10), (20, 20, 30, 30)])

    assert iou.shape == (1, 3)
    assert iou[0, 0] == pytest.approx(50.0 / 150.0, abs=1e-4)
    assert iou[0, 1] == pytest.approx(1.0, abs=1e-4)
    assert iou[0, 2] == pytest.approx(0.0, abs=1e-4)


def test_moving_marker_keeps_one_id_across_frames():
    tracker = ByteTracker()

    for frame in range(20):
        center = (120.0 + 6.0 * frame, 200.0 + 2.0 * frame)
        tracks = tracker.update([FakeDetection("round_bot", 0.9, box(*center))])
        assert active_ids(tracks) == [1]
        assert tracks[0].class_name == "round_bot"

    assert tracks[0].bbox[0] == pytest.approx(center[0] - 30.0, abs=8.0)
    assert tracks[0].hits == 20


def test_two_markers_keep_separate_ids_while_moving():
    tracker = ByteTracker()

    for frame in range(25):
        detections = [
            FakeDetection("round_bot", 0.9, box(200.0, 200.0 + 5.0 * frame)),
            FakeDetection("tri_bot", 0.9, box(400.0, 200.0 + 5.0 * frame)),
        ]
        tracks = tracker.update(detections)
        by_id = {track.track_id: track for track in tracks if track.active}
        assert set(by_id) == {1, 2}
        assert by_id[1].class_name == "round_bot"
        assert by_id[2].class_name == "tri_bot"


def test_lost_track_keeps_its_id_when_detection_returns():
    tracker = ByteTracker(buffer_frames=5)
    first = tracker.update([FakeDetection("square_bot", 0.9, box(300.0, 300.0))])
    assert active_ids(first) == [1]

    for _ in range(3):
        tracks = tracker.update([])
        assert active_ids(tracks) == []
        assert [track.track_id for track in tracks] == [1]
        assert not tracks[0].active

    back = tracker.update([FakeDetection("square_bot", 0.9, box(304.0, 302.0))])
    assert active_ids(back) == [1]
    assert back[0].active

    both = tracker.update(
        [
            FakeDetection("square_bot", 0.9, box(304.0, 302.0)),
            FakeDetection("round_bot", 0.9, box(700.0, 120.0)),
        ]
    )
    assert sorted(active_ids(both)) == [1, 2]


def test_track_is_removed_after_buffer_expires_and_new_id_is_created():
    tracker = ByteTracker(buffer_frames=3)
    tracker.update([FakeDetection("tri_bot", 0.9, box(300.0, 300.0))])

    for _ in range(3):
        assert len(tracker.update([])) == 1
    assert tracker.update([]) == []

    tracks = tracker.update([FakeDetection("tri_bot", 0.9, box(300.0, 300.0))])
    assert active_ids(tracks) == [2]


def test_low_score_detection_continues_track_but_never_starts_one():
    tracker = ByteTracker()

    assert tracker.update([FakeDetection("round_bot", 0.3, box(200.0, 200.0))]) == []

    first = tracker.update([FakeDetection("round_bot", 0.9, box(200.0, 200.0))])
    assert active_ids(first) == [1]

    second = tracker.update([FakeDetection("square_bot", 0.3, box(206.0, 200.0))])
    assert active_ids(second) == [1]
    assert second[0].confidence == pytest.approx(0.3)
    assert second[0].class_name == "round_bot"


def test_class_agnostic_match_keeps_id_when_high_score_label_changes():
    tracker = ByteTracker()
    tracker.update([FakeDetection("round_bot", 0.9, box(200.0, 200.0))])

    tracks = tracker.update([FakeDetection("tri_bot", 0.9, box(204.0, 200.0))])

    assert active_ids(tracks) == [1]
    assert tracks[0].class_name == "tri_bot"


def test_detection_below_low_threshold_is_ignored():
    tracker = ByteTracker()
    tracker.update([FakeDetection("round_bot", 0.9, box(200.0, 200.0))])

    tracks = tracker.update([FakeDetection("round_bot", 0.10, box(200.0, 200.0))])

    assert active_ids(tracks) == []
    assert [track.track_id for track in tracks] == [1]
