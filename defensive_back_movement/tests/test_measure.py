import numpy as np
import pytest
from defensive_back_movement.measure import (
    contiguous,
    events_on_segment,
    exit_metrics,
    native_velocity,
    signed_angle,
    unit_o,
)


def test_orientation_wraparound():
    assert abs(signed_angle(unit_o([359])[0], unit_o([1])[0])) == pytest.approx(2)
    assert np.allclose(unit_o([90])[0], [1, 0])


def test_body_rotation_without_path_turn():
    t = np.arange(36) * 100_000_000
    xy = np.column_stack([np.arange(36) * 0.3, np.zeros(36)])
    # Facing starts toward the sideline and opens into the direction of travel.
    o = np.interp(np.arange(36), [0, 12, 18, 35], [0, 0, 90, 90])
    events = events_on_segment(xy, t, o, field_sign=1)
    included = [e for e in events if e["status"] == "included"]
    assert included
    event = included[0]
    assert event["mode"] == "body only"
    assert event["family"] == "partially open to downfield"
    assert event["turn_angle"] == pytest.approx(0)
    assert event["body_rotation"] >= 45
    assert event["exit_distance_0.5"] == pytest.approx(1.5)
    assert not events_on_segment(xy, t, field_sign=1)


def test_missing_and_duplicate_frames_split_track():
    times = np.array([0, 100, 200, 200, 400, 500]) * 1_000_000
    xy = np.zeros((len(times), 2))
    assert [list(ids) for ids in contiguous(times, xy)] == [[0, 1], [4, 5]]


def test_exit_censoring_keeps_incomplete_window():
    xy = np.column_stack([np.arange(12) * 0.3, np.zeros(12)])
    v = native_velocity(xy)
    metrics = exit_metrics(xy, v, np.linalg.norm(v, axis=1), 6, np.array([1, 0]))
    assert metrics["exit_status_0.3"] == "complete"
    assert metrics["exit_status_0.5"] == "window incomplete"
    assert np.isnan(metrics["exit_gain_0.5"])
