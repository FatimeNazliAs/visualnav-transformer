"""Phase 15b CARE obstacle points (mapmad_sim/care_sensor.py): a synthetic wall 1 m ahead -> one point per 0.05 m
column at f' = 1.0 - margin, left positive; floor-only depth -> none; frame conventions under yaw."""

import math

import numpy as np
import pytest

from mapmad_sim.care_sensor import CareSensorSpec, heading_frame, obstacle_points

SPEC = CareSensorSpec()


def cam(yaw: float, height: float = 0.18) -> np.ndarray:
    """Camera-to-world of a level camera at (0, height, 0) with heading yaw about +y (Habitat: yaw 0 looks along -z)."""
    c, s = math.cos(yaw), math.sin(yaw)
    m = np.eye(4)
    m[:3, :3] = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    m[1, 3] = height
    return m


def test_wall_ahead_gives_one_point_per_column():
    depth = np.full((40, 40), 1.0, np.float32)  # planar depth 1 m everywhere: a wall
    pts = np.array(obstacle_points(depth, 60.0, cam(0.0), 0.0, SPEC))
    assert len(pts) >= 20  # +-0.577 m visible at 1 m (60 deg), window +-0.6 m, 0.05 m columns
    assert np.allclose(pts[:, 0], 1.0 - SPEC.margin_m, atol=1e-3)
    assert pts[:, 1].min() < -0.4 and pts[:, 1].max() > 0.4
    assert len(set(np.floor((pts[:, 1] + 0.6) / 0.05).astype(int))) == len(pts)


def test_floor_and_far_points_are_dropped():
    far = np.full((40, 40), 3.0, np.float32)  # beyond range_m
    assert obstacle_points(far, 60.0, cam(0.0), 0.0, SPEC) == []
    low = obstacle_points(np.full((40, 40), 1.0, np.float32), 60.0, cam(0.0, height=1.5), 0.0, SPEC)
    assert low == []  # camera 1.5 m up, field of view +-0.58 m -> every point above the 0.55 m band


def test_left_is_positive_and_yaw_invariant():
    depth = np.zeros((40, 40), np.float32)
    depth[:, :10] = 0.8  # only the left quarter of the picture sees something
    for yaw in (0.0, 1.0, -2.5):
        pts = np.array(obstacle_points(depth, 60.0, cam(yaw), 0.0, SPEC))
        assert len(pts) and np.all(pts[:, 1] > 0)
    _, fwd, left = heading_frame(cam(0.0))
    assert np.allclose(fwd, [0, 0, -1]) and np.allclose(left, [-1, 0, 0])


def test_wire_round_trip():
    assert CareSensorSpec.from_wire(SPEC.wire()) == SPEC
    assert SPEC.range_m == pytest.approx(1.2) and SPEC.column_m == pytest.approx(0.05)
