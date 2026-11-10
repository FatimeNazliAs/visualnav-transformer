"""Phase 15b CARE, policy side (closed_loop/care.py): repulsion sign and cut-off, k* / clip / whole-path rotation,
Safe-FOV, NomadPolicy hook (no obstacle -> the same waypoint; off -> no `care` key)."""

import math

import numpy as np
import pytest

from vint_train.mapmad.closed_loop.care import CareDriver, CareSpec, heading, repulsion, rotate_paths

SPEC = CareSpec()


def test_repulsion_points_away_and_ignores_far_obstacles():
    f = repulsion(np.array([0.5, 0.0]), np.array([[0.5, 0.3]]), 1.0)  # obstacle on the left
    assert f[0] == pytest.approx(0.0) and f[1] < 0  # pushed to the right (away)
    assert f[1] == pytest.approx(-1.0 / 0.3 ** 3)  # 1 / d^3
    assert np.all(repulsion(np.array([0.0, 0.0]), np.array([[1.5, 0.0]]), 1.0) == 0)  # beyond 1.0 m: ignored
    assert np.all(repulsion(np.array([0.0, 0.0]), np.zeros((0, 2)), 1.0) == 0)


def test_rotation_uses_strongest_waypoint_and_clips():
    path = np.array([[[0.2, 0.0], [0.4, 0.0], [0.6, 0.0]]])
    out, ang, _ = rotate_paths(path, np.array([[0.62, 0.05]]), SPEC)  # obstacle just left of the last waypoint
    # strongest at waypoint 3 (closest): force points right and back -> clipped to -pi/4
    assert ang[0] == pytest.approx(-math.pi / 4)
    assert out[0, 2, 1] < 0 and np.linalg.norm(out[0, 2]) == pytest.approx(0.6)  # whole path turned, lengths kept
    same, ang0, _ = rotate_paths(path, np.zeros((0, 2)), SPEC)
    assert np.array_equal(same, path) and ang0[0] == 0.0


def test_safe_fov_and_driver_keep_untouched_paths_identical():
    drv = CareDriver(SPEC)
    paths = np.array([[[0.5, 0.0], [1.0, 0.1]], [[0.5, 0.0], [1.0, -0.1]]], np.float32)
    out, rec = drv.paths(paths, 0.25, {"care": {"points": []}})
    assert out.dtype == paths.dtype and np.array_equal(out, paths) and rec["n"] == 0
    v, w, info = drv.command(0.2, 0.1, np.array([0.2, 0.05]), rec, 0)
    assert (v, w, info["fov"], info["rot_deg"]) == (0.2, 0.1, False, 0.0)
    v, w, info = drv.command(0.2, 0.4, np.array([0.1, 0.1]), rec, 0)  # 45 deg > 30 deg: turn in place
    assert v == 0.0 and w == 0.4 and info["fov"]
    assert heading([0.0, 0.3]) == pytest.approx(math.pi / 2)
    with pytest.raises(RuntimeError):
        drv.paths(paths, 0.25, {})  # switch on but no points from the simulator


def test_nomad_policy_hook(monkeypatch):
    from vint_train.mapmad.closed_loop.nomad_policy import NomadPolicy
    from vint_train.mapmad.closed_loop.policy import Observation

    pol = NomadPolicy.__new__(NomadPolicy)
    pol.cfg = {"normalize": True}
    pol.num_samples, pol.sample_index, pol.waypoint_index = 2, 0, 1
    pol.max_v, pol.max_w, pol.rate_hz, pol.context_frames = 0.2, 0.4, 4.0, 1
    raw = np.array([[[1.0, 0.0], [2.0, 0.0]], [[1.0, 0.0], [2.0, 0.5]]], np.float32)
    monkeypatch.setattr(pol, "sample_paths", lambda obs: raw.copy())
    obs = Observation(frames=[np.zeros((2, 2, 3), np.uint8)], goal_image=None, step=3,
                      extras={"care": {"points": []}})
    off = pol.act(obs)
    pol.care = CareDriver(SPEC)
    on_empty = pol.act(obs)
    assert "care" not in off.info and on_empty.info["care"]["n"] == 0
    assert (on_empty.v, on_empty.w, on_empty.info["path_m"]) == (off.v, off.w, off.info["path_m"])
    obs.extras["care"]["points"] = [[0.12, 0.03]]  # obstacle just left of the 0.1 m waypoint
    on = pol.act(obs)
    assert on.info["care"]["rot_deg"] < 0 and on.info["waypoint_m"][1] < 0  # steered to the right
