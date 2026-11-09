"""Phase 15a (NoMaD side): the VLM check's stop in score_log, run rows and the keep rule of p15a_tables, the VLM
steering, and the 15c helpers (behind waypoints, pose history). CPU only."""

import json
import math

import numpy as np
import pytest


def log_lines(vlm_stop=None, n=6, zone_from=4, vlm=True):
    head = {"kind": "episode", "episode_id": "p13d-h-chair-1", "arm": "A", "seed_index": 0, "home": "h",
            "category": "chair", "distance_bin": 1, "start": {"position": [0, 0, 0], "yaw": 0.0, "in_view": False},
            "start_vp_geodesic_m": 2.0, "success_m": 0.2,
            "instances": [{"centre": [0.0, 0.0, -1.0], "size": [0.4, 0.8, 0.4]}]}
    steps = []
    for t in range(1, n + 1):
        steps.append({"kind": "step", "step": t, "v": 0.1, "w": 0.0, "position": [0, 0, -0.1 * t], "yaw": 0.0,
                      "vp_geodesic_m": 0.1 if t >= zone_from else 1.0, "collided": False, "travelled_m": 0.1,
                      "in_view": t >= 2, "rule_value": 0.5 if t >= 2 else 0.0, "rule_cell": [1.0, 0.0],
                      "policy": {}})
    res = {"kind": "result", "steps": n}
    if vlm:
        res.update(vlm_stop=vlm_stop, vlm_asks=[], vlm_counts={})
    return [head] + steps + [res]


def test_score_log_vlm_stop_judged_like_a_rule_stop():
    from vint_train.mapmad.closed_loop.p12_score import score_log

    s = score_log(log_lines({"step": 4, "cell": [1.0, 0.0], "how": "yes"}), taus=(0.45,))
    assert s["rule"]["0.45"]["step"] == 2 and not s["rule"]["0.45"]["success"]  # P*: stops at 2, too early
    assert s["vlm"]["step"] == 4 and s["vlm"]["success"] and s["vlm"]["how"] == "yes"
    assert not s["vlm"]["wrong_object"]
    s2 = score_log(log_lines(None), taus=(0.45,))
    assert s2["vlm"]["stopped"] is False and s2["vlm"]["success"] is False
    assert "vlm" not in score_log(log_lines(vlm=False), taus=(0.45,))  # P* logs: unchanged


def test_run_row_uses_the_check_stop(tmp_path):
    from vint_train.mapmad.closed_loop import p15a_tables as t

    f = tmp_path / "run" / "logs" / "A" / "x.jsonl"
    f.parent.mkdir(parents=True)
    lines = log_lines({"step": 5, "cell": [1.0, 0.0], "how": "unasked"})
    lines[-1]["vlm_asks"] = [{"step": 3, "why": "fire", "answer": "no", "truth": {"map": True, "picture": False},
                              "called": True, "ask": 1},
                             {"step": 4, "why": "fire", "answer": "no", "truth": {"map": True, "picture": True},
                              "called": True, "ask": 1}]
    f.write_text("".join(json.dumps(x) + "\n" for x in lines))
    tf = tmp_path / "run" / "vlm_timing" / "A" / "x.json"
    tf.parent.mkdir(parents=True)
    tf.write_text(json.dumps([{"step": 3, "ms": 120.0, "model_ms": 100.0, "cached": False},
                              {"step": 4, "ms": 130.0, "model_ms": 110.0, "cached": False}]))
    r = t.run_row(f, lines[0]["instances"])
    assert r["success"] == 1.0 and r["stopped"] == 1.0 and r["how"] == "unasked" and r["vlm"]
    assert r["rejects_in_zone"] == 1.0  # the "no" at step 4 threw away a correct stop
    a = t.vlm_audit([r])
    assert a["asks"] == 2 and a["false_rejects_in_zone"] == 1 and a["false_rejects_target_there"] == 2
    assert a["map"]["accuracy"] == 0.0 and a["latency_ms"]["mean"] == pytest.approx(125.0)


def rows(succ, stop):
    return [{"episode_id": f"e{i}", "success": float(s), "stopped": float(p), "oracle": 0.0} for i, (s, p) in
            enumerate(zip(succ, stop))]


def test_keep_rule_needs_gain_and_no_precision_loss():
    from vint_train.mapmad.closed_loop import p15a_tables as t

    home = {f"e{i}": f"h{i % 3}" for i in range(6)}
    old = {a: rows([1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0]) for a in t.BASE_ARMS}
    better = {a: rows([1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]) for a in t.BASE_ARMS}
    c = t.compare_cells(better, old, home, lambda r: True, 200, 1, 0.02)
    assert c["diff"] == pytest.approx(1 / 6) and c["precision_new"] == 1.0 and c["keep"]
    worse_prec = {a: rows([1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]) for a in t.BASE_ARMS}
    old2 = {a: rows([1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]) for a in t.BASE_ARMS}
    assert not t.compare_cells(worse_prec, old2, home, lambda r: True, 200, 1, 0.02)["keep"]  # precision falls
    assert not t.compare_cells(old, old, home, lambda r: True, 200, 1, 0.02)["keep"]  # no gain


def test_vlm_steer_turns_toward_the_cell():
    from vint_train.mapmad.closed_loop.frontier_policy import VlmSteer
    from vint_train.mapmad.closed_loop.policy import Observation

    st = VlmSteer(15.0)
    cmd = st.act(Observation(frames=[], goal_image=None, step=0, extras={
        "vlm": {"mode": "arrived", "face_yaw": 0.5, "pose": [0, 0, 0], "next_point": None, "cell": [1, 1]}}))
    assert cmd.v == 0.0 and cmd.w > 0 and cmd.info["vlm"] == "arrived"


def test_behind_and_pose_history():
    from vint_train.mapmad.closed_loop.p15a_v3diag import behind, pose_history

    pts = np.array([[1.0, 0.0], [-1.0, 0.1], [-1.0, -0.9], [0.0, 1.0]])
    assert behind(pts, 150.0).tolist() == [False, True, False, False]
    log = [{"kind": "episode", "start": {"position": [1.0, 0.0, 2.0], "yaw": 0.3}},
           {"kind": "step", "position": [1.5, 0.0, 2.5], "yaw": 0.4}, {"kind": "result"}]
    h = pose_history(log)
    assert h.shape == (2, 3) and h[0].tolist() == [-2.0, -1.0, 0.3] and h[1].tolist() == [-2.5, -1.5, 0.4]


def test_vlm_audit_empty():
    from vint_train.mapmad.closed_loop.p15a_tables import vlm_audit

    assert vlm_audit([]) == {"asks": 0}
    assert math.isclose(1.0, 1.0)
