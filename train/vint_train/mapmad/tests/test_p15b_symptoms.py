"""Phase 15b symptom metrics (closed_loop/p15b_symptoms.py) on a hand-made log."""

import pytest

from vint_train.mapmad.closed_loop.p15b_symptoms import aggregate, box_distance_xz, revisit_rate, run_symptoms


def make_log():
    inst = [{"centre": [3.0, 0.5, 0.0], "size": [0.4, 1.0, 0.4]}]
    head = {"kind": "episode", "episode_id": "e1", "home": "h", "category": "chair",
            "start": {"position": [0.0, 0.0, 0.0], "yaw": 0.0}}
    steps, vp = [], [3.0, 2.8, 2.9, 2.6, 2.4, 2.2, 2.0]
    for t in range(1, 7):
        steps.append({"kind": "step", "step": t, "position": [0.2 * t, 0.0, 0.0], "yaw": 0.1 * (-1) ** t,
                      "collided": t == 3, "travelled_m": 0.2 if t != 3 else 0.0, "in_view": t >= 2,
                      "vp_geodesic_m": vp[t], "policy": {"waypoint_m": [0.1, 0.0],
                                                         "care": {"n": 3, "rot_deg": -10.0 if t == 4 else 0.0,
                                                                  "force": [0, 0], "fov": t == 5}}})
    res = {"kind": "result", "success": True, "success_step": 6, "start_vp_geodesic_m": 3.0, "unstuck_events": 1}
    return [head] + steps + [res], inst


def test_run_symptoms():
    log, inst = make_log()
    r = run_symptoms(log, inst)
    assert r["collisions"] == 1 and r["coll_per_100"] == pytest.approx(100 / 6)
    assert r["first_coll_m"] == pytest.approx(0.4)  # driven before step 3
    assert r["w4_events"] == 1 and r["flips"] == pytest.approx(100.0)  # alternating turns
    assert r["efficiency"] == pytest.approx(3.0 / 1.0)  # 5 x 0.2 m driven until step 6
    s = r["sight"]  # in view from step 2; box edge at 2.8 m: robot at 0.4 m -> 2.4 m <= 3
    assert s["step"] == 2 and s["reached"] and s["steps_to_zone"] == 4
    assert s["away"] == 0 and s["window"] == 4  # 2.9 -> 2.6: closer after step 2 (the rise 2.8 -> 2.9 is at 2)
    assert r["care"]["fov_share"] == pytest.approx(1 / 6) and r["care"]["rot_share"] == pytest.approx(1 / 6)
    agg = aggregate([r])
    assert agg["stuck_share"] == 1.0 and agg["sight_reached"] == 1.0 and agg["care"]["rot_mean_deg"] == 10.0


def test_revisit_and_box_distance():
    pos = [[0, 0, 0]] * 35 + [[5, 0, 5]] + [[0, 0, 0]]
    assert revisit_rate(pos) == pytest.approx(6 / 36)  # steps 30..34 and 36 revisit step 0's cell
    assert box_distance_xz([0, 0, 0], [3, 0, 0], [2, 1, 2]) == pytest.approx(2.0)
    assert box_distance_xz([3, 0, 0], [3, 0, 0], [2, 1, 2]) == 0.0
