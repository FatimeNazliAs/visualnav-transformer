"""Phase 15a (Habitat side): the shared F1-med function, live F1-med cells, the VLM check at the stop (parser, cache,
gated rule, state machine), the arm table / wire / run plan entries, and the R1 replay loop."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mapmad_sim import mark_projection as mp  # noqa: E402
from mapmad_sim import stop_check as sc  # noqa: E402
from mapmad_sim.arm_table import Arm  # noqa: E402
from mapmad_sim.explorer import OwnMap, TeacherSpec  # noqa: E402
from mapmad_sim.recogniser import Detection, detection_cells, frame_scores  # noqa: E402
from mapmad_sim.search_exam import RuleSpec, rule_value  # noqa: E402
from mapmad_sim.target_layer import FrameCells  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def frame(seed: int = 0, h: int = 12, w: int = 16):
    rng = np.random.default_rng(seed)
    depth = rng.uniform(0.5, 4.0, (h, w)).astype(np.float32)
    depth[0, :3] = 0.0
    pixel_cell = rng.integers(-1, 50, h * w)
    mask = rng.random((h, w)) < 0.4
    return depth, pixel_cell, mask


# --- F1-med: one code path ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_med_cells_is_the_old_filter(seed):
    depth, pc, mask = frame(seed)
    px = np.flatnonzero(mask.reshape(-1))
    old = mp.cells_of(mp.median_filter(px, depth.reshape(-1), 0.5), pc)
    assert np.array_equal(mp.med_cells(px, depth.reshape(-1), pc, 0.5), old)


def test_project_mask_uses_med_cells():
    depth, pc, mask = frame(3)
    geo = mp.FrameGeometry(depth, pc, np.full((depth.size, 3), np.nan))
    rows = mp.project_mask(mask, None, geo, mp.ProjSpec(med_d=(0.5,), erode_k=(), min_px=()))
    px = np.flatnonzero(mask.reshape(-1))
    assert np.array_equal(rows.cells["med_d0.5"], mp.med_cells(px, depth.reshape(-1), pc, 0.5))


def test_live_detection_cells_off_is_base_and_on_is_f1med():
    depth, pc, mask = frame(4)
    cells = FrameCells(pc, np.unique(pc[pc >= 0]), np.zeros(0, np.int64))
    det = Detection(0.7, mask=mask)
    base = detection_cells(det, cells, depth.shape)
    assert np.array_equal(detection_cells(det, cells, depth.shape, depth, None), base)
    f1 = detection_cells(det, cells, depth.shape, depth, 0.5)
    assert np.array_equal(f1, mp.med_cells(np.flatnonzero(mask.reshape(-1)), depth.reshape(-1), pc, 0.5))
    assert set(f1.tolist()) <= set(base.tolist())
    assert frame_scores([det], cells, depth.shape) == frame_scores([det], cells, depth.shape, depth, None)


# --- VLM check pieces ---------------------------------------------------------------------------------------------------
def test_answer_parser_first_word():
    assert sc.answer_of("Yes, there is.") == "yes"
    assert sc.answer_of(" no.") == "no"
    assert sc.answer_of("Unsure") == "unsure"
    assert sc.answer_of("I think yes") == "unsure"
    assert sc.answer_of("") == "unsure"


def test_cache_key_and_modes(tmp_path):
    a = np.zeros((4, 4, 3), np.uint8)
    b = a.copy()
    b[0, 0, 0] = 1
    k = sc.cache_key("qwen3vl", "v1", "q", "ep", 5, [a])
    assert k == sc.cache_key("qwen3vl", "v1", "q", "ep", 5, [a.copy()])
    assert k != sc.cache_key("qwen3vl", "v1", "q", "ep", 5, [b]) != sc.cache_key("qwen3vl", "v3", "q", "ep", 5, [a])
    on = sc.AnswerCache(str(tmp_path), "on")
    assert on.get(k) is None
    on.put(k, {"text": "yes"})
    assert on.get(k) == {"text": "yes"}
    off = sc.AnswerCache(str(tmp_path), "off")
    assert off.get(k) is None  # "off" always asks the model


def test_gated_rule_equals_rule_value_without_rejects():
    rng = np.random.default_rng(0)
    shape, origin, res = (30, 30), (0.0, 0.0), 0.1
    value = rng.random(900).astype(np.float32)
    count = rng.integers(0, 4, 900).astype(np.int32)
    pose, spec = (1.5, 1.5, 0.3), RuleSpec()
    v, c = rule_value(value, count, shape, origin, res, pose, spec)
    gv, gk = sc.gated_rule(value, count, shape, origin, res, pose, spec, [], 0.5)
    assert gv == v and tuple(sc.cell_centre(gk, shape, origin, res)) == tuple(c)
    gv2, gk2 = sc.gated_rule(value, count, shape, origin, res, pose, spec, [tuple(c)], 0.5)
    assert gk2 != gk and gv2 <= gv


def vlm_spec(**kw):
    d = {"spec": {}, "vlm": {"host": "h", "port": 1, "model": "qwen3vl"}, "tau": 0.45, "variant": "v1",
         "turn_steps": 20, "approach_steps": 60, "spot_m": 0.5, "goal_m": 0.9, "buffer": 40, "cache_dir": None}
    d.update(kw)
    return d


def test_vlm_spec_validates_variant():
    with pytest.raises(ValueError):
        sc.VlmSpec.from_wire(vlm_spec(variant="v2"), RuleSpec())
    assert sc.VlmSpec.from_wire(vlm_spec(variant="v3"), RuleSpec()).variant == "v3"


class FakeVlm:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def ask(self, images, question, max_new_tokens):
        self.calls += 1
        return {"text": self.answers.pop(0), "model_ms": 1.0, "ms": 2.0}


def world(target_cell: int, value: float = 0.9):
    """A 20 x 20 map, robot at (0.55, 0.95) facing +x, one strong cell 0.5 m ahead seen twice."""
    shape, n = (20, 20), 400
    v, c = np.zeros(n, np.float32), np.zeros(n, np.int32)
    v[target_cell], c[target_cell] = value, 2
    search = SimpleNamespace(stop_fusion=SimpleNamespace(value=v, count=c),
                             fmap=SimpleNamespace(shape=shape, origin=(0.0, 0.0)))
    own = OwnMap(np.zeros(shape, bool), np.ones(shape, bool), (0.0, 0.0), 0.1, np.zeros(shape, bool), None)
    return search, own


def look(t: int, view, box=(10.0, 10.0, 30.0, 30.0), cell=None):
    dets = [] if cell is None else [(0.9, 100, box, np.array([cell]))]
    return sc.Look(t, np.zeros((48, 64, 3), np.uint8), None, np.asarray(sorted(view), np.int64), dets, np.eye(4), 0.0)


def check(answers, variant="v1"):
    ep = {"episode_id": "e", "target": {"instances": [], "category_ids": []}}
    return sc.VlmCheck(sc.VlmSpec.from_wire(vlm_spec(variant=variant), RuleSpec()), FakeVlm(answers),
                       sc.AnswerCache(None), ep, "chair", 66.5)


CELL = 10 * 20 + 9  # centre (1.05, 0.95): 0.5 m ahead of the robot


def test_check_yes_stops_at_the_ask():
    search, own = world(CELL)
    ch = check(["yes"])
    assert ch.step(0, look(0, []), search, own, (0.55, 0.95, 0.0))["state"] == "idle"  # step 0: never checked
    out = ch.step(1, look(1, [CELL], cell=CELL), search, own, (0.55, 0.95, 0.0))
    assert out["event"] == "stop" and ch.stop["step"] == 1 and ch.stop["how"] == "yes" and ch.state == "done"
    assert ch.asks[0]["sources"] == ["recogniser"] and ch.source.calls == 1


def test_check_no_rejects_and_excludes_the_spot():
    search, own = world(CELL)
    ch = check(["no"])
    out = ch.step(1, look(1, [CELL], cell=CELL), search, own, (0.55, 0.95, 0.0))
    assert out["event"] == "rejected" and ch.state == "idle" and len(ch.rejected) == 1
    out = ch.step(2, look(2, [CELL], cell=CELL), search, own, (0.55, 0.95, 0.0))
    assert out["event"] is None and ch.source.calls == 1  # the rejected spot no longer fires


def test_check_unasked_when_facing_but_not_in_view():
    search, own = world(CELL)
    ch = check([])
    out = ch.step(3, look(3, []), search, own, (0.55, 0.95, 0.0))
    assert out["event"] == "stop" and ch.stop == {"step": 3, "cell": pytest.approx([1.05, 0.95]), "how": "unasked",
                                                  "decided": 3}


def test_check_turns_toward_a_cell_out_of_view_then_asks():
    search, own = world(CELL)
    ch = check(["yes"])
    out = ch.step(1, look(1, []), search, own, (0.55, 0.95, -0.45))  # cell 26 deg left: fires, not faced (15 deg)
    assert out["steer"] and out["mode"] == "arrived" and ch.state == "turn"
    assert out["face_yaw"] == pytest.approx(0.0)
    out = ch.step(2, look(2, [CELL], cell=CELL), search, own, (0.55, 0.95, -0.2))
    assert ch.stop["step"] == 2 and ch.stop["how"] == "yes"


def test_check_unsure_approaches_then_second_unsure_rejects():
    search, own = world(CELL)
    ch = check(["unsure", "unsure"])
    out = ch.step(1, look(1, [CELL], cell=CELL), search, own, (0.55, 0.95, 0.0))
    assert ch.state == "approach" and out["event"] in ("fire", "approach")
    for t in range(2, 70):
        out = ch.step(t, look(t, [CELL], cell=CELL), search, own, (0.55, 0.95, 0.0))
        if ch.state != "approach":
            break
    assert ch.state == "idle" and len(ch.rejected) == 1 and ch.source.calls == 2


def test_v3_sends_up_to_three_frames():
    search, own = world(CELL, value=0.3)  # below tau: nothing fires while the buffer fills
    ch = check(["yes"], variant="v3")
    for t in range(1, 5):
        ch.step(t, look(t, [CELL], cell=CELL), search, own, (0.55, 0.95, 0.0))
    search.stop_fusion.value[CELL] = 0.9
    ch.step(5, look(5, [CELL], cell=CELL), search, own, (0.55, 0.95, 0.0))
    assert ch.asks[0]["frames"] == [3, 4, 5]


# --- arm table, wire, plan ----------------------------------------------------------------------------------------------
def test_arm_stop_switches_validate_and_show_in_switches():
    a = Arm("x", checkpoint="v21b", target="recogniser", recogniser="picked", stop_marks="f1med", stop_check="vlm")
    assert a.switches == {"stop_marks": "f1med", "stop_check": "vlm"}
    assert Arm("y", checkpoint="v21b", target="recogniser", recogniser="picked").switches == {}
    assert Arm("f", policy="frontier", target="recogniser", recogniser="picked", stop_check="vlm").switches
    with pytest.raises(ValueError):
        Arm("z", checkpoint="v21b", target="truth_noisy", stop_marks="f1med")
    with pytest.raises(ValueError):
        Arm("w", checkpoint="v21b", target="recogniser", recogniser="picked", stop_check="vlm_v2")


def test_p_star_arms_get_no_stop_wire_and_cells_get_theirs(tmp_path):
    from mapmad_sim.arm_table import ArmTable
    from mapmad_sim.run_layout import read_config
    from mapmad_sim.search_wire import datagen_config, stop_wire

    cfg = read_config(CONFIGS / "p15a_stop.yaml")
    table = ArmTable.from_config(cfg, tmp_path, tmp_path, Path("/"))
    (tmp_path / "P12_DEV_CHOICES.json").write_text(json.dumps({"tau": 0.45}))
    (tmp_path / "VLM_PICK.json").write_text(json.dumps({"variant": "v3"}))
    dg = datagen_config(cfg)
    for arm in ("M21b_w4_d_am", "M21bh_w4_d_am", "N_w4_d_am", "F_d"):
        assert stop_wire(table, arm, dg, None) == {}
    assert stop_wire(table, "N_w4_d_am_f1", dg, None) == {"stop_marks": {"med_d": 0.5}}
    w = stop_wire(table, "F_d_f1vlm", dg, ("naz_mapmad_recog", 5991))
    assert w["stop_marks"] == {"med_d": 0.5} and w["stop_check"]["variant"] == "v3"
    assert w["stop_check"]["vlm"] == {"host": "naz_mapmad_recog", "port": 5991, "model": "qwen3vl"}
    assert w["stop_check"]["cache_dir"] == str(tmp_path / "vlm" / "cache") and w["stop_check"]["cache_mode"] == "on"
    assert stop_wire(table, "M21b_w4_d_am_v1", dg, ("h", 1), "off")["stop_check"]["cache_mode"] == "off"
    with pytest.raises(SystemExit):
        stop_wire(table, "M21b_w4_d_am_vlm", dg, None)


def test_plan_cells_and_routing():
    from mapmad_sim.run_plan_p14b3 import P14b3Plan
    from mapmad_sim.run_plan_p15a import P15aPlan, cell_arms, plan_for

    assert cell_arms("c2") == ("M21b_w4_d_am_vlm", "M21bh_w4_d_am_vlm", "N_w4_d_am_vlm", "F_d_vlm")
    assert cell_arms("c0") == ("M21b_w4_d_am", "M21bh_w4_d_am", "N_w4_d_am", "F_d")
    assert plan_for(Path("p15a_stop.yaml")) is P15aPlan and plan_for(Path("p15a_dry.yaml")) is P15aPlan
    assert plan_for(Path("p14b3_v3.yaml")) is P14b3Plan


def test_config_defines_no_exam_set():
    from mapmad_sim.run_layout import read_config

    sets = read_config(CONFIGS / "p15a_stop.yaml")["sets"]
    assert not any(sets.get(k) for k in ("hm3d", "examb", "hssd", "video", "dev"))


# --- R1 replay loop -----------------------------------------------------------------------------------------------------
REAL = Path("/outputs/mapmad/p14b2_recog/runs/detam/evidence/M21b_w4_d_am")


@pytest.mark.skipif(not REAL.exists(), reason="needs the 14b-2 evidence (inside naz_mapmad_habitat)")
def test_replay_check_yes_stops_no_earlier_than_p_star():
    from mapmad_sim.stop_evidence import load
    from mapmad_sim.stop_rules import EvidenceReplay, StopSpec

    rp = pytest.importorskip("p15a_vlm_replay")

    class Always:
        def __init__(self, a):
            self.a, self.n = a, 0

        def ask(self, t, cell, xy, variant, why):
            self.n += 1
            return {"answer": self.a, "step": t, "why": why}

    for f in sorted(REAL.glob("*.npz"))[:6]:
        ev = load(f)
        rep = EvidenceReplay(ev, StopSpec())
        rep.advance()
        first = None
        for t in range(1, rep.frames):
            rep.advance()
            if rep.ever.any() and rep.today(0.45).cells.size:
                first = t
                break
        yes = rp.replay_check(ev, Always("yes"), "v1")
        if first is None:
            assert yes["stop"] is None
            continue
        assert yes["stop"]["step"] >= first
        no = rp.replay_check(ev, Always("no"), "v1")
        assert no["stop"] is None or no["stop"]["how"] == "unasked"
