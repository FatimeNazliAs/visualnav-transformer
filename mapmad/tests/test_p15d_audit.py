"""Phase 15d HSSD truth audit (mapmad_sim/hssd_audit.py, mapmad/scripts/p15d_audit.py): pre-set name rule, instance
draw, truth from saved components = 15b's truth, scoring = 15b's, frame selection, audited scoring, the reading, the
dev-only simulator guard."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import p15b_hssd_h3 as h3  # noqa: E402
import p15d_audit as pa  # noqa: E402

from mapmad_sim import hssd_audit as ha  # noqa: E402
from mapmad_sim.exam_guard import guard  # noqa: E402


def test_vote_preset_rule():
    assert ha.vote(["chair", "chair", "sofa"]) == ("chair", "2/3 chair")
    assert ha.vote(["lookalike", "lookalike", "chair"])[0] == "lookalike"
    assert ha.vote(["chair", "sofa", "other"])[0] == "other"
    assert ha.vote(["chair", "chair"])[0] == "chair"          # 2 viewable: both must agree
    assert ha.vote(["chair", "sofa"])[0] == "other"
    assert ha.vote(["chair"])[0] == "not_audited"             # < 2 viewable


def test_mapping_v2_keeps_v1_when_not_audited():
    m = ha.mapping_v2({"sofa_chair": 10, "chair": 10, "couch": 2, "stool": 5, "tv": 4},
                      {"sofa_chair": ["chair", "chair", "sofa"], "chair": ["chair", "chair", "chair"],
                       "stool": ["lookalike"] * 3, "tv": ["tv_monitor"]}, 3)
    assert m["sofa_chair"]["v1"] == "" and m["sofa_chair"]["v2"] == "chair"
    assert m["couch"]["v2"] == "sofa" and m["couch"]["status"] == "below_min"
    assert m["stool"]["v2"] == "" and m["stool"]["negative"] == "lookalike"
    assert m["tv"]["v2"] == "tv_monitor" and m["tv"]["status"] == "not_audited"
    assert ha.category_of("sofa_chair", m, "v1") == "" and ha.category_of("sofa_chair", m, "v2") == "chair"


def test_draw_instances_seeded_distinct_scenes_and_skip():
    by = {"chair": [("s1", 1), ("s1", 2), ("s2", 3), ("s3", 4), ("bad", 5)], "tv": [("s1", 9)]}
    a = ha.draw_instances(by, 3, 15701, skip_scenes=["bad"])
    assert a == ha.draw_instances(by, 3, 15701, skip_scenes=["bad"])
    assert len({s for s, _ in a["chair"]}) == 3 and ("bad", 5) not in a["chair"]
    assert a["tv"] == [("s1", 9)]


def fake_names(table):
    nt = object.__new__(ha.NameTable)
    nt.fields = {h: {"primary": n, "condensed": ""} for h, n in table.items()}
    return nt


def test_ids_by_category_and_name_fallback():
    nt = fake_names({"h1": "chair", "h2": "sofa_chair", "h3": "stool", "h4": ""})
    nt.fields["h4"]["main_category"] = "window"
    assert nt.name("h4") == "meta:window" and nt.name("zz") == "unnamed"
    m = {"sofa_chair": {"v2": "chair"}, "stool": {"v2": "", "negative": "lookalike"}, "chair": {"v2": "chair"}}
    objs = {0: "h1_:0000", 1: "h2_:0000", 2: "h3_:0001", 3: "h4_:0000"}
    sid = lambda o: o + 1  # noqa: E731
    assert ha.ids_by_category(objs, nt, m, "v1", sid) == {"chair": [1]}
    assert ha.ids_by_category(objs, nt, m, "v2", sid) == {"chair": [1, 2], "lookalike": [3]}


def test_decomposed_part_names():
    """Rules v2 §2: a decomposed part takes its own HSSD name when listed (v2); 15b took the parent's (v1)."""
    nt = fake_names({"tbl": "dinner_table", "tbl_part_2": "chair", "tbl_part_3": ""})
    assert ha.part_key("tbl_part_2_:0000") == "tbl_part_2" and ha.part_key("a/b/tbl_part_2.object_config.json") == "tbl_part_2"
    assert nt.name("tbl_part_2") == "chair" and nt.name_15b("tbl_part_2") == "dinner_table"
    assert nt.name("tbl_part_3") == "dinner_table"  # no own name -> the parent's
    objs = {5: "tbl_part_2_:0000", 6: "tbl_:0000"}
    assert ha.ids_by_category(objs, nt, {}, "v1", lambda o: o + 1) == {}
    assert ha.ids_by_category(objs, nt, {}, "v2", lambda o: o + 1) == {"chair": [6]}


def scene_frame():
    sem = np.zeros((pa.H, pa.W), np.int64)
    sem[10:40, 10:40] = 5          # counted
    sem[100:104, 100:104] = 5      # second component, ignored (16 px)
    sem[150:200, 200:260] = 7      # another object
    depth = np.full(sem.shape, 2.0, np.float32)
    dets = {c: [] for c in ha.CATS}
    dets["chair"] = [(0.9, [10.0, 10.0, 40.0, 40.0]), (0.5, [100.0, 100.0, 104.0, 104.0]), (0.3, [200.0, 150.0, 260.0, 200.0])]
    return sem, depth, dets


def test_truth_from_saved_components_equals_15b():
    sem, depth, dets = scene_frame()
    rec = pa.frame_record(sem, depth, dets, {"chair": [5]})
    rec = json.loads(json.dumps(rec))  # as read back from the jsonl
    # 15b's own path (p15b_hssd_h3.cmd_frames)
    ids = [5]
    comps = [c for i in ids for c in h3.components(sem == i, depth)]
    ign = np.zeros(sem.shape, np.float32)
    for c in comps:
        if not c["counted"]:
            x0, y0, x1, y1 = c["box"]
            ign[y0:y1, x0:x1] = 1.0
    want = h3.label_dets(dets["chair"], comps, ign)
    assert [list(x) for x in want] == rec["items_v1"]["chair"]["dets"]
    assert rec["items_v1"]["chair"]["status"] == "positive" and rec["items_v1"]["chair"]["counted"] == 1
    assert rec["items_v1"]["sofa"]["status"] == "free"
    it, la = pa.items_for(rec, {"chair": [5]})
    assert [list(x) for x in it["chair"]["dets"]] == rec["items_v1"]["chair"]["dets"] and la["chair"] == 0
    it2, _ = pa.items_for(rec, {"chair": [5, 7]})  # another truth: semantic id 7 becomes a chair too
    assert it2["chair"]["counted"] == 2 and [x[1] for x in it2["chair"]["dets"]] == ["TP", "IGN", "TP"]
    _, la3 = pa.items_for(rec, {"chair": [5], "lookalike": [7]})
    assert la3["chair"] == 1  # the third box (FP) lies on semantic id 7, a look-alike


def test_score_frames_matches_15b_records():
    """On 15b's own H3 records, score_frames gives domain_shift.json bit for bit (skipped without the outputs)."""
    root = Path("/outputs/mapmad/p15b_care/hssd")
    if not (root / "domain_shift.json").exists():
        pytest.skip("15b outputs not mounted")
    rows = [json.loads(ln) for f in sorted((root / "h3" / "frames").glob("w*.jsonl")) for ln in f.read_text().splitlines()]
    res = ha.score_frames([r for r in rows if "items" in r])
    ref = json.loads((root / "domain_shift.json").read_text())["by_category"]
    assert all(res[k] == ref[k] for k in ref)


def test_select_frames():
    rng = np.random.default_rng(0)
    frames = []
    for f in range(400):
        items = {}
        for c in ha.CATS:
            u = rng.random()
            items[c] = {"status": "positive" if u < 0.1 else "free", "dets": [[0.5, "FP"]] if 0.1 <= u < 0.2 else []}
        frames.append({"frame": f, "scene": "s", "items_v1": items})
    sel = ha.select_frames(frames, 15702, 20, 20)
    assert sel == ha.select_frames(frames, 15702, 20, 20)
    assert len(sel) == 140 and len({s["frame"] for s in sel}) == 140
    for c in ha.CATS:
        assert sum(s["focus"] == c for s in sel) == 20
    free = [s for s in sel if s["focus"] == "free"]
    by = {f["frame"]: f for f in frames}
    assert all(all(it["status"] == "free" for it in by[s["frame"]]["items_v1"].values()) for s in free)


def test_score_audited():
    rows = [{"frame": "1", "n_chair": "1", "dets": "c1:ok;c2:dup"}, {"frame": "2", "n_chair": "0", "dets": "c1:fp"},
            {"frame": "3", "n_chair": "unsure", "dets": ""}]
    dets = {1: {"chair": [("c1", 0.9), ("c2", 0.4)]}, 2: {"chair": [("c1", 0.8)]}, 3: {"chair": [("c1", 0.7)]}}
    res = ha.score_audited(rows, dets)
    assert res["chair"]["counted"] == 1 and res["chair"]["precision"] == pytest.approx(1 / 3)
    assert res["chair"]["recall"] == 1.0 and res["chair"]["fa_per_free"] == 1.0
    assert ha.parse_det_labels("c1:ok; s2:unsure") == {"c1": "ok", "s2": "unsure"}


def test_reading():
    base = {"v1": {"all": {"ap50": 0.078}}}
    assert pa.reading({**base, "v2": {"all": {"ap50": 0.25}}, "audited": {"all": {"ap50": 0.5}}})["reading"] == \
        "mostly a labelling artefact"  # >= 3x v1
    assert pa.reading({**base, "v2": {"all": {"ap50": 0.10}}, "audited": {"all": {"ap50": 0.2}}})["reading"] == "real domain shift"
    r = pa.reading({**base, "v2": {"all": {"ap50": 0.15}}, "audited": {"all": {"ap50": 0.40}}})
    assert r["reading"] == "mixed" and r["labelling_share"] == pytest.approx((0.15 - 0.078) / (0.40 - 0.078))


def test_open_dev_sim_refuses_exam_scene(tmp_path):
    lay = SimpleNamespace(base=tmp_path)
    exam = sorted(guard()["exam_pool"])[0]
    with pytest.raises(RuntimeError):
        pa.open_dev_sim(lay, "test", exam, 0, {"hfov_deg": 66.5})
    rows = [json.loads(ln) for ln in (tmp_path / "audit" / "render_guard.jsonl").read_text().splitlines()]
    assert rows[-1]["scene"] == exam and rows[-1]["dev_pool"] is False  # logged before refusing


def test_thumb_image_shape_and_outline():
    rgb = np.zeros((480, 640, 3), np.uint8)
    mask = np.zeros((480, 640), bool)
    mask[200:260, 300:340] = True
    img = pa.thumb_image(rgb, mask, {"thumb": [256, 192], "margin": 0.25})
    assert img.shape == (192, 256, 3) and (img[..., 0] == 255).any()


def test_lookalike_hit():
    comps = [{"box": [0, 0, 10, 10]}]
    assert ha.lookalike_hit([0, 0, 10, 10], comps) and ha.lookalike_hit([2, 2, 8, 8], comps)
    assert not ha.lookalike_hit([20, 20, 30, 30], comps)
