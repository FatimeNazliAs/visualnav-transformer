"""Phase 15b H2 pure parts (mapmad_sim/hssd_set.py): category table, handles, bins, the draw (quotas, cap, seed)."""

from collections import Counter

from mapmad_sim.hssd_set import CATEGORY_NAMES, EXAM_B_SHARES, category_table, distance_bin, draw, template_hash


def test_category_table(tmp_path):
    f = tmp_path / "c.csv"
    f.write_text('Object Hash,a,b,cond,primary,\n'
                 'h1,No,No,seat,chair,\nh2,No,No,couch,l-shaped_sofa,\nh3,No,No,seat,sofa_chair,\n'
                 'h4,No,No,tv,monitor,\nh5,No,No,plant,potted_plant,\n')
    t = category_table(f)
    assert t == {"h1": "chair", "h2": "sofa", "h5": "plant"}  # sofa_chair, monitor: ambiguous -> dropped
    assert set(CATEGORY_NAMES) == set(EXAM_B_SHARES)


def test_template_hash_and_bins():
    assert template_hash("objects/a/abc123.object_config.json") == "abc123"
    assert template_hash("abc123_:0003") == "abc123"
    assert template_hash("objects/decomposed/abc123/abc123_part_2.object_config.json") == "abc123"
    assert [distance_bin(d) for d in (2.9, 3.0, 5.99, 6.0, 10.0, 15.0, 15.1)] == [None, 0, 0, 1, 2, 2, None]


def cands(n_scenes=40, per=30):
    out = []
    cats = list(EXAM_B_SHARES)
    for s in range(n_scenes):
        for k in range(per):
            out.append({"episode_id": f"p15he-{s:03d}-{cats[k % 6]}-g{k:03d}", "home": f"{s:03d}",
                        "distance_bin": k % 3, "target": {"category": cats[(k + s) % 6]}})
    return out


def test_draw_quotas_cap_and_seed():
    c = cands()
    a, rep = draw(c, 300, 10, 15501)
    b, _ = draw(c, 300, 10, 15501)
    assert [e["episode_id"] for e in a] == [e["episode_id"] for e in b]  # seeded
    assert rep["total"] == 300 and rep["per_scene_max"] <= 10
    assert len({e["episode_id"] for e in a}) == 300
    cat = Counter(e["target"]["category"] for e in a)
    assert abs(cat["toilet"] - 300 * 77 / 291) <= 3 and abs(cat["tv_monitor"] - 300 * 16 / 291) <= 3
    assert all(abs(v - 100) <= 2 for v in Counter(e["distance_bin"] for e in a).values())


def test_camera_view_from_pin025():
    from mapmad_sim.hssd_set import CameraView

    cam = CameraView.from_camera({"height_m": 0.25, "pitch_deg": -2.0, "hfov_deg": 66.5, "resolution": [320, 240]}, 0.05)
    assert abs(cam.vfov_deg - 52.369) < 0.001


def test_camera_test_wall_tv_shelf_plant_and_chair():
    """Rules v2: a wall TV (bottom 1.45 m) is out of view from 1 m; a chair is in view; a plant on a table higher
    than the eye is hidden by the table edge when close, visible from far enough."""
    import numpy as np

    from mapmad_sim.hssd_set import CameraView, HssdRules, camera_sees
    from mapmad_sim.mp3d_goals import VpRule

    rules = HssdRules(VpRule(1.0, 0.1, 0.05, 2.0, 1), camera=CameraView(0.25, -2.0, 52.369, 0.05))
    p = np.array([0.0, 0.0, 0.0])
    tv = {"centre": [1.0, 1.85, 0.0], "size": [0.08, 0.8, 1.2], "support": None}
    chair = {"centre": [1.0, 0.45, 0.0], "size": [0.6, 0.9, 0.6], "support": None}
    assert not camera_sees(p, tv, rules)
    assert camera_sees(p, chair, rules)
    table = {"centre": [1.3, 0.35, 0.0], "size": [1.0, 0.7, 1.0]}  # top 0.70, near edge 0.8 m away
    plant = {"centre": [1.3, 0.85, 0.0], "size": [0.3, 0.3, 0.3], "support": table}
    assert not camera_sees(p, plant, rules)  # sight line over the edge at 1.3 m: 0.25 + 0.45 * 1.3 / 0.8 = 0.98 > 1.0 - 0.05
    far = np.array([-1.5, 0.0, 0.0])
    assert camera_sees(far, plant, rules)  # edge 2.3 m, box 2.8 m: line at 0.80 -> 0.20 m of the plant visible
    assert camera_sees(p, plant, HssdRules(VpRule(1.0, 0.1, 0.05, 2.0, 1)))  # v1: no camera test
