"""Phase 15b H3 labelling (mapmad/scripts/p15b_hssd_h3.py): components, counted rule, TP / IGN / FP, frame plan uses
the dev pool only."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import p15b_hssd_h3 as h3  # noqa: E402

from mapmad_sim.exam_guard import guard  # noqa: E402


def test_components_and_labels():
    mask = np.zeros((60, 80), bool)
    mask[10:30, 10:30] = True  # 400 px at 2 m: counted
    mask[40:45, 60:65] = True  # 25 px: ignore
    depth = np.full(mask.shape, 2.0, np.float32)
    comps = h3.components(mask, depth)
    assert sorted(c["counted"] for c in comps) == [False, True]
    ign = np.zeros(mask.shape, np.float32)
    ign[40:45, 60:65] = 1.0
    dets = [(0.9, [10, 10, 30, 30]), (0.8, [10, 10, 30, 30]), (0.7, [60, 40, 65, 45]), (0.6, [0, 50, 5, 55])]
    labs = h3.label_dets(dets, comps, ign)
    assert [lab for _, lab in labs] == ["TP", "FP", "IGN", "FP"]  # second box on the matched instance -> FP
    far = h3.components(mask, np.full(mask.shape, 5.0, np.float32))
    assert not any(c["counted"] for c in far)  # median depth > 4 m


def test_frame_plan_is_dev_only_and_seeded():
    a, b = h3.frame_plan(50, 15503), h3.frame_plan(50, 15503)
    assert a == b
    exam = set(guard()["exam_pool"])
    assert not exam & {s for _, s, _ in a}


def test_instance_ids_are_object_id_plus_one():
    """HSSD truth = instances (robot.hssd_instance_semantics): an H2 geometry file's objects -> semantic ids."""
    geo = {"instances": [{"object_id": 32, "category": "chair"}, {"object_id": 5, "category": "chair"},
                         {"object_id": 0, "category": "bed"}]}
    assert h3.instance_ids(geo) == {"chair": [6, 33], "bed": [1]}
