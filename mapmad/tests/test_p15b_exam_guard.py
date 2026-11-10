"""Phase 15b exam guard (mapmad_sim/exam_guard.py, gate row 6): exam-pool scenes and the frozen exam fingerprint are
refused; dev-pool scenes and other sets pass; the pools file is the frozen one."""

import json

import pytest

from mapmad_sim import config, exam_guard
from mapmad_sim.exam_guard import ExamGuardError, check_scene, check_set


def test_pools_are_frozen_and_disjoint():
    g = exam_guard.guard()
    assert len(g["exam_pool"]) == 43 and len(g["dev_pool"]) == 125
    assert not set(g["exam_pool"]) & set(g["dev_pool"])
    assert g["revision"] == "4369cb9876214c7fbebcf552eb532380e4d287e4"
    assert g["scene_splits_sha256"].startswith("24568612f36c")


def test_scene_guard(monkeypatch):
    g = exam_guard.guard()
    with pytest.raises(ExamGuardError):
        check_scene("hssd", g["exam_pool"][0])
    check_scene("hssd", g["dev_pool"][0])  # dev pool: allowed
    check_scene("mp3d", g["exam_pool"][0])  # other datasets are not HSSD scenes
    with pytest.raises(ExamGuardError):  # sim_settings is the only way to a sensor-equipped HSSD simulator
        config.sim_settings("hssd", g["exam_pool"][-1], width=8, height=8, hfov=60)
    monkeypatch.setenv(exam_guard.UNLOCK_ENV, "not-a-listed-fingerprint")
    with pytest.raises(ExamGuardError):  # only a listed exam fingerprint unlocks (the final exam, never in 15b)
        check_scene("hssd", g["exam_pool"][0])


def test_set_guard_refuses_the_exam_fingerprint(monkeypatch):
    g = dict(exam_guard.guard())
    fp = g["exam_fingerprints"][0] if g["exam_fingerprints"] else "f" * 64  # the real one once the exam is frozen
    monkeypatch.setattr(exam_guard, "guard", lambda: {**g, "exam_fingerprints": sorted(set(g["exam_fingerprints"]) | {fp})})
    with pytest.raises(ExamGuardError):
        check_set(fp, [])
    with pytest.raises(ExamGuardError):
        check_set("0" * 64, [{"episode_id": "x", "split": "hssd", "home": g["exam_pool"][0]}])
    check_set("0" * 64, [{"episode_id": "y", "split": "hssd", "home": g["dev_pool"][0]},
                         {"episode_id": "z", "split": "mp3d", "home": "2azQ1b91cZZ"}])


def test_guard_file_lists_the_frozen_exam_fingerprint_when_frozen():
    doc = json.loads(exam_guard.GUARD_FILE.read_text())
    assert all(len(f) == 64 for f in doc["exam_fingerprints"])


def test_the_frozen_hssd_exam_set_is_refused():
    """Gate row 6: the exam set frozen in H2 (hssd/exam/FINGERPRINT, 300 episodes, 2026-11-10) is listed and refused
    by the real guard file (no monkeypatch)."""
    fp = "ebd2f8e25410824cb30fd7336e7e446e60b54bd0579b0994d9cb398af2f5d79a"
    assert exam_guard.guard()["exam_fingerprints"] == [fp]
    with pytest.raises(ExamGuardError):
        check_set(fp, [])
