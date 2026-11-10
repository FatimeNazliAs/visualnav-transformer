"""Phase 15b exam guard (kickoff §3.8, gate row 6): the HSSD exam pool is never rendered and never driven before the
final exam. One file, configs/hssd_exam_guard.json (pools fixed 2026-11-10 from hssd-hab's scene_splits.yaml at the
pinned revision; exam fingerprints added when the exam set is frozen):

- `check_scene(split, home)`: called by config.sim_settings for split "hssd" -- every sensor-equipped simulator
  (LimoSim: driving, videos, frame renders) is built through it, so an exam-pool scene raises ExamGuardError before
  any picture exists. The H2 episode generator opens scenes WITHOUT sensors (geometry only) through
  hssd_geometry.geometry_sim, which does not call it;
- `check_set(fingerprint, episodes)`: called by run_search before any run -- a set whose fingerprint is listed, or any
  episode in an exam-pool scene, raises ExamGuardError.
Allowed only after Naz unlocks the final exam: setting MAPMAD_HSSD_EXAM_UNLOCK=<the exam fingerprint> (never set in
Phase 15b). Pure Python.
"""

import json
import os
from functools import lru_cache
from typing import Any, Dict, Iterable, Optional

from mapmad_sim import config

GUARD_FILE = config.CONFIG_DIR / "hssd_exam_guard.json"
UNLOCK_ENV = "MAPMAD_HSSD_EXAM_UNLOCK"
HSSD_SPLIT = "hssd"


class ExamGuardError(RuntimeError):
    """An attempt to render or drive in the frozen HSSD exam pool."""


@lru_cache(maxsize=1)
def guard() -> Dict[str, Any]:
    doc = json.loads(GUARD_FILE.read_text())
    doc["_exam"] = frozenset(doc["exam_pool"])
    return doc


def unlocked(fingerprint: Optional[str] = None) -> bool:
    key = os.environ.get(UNLOCK_ENV, "")
    return bool(key) and key in guard()["exam_fingerprints"] and (fingerprint is None or key == fingerprint)


def check_scene(split: str, home: str) -> None:
    """Refuse a sensor-equipped simulator in an HSSD exam-pool scene."""
    if split == HSSD_SPLIT and home in guard()["_exam"] and not unlocked():
        raise ExamGuardError(f"HSSD scene {home} is in the frozen exam pool: no sensor render before the final exam")


def check_set(fingerprint: str, episodes: Iterable[Dict[str, Any]] = ()) -> None:
    """Refuse a run on the frozen exam set (by fingerprint) or on any episode in an exam-pool scene."""
    g = guard()
    if fingerprint in g["exam_fingerprints"] and not unlocked(fingerprint):
        raise ExamGuardError(f"episode set {fingerprint[:12]}... is the frozen HSSD exam set")
    for e in episodes:
        if e.get("split") == HSSD_SPLIT and e.get("home") in g["_exam"] and not unlocked(fingerprint):
            raise ExamGuardError(f"episode {e.get('episode_id')} lies in HSSD exam-pool scene {e.get('home')}")
