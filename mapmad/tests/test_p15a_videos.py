"""Phase 15a videos: the replay of a VLM-check arm never asks the VLM (p15a_videos.no_vlm_wire)."""

import sys
from collections import namedtuple
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pv15 = pytest.importorskip("p15a_videos")

Wire = namedtuple("Wire", "search_v2 extra camera")


def fake_arm_wire(table, arm, load_config, recog=None, tau=None, itm=None, vlm=None, vlm_cache=None):
    """Like search_wire.arm_wire for a VLM arm: refuses a missing server address, else returns a stop_check block."""
    if vlm is None:
        raise SystemExit(f"arm {arm} needs a VLM server (--vlm-port)")
    return Wire({"stop_check": {"vlm": {"host": vlm[0], "port": vlm[1]}}, "stop_rule": "0.45"}, {}, "pin025")


def test_no_vlm_wire_builds_without_a_server_and_drops_the_check():
    w = pv15.no_vlm_wire(fake_arm_wire)(None, "M21b_w4_d_am_vlm", None, ("recog", 5850), 0.45, None)
    assert "stop_check" not in w.search_v2 and w.search_v2["stop_rule"] == "0.45" and w.camera == "pin025"
