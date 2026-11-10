"""Client side of the simulator bridge: talks to mapmad_sim.sidecar_server over mapmad-net (see protocol.py).

    with SimClient("naz_mapmad_habitat", 5550) as sim:
        first = sim.reset(episode, hfov_deg=66.5, goal_photo=True)
        frame = sim.step(0.2, 0.0)

Needs only numpy (runs in the NoMaD container, Python 3.8).
"""

import socket
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from mapmad_bridge import protocol

EXTRAS = ("map", "grid", "goal_rect", "maps", "rule", "teacher", "timing", "dets", "vf", "amark", "vlm", "care")  # Phase 12: rule, teacher, timing; Phase 13: dets, vf; 14b-2: amark; 15a: vlm; 15b: care


@dataclass
class Frame:
    """One observation from the simulator."""

    rgb: np.ndarray  # (H, W, 3) uint8, LIMO's camera
    state: Dict[str, Any]  # position, yaw, geodesic_m, floor_below_feet_m (runner and metrics only, never the policy)
    move: Optional[Dict[str, Any]] = None  # what the last command did (None after reset)
    goal_rgb: Optional[np.ndarray] = None  # goal photo (reset only, if asked for)
    topdown: Optional[Dict[str, Any]] = None  # {"grid": bool (rows z, cols x), "origin": [x, z], "m_per_px"} (reset)
    navmesh_sha256: Optional[str] = None  # floor map of the home (reset)
    extras: Dict[str, Any] = field(default_factory=dict)  # Phase 5 outputs "map", "grid", "goal_rect"; Phase 11 "maps"


def extras_of(reply: Dict[str, Any]) -> Dict[str, Any]:
    return {k: reply[k] for k in EXTRAS if k in reply}


class SimClient:
    """Connection to one simulator server; retries while the server is still starting."""

    def __init__(self, host: str, port: int, connect_timeout_s: float = 180.0) -> None:
        deadline = time.monotonic() + connect_timeout_s
        while True:
            try:
                self.sock = socket.create_connection((host, int(port)), timeout=600)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(1.0)
        hello = self._call("hello", key=protocol.auth_key())
        if hello["version"] != protocol.PROTOCOL_VERSION:
            raise RuntimeError(f"server speaks protocol {hello['version']}, client {protocol.PROTOCOL_VERSION}")

    def _call(self, cmd: str, **kwargs: Any) -> Dict[str, Any]:
        protocol.send(self.sock, {"cmd": cmd, **kwargs})
        reply = protocol.recv(self.sock)
        if "error" in reply:
            raise RuntimeError(f"simulator server: {reply['error']}")
        return reply

    def reset(self, episode: Dict[str, Any], hfov_deg: float, goal_photo: bool, topdown_m_per_px: float = 0.05,
              outputs: Optional[Dict[str, Any]] = None, camera: Optional[Dict[str, Any]] = None) -> Frame:
        """Load the episode's home (if needed) with this camera FOV and put the robot on its start. `outputs`
        (Phase 5) asks for the map tensor / planner grid with every frame; `camera` (Phase 7) is a camera setting
        (mapmad_sim.camera_setting config dict with "name") instead of LIMO's camera (protocol.py)."""
        kwargs: Dict[str, Any] = {"outputs": outputs} if outputs else {}
        if camera is not None:
            kwargs["camera"] = camera
        r = self._call("reset", episode=episode, hfov_deg=float(hfov_deg), goal_photo=bool(goal_photo),
                       topdown_m_per_px=float(topdown_m_per_px), **kwargs)
        return Frame(rgb=r["rgb"], state=r["state"], goal_rgb=r["goal_rgb"], topdown=r["topdown"],
                     navmesh_sha256=r["navmesh_sha256"], extras=extras_of(r))

    def step(self, v: float, w: float, reverse: bool = False) -> Frame:
        """Drive (v m/s, w rad/s) for one control period (0.25 s) and observe. reverse (Phase 14a, the get-unstuck rule
        W4 only) lets v go below 0."""
        r = self._call("step", v=float(v), w=float(w), **({"reverse": True} if reverse else {}))
        return Frame(rgb=r["rgb"], state=r["state"], move=r["move"], extras=extras_of(r))

    def save_evidence(self, path: str) -> Dict[str, Any]:
        """Phase 14a: the server writes the episode's stop evidence npz to `path` (inside the simulator container)."""
        return self._call("save_evidence", path=str(path))

    def stop_check_result(self) -> Dict[str, Any]:
        """Phase 15a: the episode's VLM check summary (mapmad_sim.stop_check.VlmCheck.result: stop, counts, asks)."""
        return self._call("stop_check_result")

    def save(self, folder: str, meta: Dict[str, Any]) -> Dict[str, Any]:
        """Phase 11: the server writes the recorded search episode to `folder` (a path inside the simulator
        container, e.g. /mapmad_data/...) in the Phase 8 drive format; returns {"bytes"}."""
        return self._call("save", folder=str(folder), meta=meta)

    def close(self, shutdown_server: bool = False) -> None:
        """Leave; with shutdown_server the server process exits too."""
        try:
            self._call("close" if shutdown_server else "bye")
        finally:
            self.sock.close()

    def __enter__(self) -> "SimClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
