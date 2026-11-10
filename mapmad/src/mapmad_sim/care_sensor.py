"""Phase 15b CARE switch, simulator side (kickoff §3.3; Kim et al., CoRL 2025, arXiv 2506.03834; code
github.com/airlab-sogang/CARE @ fc916451, deployment/src/navigate_care.py `_image_cb` + `_update_top_view_and_obstacles`):
the local obstacle points CARE repels the network's waypoints from, built from the CURRENT depth frame only.

Per frame (search_v2 setting `care`, absent = nothing is computed and no reply changes):
1. depth -> camera points (depth_map.camera_points: the simulator's metric depth camera, the one our map uses; the
   paper uses UniDepthV2 on RGB -- a logged deviation), pixels with 0 < depth <= range_m (CARE `Z <= proximity_threshold`);
2. obstacle points = points whose height above the real floor lies in band_m (our map's obstacle band, 0.05-0.55 m:
   floor and ceiling out; CARE filters `Y >= -0.05` in the camera frame, which keeps the floor of a rendered depth
   picture -- a logged deviation; the map layers themselves are NOT used, so maps shown / hidden see the same points);
3. each point in the camera's heading frame: forward f (horizontal, along the camera's heading) and left l; then
   CARE's depth offset f' = max(f - margin_m, 0.001) (CARE `safety_margin`);
4. CARE's top view: lateral window |l| <= range_m / 2, 0 < f' <= range_m; one obstacle per lateral column of
   column_m (the kickoff's 0.05 m cell; CARE samples one 1-px column every 5 px): the point with the smallest f'.
Output: [[f', l], ...] in metres (x forward, y left: CARE's x_local = Z, y_local = -X), sorted by column, rounded to
1e-4 m (the reply stays JSON-deterministic). The NoMaD side (vint_train/mapmad/closed_loop/care.py) does the repulsion.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from mapmad_sim.depth_map import camera_points


@dataclass(frozen=True)
class CareSensorSpec:
    """Config `switches.care.sensor` (p15b_care.yaml)."""

    range_m: float = 1.2  # CARE tau_z of its TurtleBot4 profile = the kickoff's range
    column_m: float = 0.05  # one obstacle per lateral column (kickoff: cell 0.05 m)
    margin_m: float = 0.2  # CARE depth offset of the tau_z = 1.2 m profile (TurtleBot4)
    band_m: Tuple[float, float] = (0.05, 0.55)  # obstacle heights above the real floor (our map's band)

    @classmethod
    def from_wire(cls, d: Dict[str, Any]) -> "CareSensorSpec":
        return cls(float(d["range_m"]), float(d["column_m"]), float(d["margin_m"]),
                   (float(d["band_m"][0]), float(d["band_m"][1])))

    def wire(self) -> Dict[str, Any]:
        return {"range_m": self.range_m, "column_m": self.column_m, "margin_m": self.margin_m,
                "band_m": list(self.band_m)}


def heading_frame(cam_to_world: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(camera position, horizontal forward unit, horizontal left unit) in Habitat world coordinates (y up)."""
    m = np.asarray(cam_to_world, dtype=np.float64)
    fwd = -m[:3, 2]  # the camera looks along its -z
    fwd = np.array([fwd[0], 0.0, fwd[2]])
    fwd /= np.linalg.norm(fwd)
    left = np.array([fwd[2], 0.0, -fwd[0]])  # forward rotated +90 deg about +y
    return m[:3, 3], fwd, left


def obstacle_points(depth: np.ndarray, hfov_deg: float, cam_to_world: np.ndarray, floor_y: float,
                    spec: CareSensorSpec) -> List[List[float]]:
    """CARE's local obstacle points of one depth frame (module docstring)."""
    pts, _ = camera_points(depth, hfov_deg, spec.range_m)
    if not len(pts):
        return []
    m = np.asarray(cam_to_world, dtype=np.float64)
    world = pts @ m[:3, :3].T + m[:3, 3]
    height = world[:, 1] - float(floor_y)
    keep = (height >= spec.band_m[0]) & (height <= spec.band_m[1])
    if not keep.any():
        return []
    pos, fwd, left = heading_frame(m)
    d = world[keep] - pos
    f = np.maximum(d @ fwd - spec.margin_m, 1e-3)
    lat = d @ left
    half = spec.range_m / 2.0
    ok = (np.abs(lat) <= half) & (f <= spec.range_m)
    f, lat = f[ok], lat[ok]
    if not len(f):
        return []
    col = np.floor((lat + half) / spec.column_m).astype(np.int64)
    out: List[List[float]] = []
    for c in np.unique(col):
        idx = np.flatnonzero(col == c)
        j = idx[np.argmin(f[idx])]
        out.append([round(float(f[j]), 4), round(float(lat[j]), 4)])
    return out


def as_array(points: Sequence[Sequence[float]]) -> np.ndarray:
    return np.asarray(points, dtype=np.float64).reshape(-1, 2)
