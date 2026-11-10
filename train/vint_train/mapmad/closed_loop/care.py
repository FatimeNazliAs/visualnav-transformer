"""Phase 15b CARE switch, policy side (kickoff §3.3; Kim et al., CoRL 2025, arXiv 2506.03834; code
github.com/airlab-sogang/CARE @ fc916451: deployment/src/navigate_care.py `compute_repulsive_force`,
`apply_repulsive_forces_to_trajectories`; pd_controller.py `_pd_control` with `--control care`).

Per network step, on the paths the network sampled (the obstacle points come from the simulator: mapmad_sim/
care_sensor.py, `extras["care"]["points"]`, x forward / y left, metres):
1. repulsion at a waypoint p (paper Eq. 1 with the code's sign and cut-off):
   F(p) = sum over obstacles o with 1e-6 <= |p - o| <= influence_m of (1 / |p - o|^3) * (p - o) / |p - o|;
2. per sampled path: k* = the waypoint with the largest |F| (paper Eq. 2; first one on ties; all zero -> no turn);
   theta = clip(atan2(F_y(p_k*), F_x(p_k*)), -clip_rad, clip_rad) (pi / 4); the WHOLE path is rotated by theta
   (2D rotation [[c, -s], [s, c]]); no obstacle points -> paths unchanged;
3. the arm's usual path (P*: path 0, its usual waypoint) is executed through NoMaD's pd_controller; then Safe-FOV:
   the heading to that waypoint (pd_controller's arctan(dy / dx)) beyond fov_rad (pi / 6) -> v = 0 (turn in place,
   w unchanged). Applied on every network step, as the published controller does.
Not ported (logged in p15b_rules.md): the code's choice of the sample closest in angle to the last waypoint (we keep
P*'s path 0, as paper App. B.5 says), its mixed units after rotation (we rotate in metres), its 0.8 rad/s turn limit
(LIMO's 0.4 rad/s stays). W4 and A-mark drive without the network, so CARE never touches their steps.
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-8


@dataclass(frozen=True)
class CareSpec:
    """Config `switches.care.steer` (p15b_care.yaml): CARE's constants."""

    influence_m: float = 1.0  # code: compute_repulsive_force(influence_range=1.0)
    clip_rad: float = math.pi / 4  # paper Table 6 / code: +-pi/4
    fov_rad: float = math.pi / 6  # paper Table 6 / code: np.deg2rad(30)

    @classmethod
    def from_config(cls, d: Dict[str, Any]) -> "CareSpec":
        return cls(float(d["influence_m"]), math.radians(float(d["clip_deg"])), math.radians(float(d["fov_deg"])))


def repulsion(point: np.ndarray, obstacles: np.ndarray, influence_m: float) -> np.ndarray:
    """CARE's repulsive force at one point (module docstring, step 1)."""
    if not len(obstacles):
        return np.zeros(2)
    vec = np.asarray(point, np.float64)[None, :] - obstacles
    dist = np.linalg.norm(vec, axis=1)
    ok = (dist >= 1e-6) & (dist <= influence_m)
    if not ok.any():
        return np.zeros(2)
    v, d = vec[ok], dist[ok][:, None]
    return ((1.0 / d ** 3) * (v / d)).sum(axis=0)


def rotate_paths(paths_m: np.ndarray, obstacles: np.ndarray, spec: CareSpec) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rotated paths (S, L, 2) in metres, angle per path (S,), force at k* per path (S, 2)) -- step 2."""
    paths_m = np.asarray(paths_m, np.float64)
    n = paths_m.shape[0]
    angles, forces = np.zeros(n), np.zeros((n, 2))
    if not len(obstacles):
        return paths_m.copy(), angles, forces
    out = paths_m.copy()
    for i in range(n):
        f = np.array([repulsion(p, obstacles, spec.influence_m) for p in paths_m[i]])
        mags = np.linalg.norm(f, axis=1)
        k = int(np.argmax(mags))
        if mags[k] <= 0.0:
            continue
        forces[i] = f[k]
        th = float(np.clip(math.atan2(f[k][1], f[k][0]), -spec.clip_rad, spec.clip_rad))
        angles[i] = th
        c, s = math.cos(th), math.sin(th)
        out[i] = paths_m[i] @ np.array([[c, -s], [s, c]]).T
    return out, angles, forces


def heading(waypoint: Sequence[float]) -> float:
    """pd_controller's desired yaw for a 2D waypoint: arctan(dy / dx), or +-pi/2 when dx ~ 0."""
    dx, dy = float(waypoint[0]), float(waypoint[1])
    if abs(dx) < EPS:
        return math.copysign(math.pi / 2, dy) if dy != 0 else 0.0
    return math.atan(dy / dx)


class CareDriver:
    """CARE for one policy: `paths` before the waypoint is chosen, `command` after the controller."""

    def __init__(self, spec: CareSpec) -> None:
        self.spec = spec

    def paths(self, paths: np.ndarray, metres_per_unit: float, extras: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Rotated paths in the network's own units (rotation is linear) + this step's CARE record."""
        pts = (extras.get("care") or {}).get("points")
        if pts is None:
            raise RuntimeError("CARE is on but the simulator sent no obstacle points (search_v2 'care')")
        obs = np.asarray(pts, np.float64).reshape(-1, 2)
        _, angles, forces = rotate_paths(np.asarray(paths, np.float64) * metres_per_unit, obs, self.spec)
        out = np.array(paths, copy=True)  # the angle comes from metres; the rotation (linear) acts in the network's
        for i, th in enumerate(angles):   # own units, so a path CARE does not turn stays bit for bit the same
            if th != 0.0:
                c, s = math.cos(th), math.sin(th)
                out[i] = (np.asarray(paths[i], np.float64) @ np.array([[c, -s], [s, c]]).T).astype(out.dtype)
        return out, {"n": int(len(obs)), "angles": angles, "forces": forces}

    def command(self, v: float, w: float, waypoint: np.ndarray, rec: Dict[str, Any], k: int) -> Tuple[float, float, Dict[str, Any]]:
        """Safe-FOV on the executed waypoint; -> (v, w, the step log's `care` info)."""
        fov = abs(heading(waypoint)) > self.spec.fov_rad
        info = {"n": rec["n"], "rot_deg": round(math.degrees(float(rec["angles"][k])), 3),
                "force": [round(float(x), 4) for x in rec["forces"][k]], "fov": bool(fov)}
        return (0.0 if fov else v), w, info


def care_driver(cfg: Optional[Dict[str, Any]]) -> Optional[CareDriver]:
    return None if cfg is None else CareDriver(CareSpec.from_config(cfg))
