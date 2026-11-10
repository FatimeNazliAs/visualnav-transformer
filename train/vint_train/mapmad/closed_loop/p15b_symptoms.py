"""Phase 15b symptom metrics ("unintelligent behaviour", kickoff §3.7; definitions frozen in p15b_rules.md §5), one run
from its step log + its episode's target instances, numpy only (no GPU, no simulator):

- steps, collisions per 100 steps (a step whose move came > 1 cm short = `collided`, Habitat slides along walls: report
  next to success, VLN-Safe caution);
- first-collision distance: metres driven (sum of travelled_m) before the first collided step; runs without a
  collision -> None (their share is reported; the median is over runs with a collision);
- W4 events per run (`unstuck_events`; a stuck run = >= 1 event);
- heading flips: Phase 12's left/right direction flips per 100 turning steps (p12_score.heading_change_deg);
- revisit rate: share of steps whose 0.25 m floor cell (x, z of the robot) was already visited >= 30 steps earlier;
- path efficiency (oracle-successful runs only): start walking distance to the nearest usable view point / metres
  driven until the first entry into the success zone;
- after first sight: sight step = the first step with the simulator-truth "in view" (>= 200 px at <= 4 m) AND a
  horizontal distance <= 3 m from the robot to the nearest target-instance box; then: reached = the success zone is
  entered at or after it; steps to the zone; "away" steps = steps between sight and the zone entry (or the run's end)
  whose walking distance to the nearest view point grew by > 0.02 m (driving away from the target);
- CARE (E1 runs): share of network steps that turned in place by Safe-FOV, share with a CARE rotation != 0, mean
  |rotation| of those (degrees), mean obstacle points.
"""

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from mapmad_bridge import steplog
from vint_train.mapmad.closed_loop.p12_score import heading_change_deg

REVISIT_CELL_M = 0.25
REVISIT_GAP = 30
SIGHT_M = 3.0
AWAY_M = 0.02


def box_distance_xz(p: Sequence[float], centre: Sequence[float], size: Sequence[float]) -> float:
    """Horizontal (x, z) distance from a point to an axis-aligned box (0 inside)."""
    dx = max(abs(float(p[0]) - float(centre[0])) - float(size[0]) / 2.0, 0.0)
    dz = max(abs(float(p[2]) - float(centre[2])) - float(size[2]) / 2.0, 0.0)
    return math.hypot(dx, dz)


def revisit_rate(positions: Sequence[Sequence[float]], cell_m: float = REVISIT_CELL_M, gap: int = REVISIT_GAP) -> float:
    """Share of steps (index >= 1) whose cell was visited at a step <= t - gap."""
    first: Dict[tuple, int] = {}
    hits, n = 0, 0
    for t, p in enumerate(positions):
        c = (int(math.floor(float(p[0]) / cell_m)), int(math.floor(float(p[2]) / cell_m)))
        if t >= 1:
            n += 1
            if c in first and first[c] <= t - gap:
                hits += 1
        first.setdefault(c, t)
    return hits / n if n else 0.0


def sight_step(steps: Sequence[Dict[str, Any]], instances: Sequence[Dict[str, Any]], sight_m: float = SIGHT_M) -> Optional[int]:
    """Index into `steps` of the first in-view step within sight_m of a target-instance box; None if never."""
    for i, s in enumerate(steps):
        if s.get("in_view") and instances and min(box_distance_xz(s["position"], x["centre"], x["size"])
                                                  for x in instances) <= sight_m:
            return i
    return None


def run_symptoms(log: List[Dict[str, Any]], instances: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """One run's symptom metrics (module docstring)."""
    head, res, steps = log[0], log[-1], steplog.steps(log)
    n = len(steps)
    coll = [bool(s["collided"]) for s in steps]
    driven = np.cumsum([float(s["travelled_m"]) for s in steps]) if n else np.zeros(0)
    first_c = next((i for i, c in enumerate(coll) if c), None)
    first_coll_m = (float(driven[first_c - 1]) if first_c > 0 else 0.0) if first_c is not None else None
    succ = res.get("success_step")
    eff = None
    if res.get("success") and succ and succ > 0 and n >= succ:
        d = float(driven[succ - 1])
        start = res.get("start_vp_geodesic_m")
        eff = (float(start) / d) if (d > 0 and start is not None) else None
    k = sight_step(steps, instances)
    sight: Dict[str, Any] = {"seen": k is not None}
    if k is not None:
        t_s = int(steps[k]["step"])
        reached = bool(res.get("success")) and succ is not None and succ >= t_s
        end = (succ if reached else int(steps[-1]["step"]))
        win = [s for s in steps if t_s < int(s["step"]) <= end]
        prev = steps[k]["vp_geodesic_m"]
        away = 0
        for s in win:
            vp = s["vp_geodesic_m"]
            if vp is not None and prev is not None and vp - prev > AWAY_M:
                away += 1
            prev = vp
        sight.update(step=t_s, reached=reached, steps_to_zone=(succ - t_s) if reached else None, away=away,
                     window=len(win), away_share=(away / len(win)) if win else 0.0)
    net = [s for s in steps if "waypoint_m" in (s.get("policy") or {})]
    care = [s["policy"]["care"] for s in net if "care" in s["policy"]]
    out = {"episode_id": head["episode_id"], "home": str(head["home"]), "category": str(head["category"]), "steps": n,
           "collisions": int(sum(coll)), "coll_per_100": 100.0 * sum(coll) / n if n else 0.0,
           "first_coll_m": first_coll_m, "driven_m": float(driven[-1]) if n else 0.0,
           "w4_events": int(res.get("unstuck_events") or 0), "flips": float(heading_change_deg(log)[1]),
           "revisit": revisit_rate([head["start"]["position"]] + [s["position"] for s in steps]),
           "efficiency": eff, "oracle": bool(res.get("success")), "sight": sight, "net_steps": len(net)}
    if care:
        rot = [abs(c["rot_deg"]) for c in care if c["rot_deg"] != 0.0]
        out["care"] = {"steps": len(care), "fov_share": sum(c["fov"] for c in care) / len(care),
                       "rot_share": len(rot) / len(care), "rot_mean_deg": float(np.mean(rot)) if rot else 0.0,
                       "points_mean": float(np.mean([c["n"] for c in care]))}
    return out


def aggregate(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Arm-level symptom summary over runs (p15b_rules.md §5)."""
    if not rows:
        return {"runs": 0}
    fc = [r["first_coll_m"] for r in rows if r["first_coll_m"] is not None]
    eff = [r["efficiency"] for r in rows if r["efficiency"] is not None]
    seen = [r["sight"] for r in rows if r["sight"]["seen"]]
    reached = [s for s in seen if s["reached"]]
    out = {"runs": len(rows), "coll_per_100": float(np.mean([r["coll_per_100"] for r in rows])),
           "runs_with_collision": len(fc) / len(rows), "first_coll_median_m": float(np.median(fc)) if fc else None,
           "w4_per_run": float(np.mean([r["w4_events"] for r in rows])),
           "stuck_share": float(np.mean([r["w4_events"] > 0 for r in rows])),
           "flips": float(np.mean([r["flips"] for r in rows])), "revisit": float(np.mean([r["revisit"] for r in rows])),
           "efficiency": float(np.mean(eff)) if eff else None, "efficiency_n": len(eff),
           "sight_runs": len(seen), "sight_reached": (len(reached) / len(seen)) if seen else None,
           "sight_steps_median": float(np.median([s["steps_to_zone"] for s in reached])) if reached else None,
           "away_share": float(np.mean([s["away_share"] for s in seen])) if seen else None,
           "away_steps": float(np.mean([s["away"] for s in seen])) if seen else None}
    cares = [r["care"] for r in rows if "care" in r]
    if cares:
        tot = sum(c["steps"] for c in cares)
        out["care"] = {"fov_share": sum(c["fov_share"] * c["steps"] for c in cares) / tot,
                       "rot_share": sum(c["rot_share"] * c["steps"] for c in cares) / tot,
                       "rot_mean_deg": float(np.mean([c["rot_mean_deg"] for c in cares if c["rot_share"] > 0] or [0.0])),
                       "points_mean": float(np.mean([c["points_mean"] for c in cares]))}
    return out
