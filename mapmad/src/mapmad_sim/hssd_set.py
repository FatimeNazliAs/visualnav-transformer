"""Phase 15b H2: our own ObjectNav episodes in HSSD (hssd-hab @ 4369cb98), built from GEOMETRY ONLY -- no sensor,
no renderer, no model (p15b_rules.md §8). The exam pool (official val scenes) is opened only here, without sensors;
every sensor-equipped simulator goes through config.sim_settings, whose exam guard refuses those scenes.

- `GeometryScene(scene)`: habitat-sim with `create_renderer=False`, no physics, an agent with NO sensor; LIMO's floor
  map rebuilt with robot_limo.yaml's navmesh settings + include_static_objects (robot.floor_map_navmesh("hssd"), the
  same LimoSim uses for split "hssd", so the episodes' navmesh_sha256 matches a later drive);
- `category_table(csv)`: object template hash -> our category (CATEGORY_NAMES, unambiguous primary names only);
- `GeometryScene.instances(table)`: the scene's object instances of our categories with their world boxes;
- view points: Phase 13's grid recipe (mp3d_goals.grid_candidates: 0.1 m grid within 1.0 m of the box, snapped
  <= 0.05 m, not above the box centre, <= 2.0 m below its bottom) + geometry instead of the render (rules v2): a
  floor-level line test AND the camera test (`CameraView.visible_span`: >= min_visible_m of the box's height inside
  the pin025 camera's vertical field of view at the box's distance, above the sight line over the near edge of the
  object it stands on when that support is higher than the camera; dev renders: `mapmad/scripts/p15b_hssd_episodes.py
  vpcheck`);
- starts: seeded floor-map points, uniform heading, category round-robin; rules no_reachable_instance / other_storey,
  instance_visible (floor-level line proxy), distance (3-15 m);
- `draw`: per-bin quotas, category quotas from exam B's shares, a cap per scene; `freeze`: episodes.json + fingerprint.
"""

import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mapmad_sim import config
from mapmad_sim.mp3d_goals import VpRule, box_distance_xz, grid_candidates

CATEGORY_NAMES: Dict[str, Tuple[str, ...]] = {  # p15b_rules.md §8 (primary category column)
    "chair": ("chair", "office_chair", "rocking_chair"),
    "sofa": ("couch", "l-shaped_sofa"),
    "bed": ("bed", "bed_small", "children_bed"),
    "toilet": ("toilet",),
    "tv_monitor": ("tv", "led_tv", "wall_tv"),
    "plant": ("plant", "potted_plant", "decorative_plant", "bonsai_tree"),
}
EXAM_B_SHARES = {"toilet": 77, "chair": 74, "bed": 43, "sofa": 42, "plant": 39, "tv_monitor": 16}  # of 291
BINS_M = (3.0, 6.0, 10.0, 15.0)
RULES = ("no_reachable_instance", "other_storey", "instance_visible", "distance")


@dataclass(frozen=True)
class CameraView:
    """The drive camera's vertical view for the geometric visibility test (camera_fair.yaml = pin025)."""

    height_m: float = 0.25
    pitch_deg: float = -2.0
    vfov_deg: float = 52.369
    min_visible_m: float = 0.05

    @classmethod
    def from_camera(cls, cam: Dict[str, Any], min_visible_m: float) -> "CameraView":
        """From a camera setting dict (height_m, pitch_deg, hfov_deg, resolution [w, h]; pinhole)."""
        w, h = (float(v) for v in cam["resolution"])
        vfov = 2.0 * math.degrees(math.atan(math.tan(math.radians(float(cam["hfov_deg"]) / 2.0)) * h / w))
        return cls(float(cam["height_m"]), float(cam["pitch_deg"]), round(vfov, 3), float(min_visible_m))

    def visible_span(self, floor_y: float, dist_m: float, bottom: float, top: float,
                     support: Optional[Tuple[float, float]] = None) -> float:
        """Metres of the box's height [bottom, top] (world y) the camera at floor_y + height_m can see at horizontal
        distance dist_m: inside the vertical field of view, and above the sight line over the near edge of the
        support (support = (its top y, horizontal distance to its near edge)) when that edge is higher than the
        camera and nearer than the box."""
        eye = floor_y + self.height_m
        half = math.radians(self.vfov_deg / 2.0)
        pitch = math.radians(self.pitch_deg)
        d = max(dist_m, 1e-3)
        lo, hi = eye + d * math.tan(pitch - half), eye + d * math.tan(pitch + half)
        if support is not None:
            s_top, s_dist = support
            if s_top > eye and 0.0 < s_dist < d:
                lo = max(lo, eye + (s_top - eye) * d / s_dist)
        return max(0.0, min(top, hi) - max(bottom, lo))


@dataclass(frozen=True)
class HssdRules:
    """Config `hssd` block (p15b_hssd.yaml)."""

    vp: VpRule
    same_storey_dy_m: float = 0.5
    visible_m: float = 4.0
    line_stop_m: float = 0.6
    line_tol_m: float = 0.05
    distance_m: Tuple[float, float] = (3.0, 15.0)
    camera: Optional[CameraView] = None  # None = floor line test only (rules v1)

    @classmethod
    def from_config(cls, c: Dict[str, Any], camera: Optional[Dict[str, Any]] = None) -> "HssdRules":
        """The config's hssd.rules block; `camera` (a camera setting dict) enables the camera test (rules v2)."""
        cam = CameraView.from_camera(camera, float(c["camera_min_visible_m"])) if camera is not None else None
        return cls(VpRule.from_config(c["view_points"]), float(c["same_storey_dy_m"]), float(c["visible_m"]),
                   float(c["line_stop_m"]), float(c["line_tol_m"]), tuple(c["distance_m"]), cam)


def category_table(csv_path: Path) -> Dict[str, str]:
    """Object template hash -> our category, from metadata/hssd_obj_semantics_condensed.csv (primary category)."""
    name_to_cat = {n: c for c, names in CATEGORY_NAMES.items() for n in names}
    out = {}
    with open(csv_path, newline="") as f:
        rows = csv.reader(f)
        next(rows)
        for r in rows:
            if len(r) > 4 and r[4].strip() in name_to_cat:
                out[r[0].strip()] = name_to_cat[r[4].strip()]
    return out


def template_hash(handle: str) -> str:
    """The object hash of a template / instance handle ('.../objects/a/abc123.object_config.json', 'abc123_:0000')."""
    base = Path(handle).name.split(".")[0]
    return re.split(r"_:|_part_", base)[0]


class GeometryScene:
    """One HSSD scene WITHOUT sensors or renderer (module docstring). Use as a context manager."""

    def __init__(self, scene: str, seed: int = 0) -> None:
        import habitat_sim

        from mapmad_sim.robot import floor_map_navmesh, navmesh_settings, navmesh_sha256

        sc = habitat_sim.SimulatorConfiguration()
        sc.scene_id = scene
        sc.scene_dataset_config_file = str(config.hssd_dataset_config())
        sc.create_renderer = False
        sc.enable_physics = False
        sc.load_semantic_mesh = False
        sc.random_seed = seed
        agent = habitat_sim.agent.AgentConfiguration()
        agent.sensor_specifications = []  # geometry only: no picture can exist
        self.sim = habitat_sim.Simulator(habitat_sim.Configuration(sc, [agent]))
        assert not self.sim._sensors, "a geometry scene must have no sensor"
        self.scene = scene
        self.pathfinder = self.sim.pathfinder
        nav = floor_map_navmesh("hssd", config.robot()["navmesh"])
        if not self.sim.recompute_navmesh(self.pathfinder, navmesh_settings(nav)):
            raise RuntimeError(f"{scene}: navmesh recompute failed")
        self.navmesh_sha256 = navmesh_sha256(self.pathfinder)

    def close(self) -> None:
        self.sim.close()

    def __enter__(self) -> "GeometryScene":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def boxes(self) -> List[Dict[str, Any]]:
        """Every rigid object's world box: {object_id, handle, hash, lo, hi} (cached; handle order)."""
        if getattr(self, "_boxes", None) is None:
            import habitat_sim

            mgr = self.sim.get_rigid_object_manager()
            self._boxes = []
            for handle in sorted(mgr.get_object_handles()):
                obj = mgr.get_object_by_handle(handle)
                node = obj.root_scene_node
                bb = habitat_sim.geo.get_transformed_bb(node.cumulative_bb, node.absolute_transformation())
                lo, hi = np.asarray(bb.min, np.float64), np.asarray(bb.max, np.float64)
                if not (np.isfinite(lo).all() and np.isfinite(hi).all()) or np.any(hi - lo <= 0):
                    continue
                self._boxes.append({"object_id": int(obj.object_id), "handle": handle,
                                    "hash": template_hash(obj.creation_attributes.handle), "lo": lo, "hi": hi})
        return self._boxes

    def instances(self, table: Dict[str, str]) -> List[Dict[str, Any]]:
        """Object instances of our categories: {object_id, handle, hash, category, centre, size} (world box)."""
        out = []
        for b in self.boxes():
            cat = table.get(b["hash"])
            if cat is None:
                continue
            out.append({"object_id": b["object_id"], "handle": b["handle"], "hash": b["hash"], "category": cat,
                        "centre": [round(float(v), 5) for v in (b["lo"] + b["hi"]) / 2.0],
                        "size": [round(float(v), 5) for v in b["hi"] - b["lo"]],
                        "support": self.support(b["object_id"], b["lo"], b["hi"])})
        return out

    def support(self, object_id: int, lo: np.ndarray, hi: np.ndarray, gap_m: float = 0.1) -> Optional[Dict[str, Any]]:
        """The object this box stands on: another object whose top is within gap_m below .. 0.05 m above the box's
        bottom and whose footprint holds the box's centre (the highest one); None = the floor / wall / stage."""
        cx, cz = (lo[0] + hi[0]) / 2.0, (lo[2] + hi[2]) / 2.0
        best = None
        for b in self.boxes():
            if b["object_id"] == object_id or not lo[1] - gap_m <= b["hi"][1] <= lo[1] + 0.05:
                continue
            if b["lo"][0] <= cx <= b["hi"][0] and b["lo"][2] <= cz <= b["hi"][2] and \
                    (best is None or b["hi"][1] > best["hi"][1]):
                best = b
        if best is None:
            return None
        return {"object_id": best["object_id"], "centre": [round(float(v), 5) for v in (best["lo"] + best["hi"]) / 2.0],
                "size": [round(float(v), 5) for v in best["hi"] - best["lo"]]}

    # --- floor-level geometry ------------------------------------------------------------------------------------
    def snap(self, p: Sequence[float]) -> np.ndarray:
        return np.array(self.pathfinder.snap_point(np.asarray(p, np.float32)), dtype=np.float64)

    def line_clear(self, a: Sequence[float], b: Sequence[float], tol: float) -> bool:
        """The straight floor-level segment a -> b stays on the floor map (try_step_no_sliding reaches b)."""
        end = np.array(self.pathfinder.try_step_no_sliding(np.asarray(a, np.float32), np.asarray(b, np.float32)))
        return bool(math.hypot(end[0] - b[0], end[2] - b[2]) <= tol)

    def geodesic(self, a: Sequence[float], ends: Sequence[Sequence[float]]) -> float:
        import habitat_sim

        if not len(ends):
            return math.inf
        p = habitat_sim.MultiGoalShortestPath()
        p.requested_start = np.asarray(a, np.float32)
        p.requested_ends = [np.asarray(e, np.float32) for e in ends]
        return float(p.geodesic_distance) if self.pathfinder.find_path(p) else math.inf

    def view_points(self, inst: Dict[str, Any], rules: HssdRules) -> List[List[float]]:
        """Geometric view points of one instance (module docstring), grid order."""
        centre, size = np.asarray(inst["centre"]), np.asarray(inst["size"])
        bottom = centre[1] - size[1] / 2.0
        out, seen = [], set()
        for g in grid_candidates(centre, size, rules.vp):
            s = self.snap(g)
            if not np.isfinite(s).all() or math.hypot(s[0] - g[0], s[2] - g[2]) > rules.vp.snap_m:
                continue
            if not bottom - rules.vp.below_m <= s[1] <= centre[1]:
                continue
            key = tuple(np.round(s, 3))
            if key in seen:
                continue
            seen.add(key)
            if self.sees(s, centre, size, rules) and camera_sees(s, inst, rules):
                out.append([round(float(v), 5) for v in s])
        return out

    def sees(self, p: np.ndarray, centre: np.ndarray, size: np.ndarray, rules: HssdRules) -> bool:
        """Floor-level line proxy for "the box is visible from p": the segment toward the box centre is floor-clear
        until line_stop_m from the box (or p is already that close)."""
        d = box_distance_xz(p, centre, size)
        if d <= rules.line_stop_m:
            return True
        direction = np.array([centre[0] - p[0], 0.0, centre[2] - p[2]])
        direction /= max(np.linalg.norm(direction), 1e-9)
        target = p + direction * (d - rules.line_stop_m)
        return self.line_clear(p, target, rules.line_tol_m)


def camera_sees(p: Sequence[float], inst: Dict[str, Any], rules: HssdRules) -> bool:
    """The camera test of rules v2 (CameraView.visible_span >= min_visible_m) at floor point p; True without a camera
    rule (v1). Distance = to the box centre (horizontal); support edge = the support box's nearest point."""
    if rules.camera is None:
        return True
    centre, size = np.asarray(inst["centre"], np.float64), np.asarray(inst["size"], np.float64)
    p = np.asarray(p, np.float64)
    sup = inst.get("support")
    s = None
    if sup is not None:
        sc, ss = np.asarray(sup["centre"], np.float64), np.asarray(sup["size"], np.float64)
        s = (float(sc[1] + ss[1] / 2.0), float(box_distance_xz(p, sc, ss)))
    span = rules.camera.visible_span(float(p[1]), math.hypot(centre[0] - p[0], centre[2] - p[2]),
                                     float(centre[1] - size[1] / 2.0), float(centre[1] + size[1] / 2.0), s)
    return span >= rules.camera.min_visible_m


def distance_bin(d: float) -> Optional[int]:
    for k in range(len(BINS_M) - 1):
        if BINS_M[k] <= d < BINS_M[k + 1] or (k == len(BINS_M) - 2 and d == BINS_M[-1]):
            return k
    return None


def evaluate_start(gs: GeometryScene, start: np.ndarray, category: str, insts: List[Dict[str, Any]],
                   rules: HssdRules) -> Dict[str, Any]:
    """Rules in order (first failing counted): no_reachable_instance, other_storey, instance_visible, distance."""
    same = [vp for i in insts for vp in i["view_points"] if abs(vp[1] - start[1]) <= rules.same_storey_dy_m]
    every = [vp for i in insts for vp in i["view_points"]]
    if not np.isfinite(gs.geodesic(start, every)):
        return {"first_fail": "no_reachable_instance"}
    geo = gs.geodesic(start, same)
    if not np.isfinite(geo):
        return {"first_fail": "other_storey"}
    for i in insts:
        for vp in i["view_points"]:
            if math.hypot(vp[0] - start[0], vp[2] - start[2]) <= rules.visible_m and \
                    gs.line_clear(start, vp, rules.line_tol_m):
                return {"first_fail": "instance_visible"}
    if not rules.distance_m[0] <= geo <= rules.distance_m[1]:
        return {"first_fail": "distance", "geodesic_m": geo}
    return {"first_fail": None, "geodesic_m": geo, "distance_bin": distance_bin(geo)}


def draw(cands: List[Dict[str, Any]], total: int, per_scene: int, seed: int,
         shares: Dict[str, int] = EXAM_B_SHARES) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Seeded draw (p15b_rules.md §8): equal bin quotas, category quotas ∝ exam B's shares inside each bin; a cap per
    scene; shortfalls go to the categories with the largest remaining deficit, then to any. -> (episodes, report)."""
    rng = np.random.default_rng(seed)
    order = [cands[i] for i in rng.permutation(len(cands))]
    nb = len(BINS_M) - 1
    tot_share = sum(shares.values())
    want = {(b, c): total / nb * s / tot_share for b in range(nb) for c, s in shares.items()}
    quota = {k: int(math.floor(v)) for k, v in want.items()}
    rest = total - sum(quota.values())
    for k in sorted(want, key=lambda k: -(want[k] - quota[k]))[:rest]:
        quota[k] += 1
    taken: List[Dict[str, Any]] = []
    used, per_home = set(), Counter()

    def take(e: Dict[str, Any]) -> None:
        taken.append(e)
        used.add(e["episode_id"])
        per_home[e["home"]] += 1

    for e in order:  # pass 1: the (bin, category) quotas
        k = (e["distance_bin"], e["target"]["category"])
        if quota.get(k, 0) > 0 and per_home[e["home"]] < per_scene:
            take(e)
            quota[k] -= 1
    for b in range(nb):  # pass 2: a bin's shortfall -> the categories with the largest remaining deficit in it
        need = sum(v for (bb, _), v in quota.items() if bb == b)
        deficit = Counter({c: shares[c] * total / tot_share - sum(1 for t in taken if t["target"]["category"] == c)
                           for c in shares})
        for c, _ in deficit.most_common():
            for e in order:
                if need <= 0:
                    break
                if e["episode_id"] in used or e["distance_bin"] != b or e["target"]["category"] != c \
                        or per_home[e["home"]] >= per_scene:
                    continue
                take(e)
                need -= 1
    for e in order:  # pass 3: still short -> any bin, any category
        if len(taken) >= total:
            break
        if e["episode_id"] not in used and per_home[e["home"]] < per_scene:
            take(e)
    taken.sort(key=lambda e: e["episode_id"])
    rep = {"total": len(taken), "aim": total, "candidates": len(cands),
           "category": dict(Counter(e["target"]["category"] for e in taken)),
           "bins": dict(Counter(e["distance_bin"] for e in taken)), "scenes": len(per_home),
           "per_scene_max": max(per_home.values()) if per_home else 0}
    return taken, rep


__all__ = ["CATEGORY_NAMES", "EXAM_B_SHARES", "CameraView", "HssdRules", "camera_sees", "GeometryScene", "category_table", "template_hash",
           "evaluate_start", "draw", "distance_bin", "RULES"]
