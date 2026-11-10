"""Phase 15b H2: build and freeze our HSSD ObjectNav episodes from GEOMETRY ONLY (mapmad_sim/hssd_set.py; rules
p15b_rules.md §8). No sensor, no renderer, no model ever touches an exam-pool scene here. Inside naz_mapmad_habitat,
from /app/visualnav-transformer (CPU only):

    python mapmad/scripts/p15b_hssd_episodes.py scenes --config mapmad/configs/p15b_hssd.yaml --pool exam --worker 0 --workers 6
    python mapmad/scripts/p15b_hssd_episodes.py freeze --config mapmad/configs/p15b_hssd.yaml --pool exam

- `scenes`: per pool scene (this worker's share, scene order of configs/hssd_exam_guard.json): sensor-free scene,
  LIMO floor map, instances of our categories (+ geometric view points), seeded candidate starts evaluated with the
  rules -> <out_dir>/hssd/geometry/<pool>/<scene>.json (resumes: a finished scene is skipped);
- `freeze`: every kept candidate of the pool -> hssd_set.draw (exam: seed 15501, <= 10 per scene, ~300; dev: seed
  15502, <= 2 per scene, 120) -> <out_dir>/hssd/<pool>/episodes.json (+ fingerprint, build_report.md, sha256);
  exam files are made read-only; duplicate ids -> exit 3 (automatic stop).
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import stat  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List  # noqa: E402

import numpy as np  # noqa: E402

from mapmad_sim import config  # noqa: E402
from mapmad_sim.episodes import fingerprint  # noqa: E402
from mapmad_sim.exam_guard import guard  # noqa: E402
from mapmad_sim.hssd_set import RULES, GeometryScene, HssdRules, category_table, draw, evaluate_start  # noqa: E402
from mapmad_sim.robot import hssd_semantic_id  # noqa: E402
from mapmad_sim.search_wire import camera_wire  # noqa: E402
from mapmad_sim.run_layout import RunLayout, write_text_atomic  # noqa: E402

STOP_EXIT = 3


def pool_scenes(pool: str) -> List[str]:
    return list(guard()["exam_pool" if pool == "exam" else "dev_pool"])


def one_scene(scene: str, index: int, pool: str, hc: Dict[str, Any], rules: HssdRules,
              table: Dict[str, str]) -> Dict[str, Any]:
    """Geometry, instances, view points and evaluated candidate starts of one scene. An episode's category_ids = the
    semantic ids (robot.hssd_semantic_id) of EVERY instance of its category in the scene, as HM3D's ObjectNav ids."""
    t0 = time.time()
    p = hc["pools"][pool]
    rng = np.random.default_rng(int(p["candidate_seed"]) + index)
    with GeometryScene(scene, seed=int(p["candidate_seed"]) + index) as gs:
        insts = gs.instances(table)
        for i in insts:
            i["view_points"] = gs.view_points(i, rules)
        by_cat: Dict[str, List[Dict[str, Any]]] = {}
        for i in insts:
            by_cat.setdefault(i["category"], []).append(i)
        cats = sorted(c for c, v in by_cat.items() if any(i["view_points"] for i in v))
        cats = [cats[k] for k in rng.permutation(len(cats))] if cats else []
        gs.pathfinder.seed(int(p["candidate_seed"]) + index)
        fails, kept = Counter(), []
        for n in range(int(p["candidates_per_scene"]) if cats else 0):
            cat = cats[n % len(cats)]
            start = np.array(gs.pathfinder.get_random_navigable_point(), dtype=np.float64)
            yaw = float(rng.uniform(-math.pi, math.pi))
            usable = [i for i in by_cat[cat] if i["view_points"]]
            r = evaluate_start(gs, start, cat, usable, rules)
            if r["first_fail"]:
                fails[r["first_fail"]] += 1
                continue
            vps = [vp for i in usable for vp in i["view_points"] if abs(vp[1] - start[1]) <= rules.same_storey_dy_m]
            near = min(vps, key=lambda v: gs.geodesic(start, [v]))
            kept.append({
                "episode_id": f"{p['id_prefix']}-{scene}-{cat}-g{n:03d}", "type": f"hssd_{pool}", "split": "hssd",
                "home": scene, "start_position": [round(float(v), 5) for v in start], "start_yaw": round(yaw, 4),
                "start_geodesic_m": round(float(r["geodesic_m"]), 4), "distance_bin": int(r["distance_bin"]),
                "navmesh_sha256": gs.navmesh_sha256,
                "target": {"category": cat, "category_ids": sorted(hssd_semantic_id(i["object_id"]) for i in by_cat[cat]),
                           "instances": [{k: i[k] for k in ("object_id", "centre", "size", "view_points")} for i in usable],
                           "view_points": [vp for i in usable for vp in i["view_points"]], "point": near}})
        return {"scene": scene, "pool": pool, "navmesh_sha256": gs.navmesh_sha256, "seconds": round(time.time() - t0, 1),
                "instances": [{k: i[k] for k in ("object_id", "hash", "category", "centre", "size", "support")} | {"n_vp": len(i["view_points"])}
                              for i in insts],
                "categories_usable": cats, "fails": dict(fails), "kept": kept}


def cmd_scenes(args) -> None:
    lay = RunLayout.load(args.config)
    hc = lay.cfg["hssd"]
    rules = HssdRules.from_config(hc["rules"], camera=camera_wire(lay.cfg["camera"]))
    table = category_table(config.paths()["hssd_scenes"] / "metadata" / "hssd_obj_semantics_condensed.csv")
    out = lay.base / "hssd" / "geometry" / args.pool
    out.mkdir(parents=True, exist_ok=True)
    scenes = pool_scenes(args.pool)
    if args.limit:
        scenes = scenes[:args.limit]
    for k, scene in enumerate(scenes):
        if k % args.workers != args.worker or (out / f"{scene}.json").exists():
            continue
        try:
            res = one_scene(scene, k, args.pool, hc, rules, table)
        except Exception as e:  # a scene that cannot be opened is reported, never silently dropped
            res = {"scene": scene, "pool": args.pool, "error": f"{type(e).__name__}: {e}"[:400], "kept": []}
        write_text_atomic(out / f"{scene}.json", json.dumps(res) + "\n")
        print(f"[{time.strftime('%H:%M:%S')}] {args.pool} {scene}: {len(res.get('instances', []))} instances, "
              f"{len(res['kept'])} kept, fails {res.get('fails')}{' ERROR ' + res['error'] if 'error' in res else ''}",
              flush=True)


def cmd_freeze(args) -> None:
    lay = RunLayout.load(args.config)
    hc = lay.cfg["hssd"]
    p = hc["pools"][args.pool]
    src = lay.base / "hssd" / "geometry" / args.pool
    docs = [json.loads(f.read_text()) for f in sorted(src.glob("*.json"))]
    missing = sorted(set(pool_scenes(args.pool)) - {d["scene"] for d in docs})
    if missing and not args.allow_missing:
        raise SystemExit(f"{len(missing)} {args.pool} scenes have no geometry yet: {missing[:5]}")
    cands = [e for d in docs for e in d["kept"]]
    ids = [e["episode_id"] for e in cands]
    if len(ids) != len(set(ids)):
        print("duplicate candidate ids -> automatic stop", flush=True)
        raise SystemExit(STOP_EXIT)
    eps, rep = draw(cands, int(p["total"]), int(p["per_scene"]), int(p["draw_seed"]))
    fp = fingerprint(eps)
    folder = lay.base / "hssd" / args.pool
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / "episodes.json"
    if f.exists():
        old = json.loads(f.read_text())
        if old["fingerprint"] == fp:
            print(f"{args.pool}: already frozen, same fingerprint {fp[:12]}", flush=True)
            return
        raise SystemExit(f"{f} exists with another fingerprint ({old['fingerprint'][:12]}): never overwritten")
    fails = Counter()
    for d in docs:
        fails.update(d.get("fails") or {})
    doc = {"fingerprint": fp, "set": f"hssd_{args.pool}", "pool": args.pool, "seed": int(p["draw_seed"]),
           "dataset": "hssd/hssd-hab@4369cb9876214c7fbebcf552eb532380e4d287e4", "rules": "p15b_rules.md §8",
           "report": rep, "episodes": eps}
    write_text_atomic(f, json.dumps(doc, indent=1) + "\n")
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    (folder / "episodes.sha256").write_text(f"{sha}  episodes.json\n")
    (folder / "FINGERPRINT").write_text(fp + "\n")
    errs = [d["scene"] for d in docs if "error" in d]
    md = [f"# HSSD {args.pool} set (frozen {time.strftime('%Y-%m-%d %H:%M')}; geometry only, no render)", "",
          f"- episodes {rep['total']} (aim {rep['aim']}), scenes used {rep['scenes']} of {len(docs)} (max {rep['per_scene_max']} per scene)",
          f"- fingerprint `{fp}`; episodes.json sha256 `{sha}`",
          f"- categories {rep['category']}; distance bins {rep['bins']} (0: 3-6, 1: 6-10, 2: 10-15 m)",
          f"- candidates kept {len(cands)}; first failing rule counts {dict(fails)} (order {RULES})",
          f"- scenes that could not be opened: {errs or 'none'}; scenes without geometry: {missing or 'none'}"]
    (folder / "build_report.md").write_text("\n".join(md) + "\n")
    if args.pool == "exam":  # frozen read-only (kickoff §3.8)
        for g in (f, folder / "episodes.sha256", folder / "FINGERPRINT", folder / "build_report.md"):
            g.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print("\n".join(md), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("scenes", "freeze"):
        s = sub.add_parser(name)
        s.add_argument("--config", type=Path, required=True)
        s.add_argument("--pool", choices=("exam", "dev"), required=True)
        if name == "scenes":
            s.add_argument("--worker", type=int, default=0)
            s.add_argument("--workers", type=int, default=1)
            s.add_argument("--limit", type=int, default=0, help="DRY: the first N scenes only")
        else:
            s.add_argument("--allow-missing", action="store_true", help="DRY only")
    a = ap.parse_args()
    {"scenes": cmd_scenes, "freeze": cmd_freeze}[a.cmd](a)


if __name__ == "__main__":
    main()
