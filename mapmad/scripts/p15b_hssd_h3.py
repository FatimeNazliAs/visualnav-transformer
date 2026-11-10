"""Phase 15b H3 (report only, DEV POOL ONLY; p15b_rules.md §8): the FT YOLOE detector's domain shift on HSSD renders.
Inside naz_mapmad_habitat, from /app/visualnav-transformer (the exam guard refuses every exam-pool scene here, since
every frame comes from a LimoSim built through config.sim_settings):

    python mapmad/scripts/p15b_hssd_h3.py frames --config mapmad/configs/p15b_hssd.yaml --gpu 1 --recog-port 5881 \
        --worker 0 --workers 4
    python mapmad/scripts/p15b_hssd_h3.py score --config mapmad/configs/p15b_hssd.yaml

- frames: `frames` (2,000) poses drawn with frame_seed (15503): a dev-pool scene (uniform), a random LIMO floor-map
  point, a uniform heading; pin025 camera (RGB + depth + semantic). Per frame and category: truth instances =
  connected components of each instance's pixels (semantic id = object id + 1, robot.hssd_instance_semantics; the
  instance list = H2's dev geometry file); counted = >= 200 px and median depth <= 4 m (the
  Phase 9 counted rule), other components = ignore; item status positive (>= 1 counted) / free (no pixel) /
  ignore_only. The FT detector (YOLOE FT, threshold 0.05, the 14b-2 pick; model guard) is asked with PROMPTS[cat];
  each detection is labelled once (score order): TP = IoU >= 0.5 with a not yet matched counted component, IGN =
  IoU >= 0.5 with an ignore component or >= 50 % of its box on ignore-component pixels, else FP.
  -> <out_dir>/hssd/h3/frames/w<k>.jsonl (labels only, no pictures); resumes per frame.
- vpcheck (Part 1 calibration of H2's geometric view-point test, rules v2): on the first --scenes dev scenes (pool
  order), each target instance's floor-line view points (<= 8, evenly spaced) are rendered at 12 headings; "seen" =
  >= 1 pixel of the instance (exam B's min_pixels) -> rule (camera test) x render table per category
  -> hssd/vpcheck.json / .md. Dev pool only (exam guard), no detector.
- score: per category + all: AP50 (VOC all-point, photo_scoring.ap50), precision / recall at 0.05, false alarms per
  target-free picture -> hssd/domain_shift.md (+ .json) next to the 14b-2 photo-test numbers.
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Tuple  # noqa: E402

import numpy as np  # noqa: E402

from mapmad_sim.exam_guard import guard  # noqa: E402
from mapmad_sim.photo_labels import PROMPTS  # noqa: E402
from mapmad_sim.photo_scoring import Det, ap50, iou  # noqa: E402
from mapmad_sim.robot import hssd_semantic_id  # noqa: E402
from mapmad_sim.run_layout import RunLayout, write_text_atomic  # noqa: E402

MIN_PIXELS = 200
MAX_MEDIAN_DEPTH_M = 4.0
REF_14B2 = {"ap50": 0.735, "precision": 0.489, "recall": 0.774, "fa_per_free": 0.154}  # FT @ 0.05, photo test


def instance_ids(geometry: Dict[str, Any]) -> Dict[str, List[int]]:
    """Our category -> the semantic ids (robot.hssd_semantic_id) of its instances in one scene's H2 geometry file."""
    out: Dict[str, List[int]] = {}
    for i in geometry.get("instances", []):
        out.setdefault(i["category"], []).append(hssd_semantic_id(i["object_id"]))
    return {c: sorted(v) for c, v in out.items()}


def frame_plan(n: int, seed: int) -> List[Tuple[int, str, int]]:
    """(frame index, dev scene, per-frame seed) for every frame."""
    rng = np.random.default_rng(seed)
    scenes = list(guard()["dev_pool"])
    return [(k, scenes[int(rng.integers(len(scenes)))], int(rng.integers(2 ** 31))) for k in range(n)]


def components(mask: np.ndarray, depth: np.ndarray) -> List[Dict[str, Any]]:
    """Connected components of a class mask: box, pixels, median depth, counted (>= 200 px, median depth <= 4 m)."""
    import cv2

    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, px = (int(v) for v in stats[i])
        d = depth[lab == i]
        d = d[d > 0]
        med = float(np.median(d)) if len(d) else math.inf
        out.append({"box": [x, y, x + w, y + h], "pixels": px, "median_depth": med, "label": i,
                    "counted": px >= MIN_PIXELS and med <= MAX_MEDIAN_DEPTH_M})
    return out


def label_dets(dets: List[Tuple[float, List[float]]], comps: List[Dict[str, Any]], lab_ignore: np.ndarray) -> List[Tuple[float, str]]:
    """(score, TP / FP / IGN) per detection in score order (module docstring)."""
    matched, out = set(), []
    for score, box in sorted(dets, key=lambda d: -d[0]):
        best, bi = 0.0, -1
        for k, c in enumerate(comps):
            if c["counted"] and k not in matched:
                v = iou(box, c["box"])
                if v > best:
                    best, bi = v, k
        if best >= 0.5:
            matched.add(bi)
            out.append((score, "TP"))
            continue
        if any(not c["counted"] and iou(box, c["box"]) >= 0.5 for c in comps):
            out.append((score, "IGN"))
            continue
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        region = lab_ignore[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
        out.append((score, "IGN" if region.size and region.mean() >= 0.5 else "FP"))
    return out


def cmd_frames(args) -> None:
    from mapmad_sim.hssd_set import CATEGORY_NAMES
    from mapmad_sim.search_exam import TargetSource
    from mapmad_sim.search_wire import camera_wire
    from mapmad_sim.sidecar_server import limo_factory

    lay = RunLayout.load(args.config)
    h3 = lay.cfg["hssd"]["h3"]
    rec = lay.cfg["recognisers"]["picked"]
    geo = lay.base / "hssd" / "geometry" / "dev"  # H2's instance list of each dev scene (object ids, categories)
    out = lay.base / "hssd" / "h3" / "frames"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"w{args.worker}.jsonl"
    done = {json.loads(ln)["frame"] for ln in f.read_text().splitlines()} if f.exists() else set()
    src = TargetSource()
    src.ensure({"host": "naz_mapmad_recog", "port": args.recog_port, "model": rec["model"],
                "threshold": float(rec["threshold"]), "p99": float(rec["p99"]), "vlm": False})
    camera = camera_wire(lay.cfg["camera"])
    make = limo_factory(args.gpu, 0)
    robot, cur = None, None
    with open(f, "a") as log:
        mine = [f for f in frame_plan(int(h3["frames"]), int(h3["frame_seed"])) if f[0] % args.workers == args.worker]
        for k, scene, s in sorted(mine, key=lambda f: (f[1], f[0])):  # grouped by scene: each scene loads once per
            if k in done:                                               # worker (a frame's pose = its own seed only)
                continue
            if scene in set(h3.get("skip_scenes") or []):  # the renderer aborts the process on this scene's materials
                log.write(json.dumps({"frame": k, "scene": scene, "error": "skipped: renderer abort (config skip_scenes)"}) + "\n")
                log.flush()
                continue
            if scene != cur:
                if robot is not None:
                    robot.close()
                robot = make("hssd", scene, float(camera["hfov_deg"]), depth=True, camera=camera, semantic=True)
                cur = scene
                cat_ids = instance_ids(json.loads((geo / f"{scene}.json").read_text()))
            rng = np.random.default_rng(s)
            robot.pathfinder.seed(s % (2 ** 31))
            try:
                robot.place(np.array(robot.pathfinder.get_random_navigable_point(), np.float64),
                            float(rng.uniform(-math.pi, math.pi)))
            except ValueError as e:
                log.write(json.dumps({"frame": k, "scene": scene, "error": str(e)[:200]}) + "\n")
                continue
            obs = robot.observe()
            sem, depth = np.asarray(obs["semantic"]), np.asarray(obs["depth"])
            items = {}
            for cat in CATEGORY_NAMES:
                ids = cat_ids.get(cat, [])
                mask = np.isin(sem, ids)
                comps = [c for i in ids for c in components(sem == i, depth)]  # per instance (HM3D-like truth)
                ign = np.zeros(mask.shape, np.float32)
                for c in comps:
                    if not c["counted"]:
                        x0, y0, x1, y1 = c["box"]
                        ign[y0:y1, x0:x1] = np.maximum(ign[y0:y1, x0:x1], 1.0)
                dets = [(float(d.score), [float(v) for v in d.box]) for d in src.detect(obs["rgb"], depth, PROMPTS[cat])
                        if d.box is not None]
                status = "positive" if any(c["counted"] for c in comps) else ("free" if not mask.any() else "ignore_only")
                items[cat] = {"status": status, "counted": sum(c["counted"] for c in comps),
                              "dets": label_dets(dets, comps, ign)}
            log.write(json.dumps({"frame": k, "scene": scene, "items": items}) + "\n")
            log.flush()
    if robot is not None:
        robot.close()
    print(f"[{time.strftime('%H:%M:%S')}] worker {args.worker}: frames done", flush=True)


def cmd_score(args) -> None:
    lay = RunLayout.load(args.config)
    folder = lay.base / "hssd" / "h3" / "frames"
    rows = [json.loads(ln) for f in sorted(folder.glob("w*.jsonl")) for ln in f.read_text().splitlines()]
    frames = [r for r in rows if "items" in r]
    per: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"dets": [], "npos": 0, "free": 0, "pos_items": 0})
    for r in frames:
        for cat, it in r["items"].items():
            for key in (cat, "all"):
                p = per[key]
                p["npos"] += it["counted"]
                p["free"] += it["status"] == "free"
                p["pos_items"] += it["status"] == "positive"
                p["dets"] += [Det(f"{r['frame']}-{cat}", float(s), lab, "off") for s, lab in it["dets"]]
                if it["status"] == "free":
                    p.setdefault("fp_free", 0)
                    p["fp_free"] = p.get("fp_free", 0) + sum(lab == "FP" for _, lab in it["dets"])
    res = {}
    for key, p in per.items():
        tp = sum(d.pix == "TP" for d in p["dets"])
        fp = sum(d.pix == "FP" for d in p["dets"])
        res[key] = {"ap50": ap50(p["dets"], p["npos"]), "precision": tp / (tp + fp) if tp + fp else None,
                    "recall": tp / p["npos"] if p["npos"] else None, "counted": p["npos"], "positive_items": p["pos_items"],
                    "free_items": p["free"], "fa_per_free": p.get("fp_free", 0) / p["free"] if p["free"] else None}
    doc = {"frames": len(frames), "errors": len(rows) - len(frames), "scenes": len({r["scene"] for r in frames}),
           "by_category": res, "reference_14b2": REF_14B2}
    write_text_atomic(lay.base / "hssd" / "domain_shift.json", json.dumps(doc, indent=1) + "\n")

    def f(x):
        return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"
    L = ["# H3 · FT YOLOE on HSSD dev-pool renders (report only; nothing is changed from it)", "",
         f"{len(frames)} frames in {doc['scenes']} dev-pool scenes (seed 15503; {doc['errors']} poses without a floor), "
         "pin025 camera; truth = connected components per instance (semantic id = object id + 1), counted >= 200 px at a median "
         "depth <= 4 m; FT detector at 0.05. Reference: 14b-2 photo test (MP3D / HM3D scans), FT at 0.05.", "",
         "| category | AP50 | precision | recall | false alarms / target-free picture | counted instances | target-free pictures |",
         "|---|---|---|---|---|---|---|"]
    for key in sorted(res, key=lambda k: (k == "all", k)):
        r = res[key]
        L.append(f"| {key} | {f(r['ap50'])} | {f(r['precision'])} | {f(r['recall'])} | {f(r['fa_per_free'])} | "
                 f"{r['counted']} | {r['free_items']} |")
    L.append(f"| **14b-2 photo test (FT, all)** | {REF_14B2['ap50']:.3f} | {REF_14B2['precision']:.3f} | "
             f"{REF_14B2['recall']:.3f} | {REF_14B2['fa_per_free']:.3f} | | |")
    write_text_atomic(lay.base / "hssd" / "domain_shift.md", "\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def cmd_vpcheck(args) -> None:
    """Rule (camera_sees) vs render on dev scenes (module docstring)."""
    from mapmad_sim.hssd_set import GeometryScene, HssdRules, camera_sees, category_table
    from mapmad_sim.search_wire import camera_wire
    from mapmad_sim.sidecar_server import limo_factory
    from mapmad_sim import config

    lay = RunLayout.load(args.config)
    camera = camera_wire(lay.cfg["camera"])
    v1 = HssdRules.from_config(lay.cfg["hssd"]["rules"])  # floor line test only
    v2 = HssdRules.from_config(lay.cfg["hssd"]["rules"], camera=camera)
    table = category_table(config.paths()["hssd_scenes"] / "metadata" / "hssd_obj_semantics_condensed.csv")
    exam = set(guard()["exam_pool"])
    scenes = [s for s in guard()["dev_pool"] if s not in exam][: args.scenes]
    rows = []
    for scene in scenes:
        with GeometryScene(scene) as gs:
            insts = gs.instances(table)
            plan = []
            for i in insts:
                vps = gs.view_points(i, v1)
                vps = vps[:: max(1, len(vps) // 8)][:8]
                plan.append((i, [(vp, camera_sees(vp, i, v2)) for vp in vps]))
        robot = limo_factory(args.gpu, 0)("hssd", scene, float(camera["hfov_deg"]), depth=True, camera=camera,
                                          semantic=True)
        for i, vps in plan:
            sid = hssd_semantic_id(i["object_id"])
            for vp, rule in vps:
                px = 0
                for k in range(12):
                    robot.place(np.array(vp, np.float64), k * math.pi / 6)
                    px = max(px, int((np.asarray(robot.observe()["semantic"]) == sid).sum()))
                rows.append({"scene": scene, "category": i["category"], "object_id": i["object_id"],
                             "supported": i["support"] is not None, "rule": bool(rule), "pixels": px})
        robot.close()
        print(f"[{time.strftime('%H:%M:%S')}] vpcheck {scene}: {sum(r['scene'] == scene for r in rows)} view points",
              flush=True)
    res = {}
    for cat in sorted({r["category"] for r in rows}) + ["all"]:
        rr = [r for r in rows if cat in ("all", r["category"])]
        res[cat] = {f"rule_{a}_render_{b}": sum(r["rule"] == (a == "yes") and (r["pixels"] > 0) == (b == "seen")
                                                for r in rr)
                    for a in ("yes", "no") for b in ("seen", "unseen")}
        res[cat]["n"] = len(rr)
    doc = {"scenes": scenes, "per_category": res, "rows": rows}
    out = lay.base / "hssd"
    write_text_atomic(out / "vpcheck.json", json.dumps(doc) + "\n")
    L = [f"# H2 view-point rule vs dev renders ({len(scenes)} dev scenes, {len(rows)} floor-line view points)", "",
         "| category | rule yes & seen | rule yes & unseen | rule no & seen | rule no & unseen | precision (seen / yes) |",
         "|---|---|---|---|---|---|"]
    for cat, r in res.items():
        yes = r["rule_yes_render_seen"] + r["rule_yes_render_unseen"]
        L.append(f"| {cat} | {r['rule_yes_render_seen']} | {r['rule_yes_render_unseen']} | {r['rule_no_render_seen']} | "
                 f"{r['rule_no_render_unseen']} | {r['rule_yes_render_seen'] / yes if yes else float('nan'):.3f} |")
    write_text_atomic(out / "vpcheck.md", "\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("frames")
    s.add_argument("--config", type=Path, required=True)
    s.add_argument("--gpu", type=int, required=True)
    s.add_argument("--recog-port", type=int, required=True)
    s.add_argument("--worker", type=int, default=0)
    s.add_argument("--workers", type=int, default=1)
    s = sub.add_parser("score")
    s.add_argument("--config", type=Path, required=True)
    s = sub.add_parser("vpcheck")
    s.add_argument("--config", type=Path, required=True)
    s.add_argument("--gpu", type=int, required=True)
    s.add_argument("--scenes", type=int, default=8)
    a = ap.parse_args()
    {"frames": cmd_frames, "score": cmd_score, "vpcheck": cmd_vpcheck}[a.cmd](a)


if __name__ == "__main__":
    main()
