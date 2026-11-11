"""Phase 15d HSSD truth audit (rules p15d_rules.md; DEV POOL ONLY for every picture). Inside naz_mapmad_habitat, from
/app/visualnav-transformer (config mapmad/configs/p15d_audit.yaml; outputs <outputs>/p15d_audit/):

    python mapmad/scripts/p15d_audit.py names    --config C [--worker k --workers n] [--scenes s1,s2]   # A1, CPU
    python mapmad/scripts/p15d_audit.py names-table --config C                                         # A1, CPU
    python mapmad/scripts/p15d_audit.py thumbs   --config C --gpu G [--names a,b]                       # A2, GPU
    python mapmad/scripts/p15d_audit.py thumb-sheets --config C                                         # A2, CPU
    python mapmad/scripts/p15d_audit.py mapping  --config C                                             # A2 -> v2
    python mapmad/scripts/p15d_audit.py frames   --config C --gpu G --recog-port P --run a|b [--worker k --workers n] [--frames 0,4]
    python mapmad/scripts/p15d_audit.py compare  --config C                                             # A4 rows 3 + 5
    python mapmad/scripts/p15d_audit.py frame-sheets --config C                                         # A3, CPU
    python mapmad/scripts/p15d_audit.py rescore  --config C [--check]                                   # A4, CPU
    python mapmad/scripts/p15d_audit.py exam     --config C                                             # A5, geometry only
    python mapmad/scripts/p15d_audit.py guardcheck --config C                                           # row 4

- names: every rigid object of each dev scene from a geometry scene (no sensor) -> audit/objects/dev/<scene>.json;
  names-table: + the name table (hssd_audit.NameTable) -> audit/names.csv, audit/names.json.
- thumbs: per audited name 3 instances (seed 15701), rendered from the best of 16 ring view points at 1.5 m (2.0 m if
  none shows >= 300 px), camera tilted at the box centre -> audit/thumbs/img/*.png, audit/thumbs/thumbs.json;
  thumb-sheets: audit/thumbs/sheet_NN.png + thumb_labels_template.csv; mapping: audit/thumb_labels.csv ->
  audit/mapping_v2.json / .md.
- frames: 15b H3's 2,000-frame plan (seed 15503) re-rendered and re-detected with the same code path; per frame the
  15b items (`items_v1`, for the identity check), the components of every visible object, every detection with its
  box; run a also saves RGB + semantic pictures and the scene object tables -> frames/run_<r>/w<k>.jsonl.
- compare: run a vs 15b's records (per frame) and run a vs run b -> checks/compare.json.
- frame-sheets: the 140 audited frames (seed 15702) -> audit/frames/sheet_NNN.png + frames_template.csv.
- rescore: truth v1 / v2 / audited -> tables/rescore.json / .md (--check: recompute and compare with the files).
- exam: A5 counts on the frozen exam set (read only; geometry scenes, no sensor) -> audit/exam_truth_v2.json / .md.
- guardcheck: audit/render_guard.jsonl only names dev-pool scenes; exam files sha256 = the recorded ones.
Every sensor-equipped simulator is built by open_dev_sim (refuses a non-dev scene, logs it first).
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p15b_hssd_h3 as h3  # noqa: E402  (15b's components / label_dets / frame_plan: the same code path)

from mapmad_sim import config  # noqa: E402
from mapmad_sim import hssd_audit as ha  # noqa: E402
from mapmad_sim.exam_guard import guard  # noqa: E402
from mapmad_sim.robot import hssd_semantic_id  # noqa: E402
from mapmad_sim.run_layout import RunLayout, write_text_atomic  # noqa: E402

LETTER = {"chair": "c", "sofa": "s", "bed": "b", "toilet": "t", "tv_monitor": "v", "plant": "p"}
COLOUR = {"chair": (0, 140, 255), "sofa": (255, 0, 200), "bed": (255, 160, 0), "toilet": (0, 220, 255),
          "tv_monitor": (60, 60, 255), "plant": (0, 200, 0)}  # BGR
H, W = 240, 320


def now() -> str:
    return time.strftime("%H:%M:%S")


def layout(args) -> Tuple[RunLayout, Dict[str, Any]]:
    lay = RunLayout.load(args.config)
    return lay, lay.cfg["p15d"]


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def names_table() -> ha.NameTable:
    return ha.NameTable(config.paths()["hssd_scenes"] / "metadata")


# --- dev-only simulator ----------------------------------------------------------------------------------------
def open_dev_sim(lay: RunLayout, step: str, scene: str, gpu: int, camera: Dict[str, Any],
                 resolution: Optional[Sequence[int]] = None) -> Any:
    """The only way this phase builds a sensor-equipped simulator: refuses anything but a dev-pool scene and logs the
    scene to audit/render_guard.jsonl BEFORE the simulator exists (gate row 4). 15b's exam guard applies as well.
    resolution (thumbnails only): another picture size; None = the robot's (limo_factory, as 15b H3)."""
    import dataclasses

    from mapmad_sim.camera_setting import CameraSetting
    from mapmad_sim.robot import LimoSim, RobotSpec
    from mapmad_sim.sidecar_server import limo_factory

    g = guard()
    ok = scene in set(g["dev_pool"]) and scene not in g["_exam"]
    log = lay.base / "audit" / "render_guard.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps({"time": time.strftime("%F %T"), "step": step, "scene": scene, "dev_pool": ok}) + "\n")
    if not ok:
        raise RuntimeError(f"p15d: scene {scene} is not a dev-pool scene: no sensor render")
    if resolution is None:
        return limo_factory(gpu, 0)("hssd", scene, float(camera["hfov_deg"]), depth=True, camera=camera, semantic=True)
    spec = CameraSetting.from_wire(camera).apply(RobotSpec.from_config(config.robot(), hfov_deg=float(camera["hfov_deg"])))
    spec = dataclasses.replace(spec, width=int(resolution[0]), height=int(resolution[1]))
    return LimoSim("hssd", scene, spec, semantic=True, depth=True, gpu=gpu, seed=0)


def rigid_objects(sim: Any) -> Dict[int, str]:
    """object_id -> handle of every rigid object of a loaded scene."""
    rom = sim.get_rigid_object_manager()
    return {int(o.object_id): h for h, o in rom.get_objects_by_handle_substring("").items()}


# --- A1 ------------------------------------------------------------------------------------------------------------
def cmd_names(args) -> None:
    import habitat_sim

    from mapmad_sim.hssd_set import GeometryScene

    lay, _ = layout(args)
    out = lay.base / "audit" / "objects" / "dev"
    out.mkdir(parents=True, exist_ok=True)
    scenes = args.scenes.split(",") if args.scenes else list(guard()["dev_pool"])
    for k, scene in enumerate(scenes):
        if k % args.workers != args.worker or (out / f"{scene}.json").exists():
            continue
        assert scene in set(guard()["dev_pool"]), scene
        t0 = time.time()
        with GeometryScene(scene) as gs:
            rom = gs.sim.get_rigid_object_manager()
            objs = []
            for handle in sorted(rom.get_object_handles()):
                o = rom.get_object_by_handle(handle)
                node = o.root_scene_node
                bb = habitat_sim.geo.get_transformed_bb(node.cumulative_bb, node.absolute_transformation())
                lo, hi = np.asarray(bb.min, np.float64), np.asarray(bb.max, np.float64)
                good = bool(np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(hi - lo > 0))
                objs.append({"object_id": int(o.object_id), "handle": handle, "hash": ha.object_hash(o.creation_attributes.handle),
                             "lo": [round(float(v), 5) for v in lo] if good else None,
                             "hi": [round(float(v), 5) for v in hi] if good else None})
        write_text_atomic(out / f"{scene}.json", json.dumps({"scene": scene, "objects": objs}) + "\n")
        print(f"[{now()}] names {scene}: {len(objs)} objects ({time.time() - t0:.1f} s)", flush=True)


def load_objects(lay: RunLayout, pool: str = "dev") -> Dict[str, List[Dict[str, Any]]]:
    folder = lay.base / "audit" / "objects" / pool
    return {f.stem: json.loads(f.read_text())["objects"] for f in sorted(folder.glob("*.json"))}


def cmd_names_table(args) -> None:
    lay, pc = layout(args)
    nt = names_table()
    objs = load_objects(lay)
    inst: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    extra: Dict[str, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for scene, ol in objs.items():
        for o in ol:
            pk = ha.part_key(o["handle"])
            n = nt.name(pk)
            inst[n].append((scene, o["object_id"]))
            for key in ("condensed", "wnsynset", "main_category", "super_category"):
                extra[n][key][nt.field(pk, key)] += 1
            extra[n]["name_15b"][nt.name_15b(pk) or "-"] += 1
    mn = int(pc["names"]["min_instances"])
    rows = []
    for n in sorted(inst, key=lambda n: (-len(inst[n]), n)):
        rows.append({"name": n, "instances": len(inst[n]), "scenes": len({s for s, _ in inst[n]}),
                     "v1_category": ha.V1_MAPPING.get(n, ""), "audited": "yes" if len(inst[n]) >= mn else "no",
                     **{k: (extra[n][k].most_common(1)[0][0] if extra[n][k] else "") for k in
                        ("condensed", "wnsynset", "main_category", "super_category")}})
    with open(lay.base / "audit" / "names.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_text_atomic(lay.base / "audit" / "names.json",
                      json.dumps({"scenes": len(objs), "instances": {n: v for n, v in sorted(inst.items())}}) + "\n")
    print(f"[{now()}] names-table: {len(objs)} scenes, {sum(map(len, inst.values()))} objects, {len(rows)} names, "
          f"{sum(r['audited'] == 'yes' for r in rows)} audited (>= {mn})", flush=True)


# --- A2 ------------------------------------------------------------------------------------------------------------
def ring_points(pathfinder: Any, lo: np.ndarray, hi: np.ndarray, ring: float, tc: Dict[str, Any]) -> List[np.ndarray]:
    """Floor-map points at horizontal box distance ring +- tol (rules §3), snapped, at a plausible floor height."""
    from mapmad_sim.mp3d_goals import VpRule, box_distance_xz, grid_candidates

    centre, size = (lo + hi) / 2.0, hi - lo
    tol, grid = float(tc["ring_tol_m"]), float(tc["grid_m"])
    bottom = float(lo[1])
    out, seen = [], set()
    for g in grid_candidates(centre, size, VpRule(radius_m=ring + tol, grid_m=grid)):
        if box_distance_xz(g, centre, size) < ring - tol:
            continue
        for dy in (0.0, -0.75, -1.5):  # high objects (wall TVs): the floor lies below the box bottom
            q = np.array([g[0], bottom + dy, g[2]], np.float32)
            s = np.array(pathfinder.snap_point(q), np.float64)
            if np.isfinite(s).all() and math.hypot(s[0] - g[0], s[2] - g[2]) <= 0.05:
                break
        else:
            continue
        if not bottom - float(tc["floor_below_m"]) <= s[1] <= bottom + float(tc["floor_above_m"]):
            continue
        key = tuple(np.round(s, 2))
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def spread(points: List[np.ndarray], centre: np.ndarray, n: int) -> List[np.ndarray]:
    """n points evenly spread by angle around the centre (all if fewer)."""
    if len(points) <= n:
        return points
    pts = sorted(points, key=lambda p: math.atan2(p[2] - centre[2], p[0] - centre[0]))
    return [pts[int(i)] for i in np.linspace(0, len(pts) - 1, n).round().astype(int)]


def aim(robot: Any, pitch_deg: float) -> None:
    """Tilt the robot's cameras (thumbnails only, rules §3)."""
    import magnum as mn

    for uuid in robot.camera_uuids:
        robot.sim._sensors[uuid]._sensor_object.node.rotation = mn.Quaternion.rotation(mn.Deg(pitch_deg), mn.Vector3.x_axis())


def render_instance(robot: Any, obj: Dict[str, Any], tc: Dict[str, Any]) -> Dict[str, Any]:
    """Best view of one instance (rules §3) -> {ring, pixels, position, yaw, pitch, rgb, mask} or {skipped}."""
    from mapmad_sim.robot import yaw_towards

    lo, hi = np.asarray(obj["lo"]), np.asarray(obj["hi"])
    centre = (lo + hi) / 2.0
    sid = hssd_semantic_id(obj["object_id"])
    for ring in tc["rings_m"]:
        best = None
        for p in spread(ring_points(robot.pathfinder, lo, hi, float(ring), tc), centre, int(tc["candidates"])):
            try:
                robot.place(p, yaw_towards(p, centre))
            except ValueError:
                continue
            cam = robot.camera_transform()[:3, 3]
            pitch = math.degrees(math.atan2(centre[1] - cam[1], math.hypot(centre[0] - cam[0], centre[2] - cam[2])))
            pitch = float(np.clip(pitch, *tc["pitch_clip_deg"]))
            aim(robot, pitch)
            obs = robot.observe()
            mask = np.asarray(obs["semantic"]) == sid
            px = int(mask.sum())
            if best is None or px > best["pixels"]:
                best = {"ring": float(ring), "pixels": px, "position": [round(float(v), 4) for v in p],
                        "yaw": round(float(robot.yaw), 5), "pitch": round(pitch, 2),
                        "rgb": np.asarray(obs["rgb"])[..., :3].copy(), "mask": mask}
        if best is not None and best["pixels"] >= int(tc["min_pixels"]):
            return best
    return {"skipped": True, "pixels": 0 if best is None else best["pixels"]}


def thumb_image(rgb: np.ndarray, mask: np.ndarray, tc: Dict[str, Any]) -> np.ndarray:
    """Crop around the instance (box + margin, >= 160 x 120, 4:3) -> thumb size, instance outlined in magenta (BGR)."""
    import cv2

    tw, th = (int(v) for v in tc["thumb"])
    hgt, wid = mask.shape
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    m = float(tc["margin"])
    cw, ch = (x1 - x0) * (1 + 2 * m), (y1 - y0) * (1 + 2 * m)
    cw, ch = max(cw, 160.0, ch * 4 / 3), max(ch, 120.0, cw * 3 / 4)
    cw, ch = min(cw, wid), min(ch, hgt)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    a = int(round(np.clip(cx - cw / 2, 0, wid - cw)))
    b = int(round(np.clip(cy - ch / 2, 0, hgt - ch)))
    c, d = a + int(round(cw)), b + int(round(ch))
    img = cv2.cvtColor(rgb[b:d, a:c], cv2.COLOR_RGB2BGR)
    mk = mask[b:d, a:c].astype(np.uint8)
    img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    mk = cv2.resize(mk, (tw, th), interpolation=cv2.INTER_NEAREST)
    cnt, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnt, -1, (255, 0, 255), 2)
    return img


def cmd_thumbs(args) -> None:
    import cv2

    from mapmad_sim.search_wire import camera_wire

    lay, pc = layout(args)
    tc = pc["thumbs"]
    out = lay.base / "audit" / "thumbs"
    (out / "img").mkdir(parents=True, exist_ok=True)
    doc_f = out / "thumbs.json"
    doc = json.loads(doc_f.read_text()) if doc_f.exists() else {"thumbs": {}}
    names = json.loads((lay.base / "audit" / "names.json").read_text())["instances"]
    mn = int(pc["names"]["min_instances"])
    audited = {n: [tuple(i) for i in v] for n, v in names.items() if len(v) >= mn}
    skip = lay.cfg["hssd"]["h3"].get("skip_scenes") or []
    plan = ha.draw_instances(audited, int(tc["per_name"]), int(tc["seed"]), skip)
    if args.names:
        plan = {n: plan[n] for n in args.names.split(",") if n in plan}
    objs = load_objects(lay)
    by_scene: Dict[str, List[Tuple[str, int, int]]] = defaultdict(list)
    for n, insts in plan.items():
        for k, (scene, oid) in enumerate(insts):
            if f"{n}|{k}" not in doc["thumbs"]:
                by_scene[scene].append((n, k, oid))
    camera = camera_wire(lay.cfg["camera"])
    for scene in sorted(by_scene):
        robot = open_dev_sim(lay, "A2 thumbs", scene, args.gpu, camera, resolution=tc["resolution"])
        table = rigid_objects(robot.sim)
        ol = {o["object_id"]: o for o in objs[scene]}
        for n, k, oid in by_scene[scene]:
            o = ol[oid]
            rec: Dict[str, Any] = {"name": n, "k": k, "scene": scene, "object_id": oid, "handle": o["handle"]}
            if table.get(oid) != o["handle"]:
                rec.update({"skipped": True, "why": f"object id mismatch: render {table.get(oid)}"})
            elif o["lo"] is None:
                rec.update({"skipped": True, "why": "no box"})
            else:
                r = render_instance(robot, o, tc)
                if r.get("skipped"):
                    rec.update({"skipped": True, "why": f"no free view point (best {r['pixels']} px)"})
                else:
                    f = f"img/{safe(n)}__k{k}.png"
                    cv2.imwrite(str(out / f), thumb_image(r["rgb"], r["mask"], tc))
                    rec.update({k2: r[k2] for k2 in ("ring", "pixels", "position", "yaw", "pitch")})
                    rec["file"] = f
            doc["thumbs"][f"{n}|{k}"] = rec
        robot.close()
        write_text_atomic(doc_f, json.dumps(doc, indent=0) + "\n")
        print(f"[{now()}] thumbs {scene}: {len(by_scene[scene])} instance(s)", flush=True)
    doc["plan"] = {n: [list(i) for i in v] for n, v in plan.items()} if not args.names else doc.get("plan", {})
    write_text_atomic(doc_f, json.dumps(doc, indent=0) + "\n")


def cmd_thumb_sheets(args) -> None:
    import cv2

    lay, pc = layout(args)
    tc = pc["thumbs"]
    out = lay.base / "audit" / "thumbs"
    doc = json.loads((out / "thumbs.json").read_text())
    names = json.loads((lay.base / "audit" / "names.json").read_text())["instances"]
    order = sorted({t["name"] for t in doc["thumbs"].values()}, key=lambda n: (-len(names[n]), n))
    tw, th = (int(v) for v in tc["thumb"])
    per = int(tc["names_per_sheet"])
    gap, cap, sub = 8, 24, 18
    block_w = 3 * tw + 2 * 4
    sheet_w = 2 * block_w + 3 * gap
    rows_out = []
    for s0 in range(0, len(order), per):
        chunk = order[s0:s0 + per]
        nrows = (len(chunk) + 1) // 2
        img = np.full((nrows * (cap + th + sub + gap) + gap, sheet_w, 3), 255, np.uint8)
        sheet = f"sheet_{s0 // per + 1:02d}.png"
        for j, n in enumerate(chunk):
            r, c = divmod(j, 2)
            x0, y0 = gap + c * (block_w + gap), gap + r * (cap + th + sub + gap)
            idx = s0 + j + 1
            v1 = ha.V1_MAPPING.get(n, "-")
            cv2.putText(img, f"{idx}. {n}  ({len(names[n])} inst; 15b: {v1})", (x0, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 0, 0), 1, cv2.LINE_AA)
            for k in range(int(tc["per_name"])):
                t = doc["thumbs"].get(f"{n}|{k}")
                xx, yy = x0 + k * (tw + 4), y0 + cap
                if t and not t.get("skipped"):
                    img[yy:yy + th, xx:xx + tw] = cv2.imread(str(out / t["file"]))
                    lab = f"k{k} {t['scene'][:9]} #{t['object_id']} {t['pixels']}px {t['ring']:.1f}m"
                else:
                    img[yy:yy + th, xx:xx + tw] = 200
                    lab = f"k{k} not viewable"
                cv2.putText(img, lab, (xx, yy + th + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1, cv2.LINE_AA)
                rows_out.append({"sheet": sheet, "index": idx, "name": n, "k": k,
                                 "file": t.get("file", "") if t else "", "viewable": "yes" if t and not t.get("skipped") else "no",
                                 "label": "", "note": ""})
        cv2.imwrite(str(out / sheet), img)
    with open(out / "thumb_labels_template.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    print(f"[{now()}] thumb-sheets: {len(order)} names on {math.ceil(len(order) / per)} sheets", flush=True)


def cmd_mapping(args) -> None:
    lay, pc = layout(args)
    a = lay.base / "audit"
    names = json.loads((a / "names.json").read_text())["instances"]
    labels: Dict[str, List[str]] = defaultdict(list)
    sheet_of: Dict[str, str] = {}
    with open(a / "thumb_labels.csv", newline="") as f:
        for r in csv.DictReader(f):
            sheet_of[r["name"]] = r["sheet"]
            lab = r["label"].strip()
            if r["viewable"] == "yes" and lab and lab != "unsure":
                assert lab in ha.LABELS, f"unknown label {lab!r} for {r['name']}"
                labels[r["name"]].append(lab)
    m = ha.mapping_v2({n: len(v) for n, v in names.items()}, labels, int(pc["names"]["min_instances"]))
    for n in m:
        m[n]["labels"] = labels.get(n, [])
        m[n]["sheet"] = sheet_of.get(n, "")
        m[n]["instances"] = len(names[n])
    write_text_atomic(a / "mapping_v2.json", json.dumps(m, indent=1) + "\n")
    changed = [n for n, r in m.items() if r["v1"] != r["v2"]]
    neg = [n for n, r in m.items() if r.get("negative") == ha.LOOKALIKE]
    L = ["# Mapping v2 (A2 name audit; rules p15d_rules.md §3)", "",
         f"{len(m)} names in the dev pool; audited (>= {pc['names']['min_instances']} instances): "
         f"{sum(r['status'] == 'audited' for r in m.values())}; not audited (< 2 viewable thumbnails): "
         f"{sum(r['status'] == 'not_audited' for r in m.values())}; below the minimum: "
         f"{sum(r['status'] == 'below_min' for r in m.values())} (15b mapping kept). Labels by one annotator (Claude).", "",
         "## Changes vs 15b", "", "| name | instances | 15b | v2 | thumbnail labels | sheet |", "|---|---|---|---|---|---|"]
    for n in sorted(changed, key=lambda n: -m[n]["instances"]):
        r = m[n]
        L.append(f"| {n} | {r['instances']} | {r['v1'] or '-'} | {r['v2'] or '-'} | {', '.join(r['labels'])} | {r['sheet']} |")
    L += ["", "## Category name lists (v2)", ""]
    for cat in ha.CATS:
        ns = sorted((n for n, r in m.items() if r["v2"] == cat), key=lambda n: -m[n]["instances"])
        L.append(f"- **{cat}** ({sum(m[n]['instances'] for n in ns)} instances): " + ", ".join(f"{n} ({m[n]['instances']})" for n in ns))
    L += ["", f"- **look-alikes (negatives)**: " + ", ".join(f"{n} ({m[n]['instances']})" for n in sorted(neg)), "",
          "## 15b names kept unchanged", "", ", ".join(sorted(n for n, r in m.items() if r["v1"] and r["v1"] == r["v2"]))]
    write_text_atomic(a / "mapping_v2.md", "\n".join(L) + "\n")
    print(f"[{now()}] mapping: {len(changed)} changes vs 15b", flush=True)


def load_mapping(lay: RunLayout) -> Dict[str, Dict[str, Any]]:
    f = lay.base / "audit" / "mapping_v2.json"
    return json.loads(f.read_text()) if f.exists() else {}


# --- A4 frame pass ---------------------------------------------------------------------------------------------------
def frame_record(sem: np.ndarray, depth: np.ndarray, dets: Dict[str, List[Tuple[float, List[float]]]],
                 cat_ids: Dict[str, List[int]]) -> Dict[str, Any]:
    """Per frame: the components of every visible object, the detections, and 15b's items (items_v1)."""
    comps: Dict[int, List[Dict[str, Any]]] = {}
    for sid in np.unique(sem):
        if int(sid) == 0:
            continue
        comps[int(sid)] = [{k: c[k] for k in ("box", "pixels", "median_depth", "counted")}
                           for c in h3.components(sem == sid, depth)]
    items = {}
    for cat in ha.CATS:
        ids = cat_ids.get(cat, [])
        status, cl, ign = ha.truth_items(comps, ids, sem.shape)
        items[cat] = {"status": status, "counted": sum(c["counted"] for c in cl), "dets": h3.label_dets(dets[cat], cl, ign)}
    return {"comps": {str(k): [[*c["box"], c["pixels"], c["median_depth"], c["counted"]] for c in v] for k, v in comps.items()},
            "dets": dets, "items_v1": items}


def unpack_comps(rec: Dict[str, Any]) -> Dict[int, List[Dict[str, Any]]]:
    return {int(k): [{"box": c[:4], "pixels": c[4], "median_depth": c[5], "counted": c[6]} for c in v]
            for k, v in rec["comps"].items()}


def cmd_frames(args) -> None:
    import cv2

    from mapmad_sim.search_exam import TargetSource
    from mapmad_sim.search_wire import camera_wire

    lay, pc = layout(args)
    hc = lay.cfg["hssd"]["h3"]
    rec_cfg = lay.cfg["recognisers"]["picked"]
    geo = lay.resolve(pc["source"]["geometry_dev"])
    out = lay.base / "frames" / f"run_{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    images = args.run == "a"
    if images:
        for d in ("img", "sem", "objects"):
            (out / d).mkdir(exist_ok=True)
    f = out / f"w{args.worker}.jsonl"
    done = {json.loads(ln)["frame"] for ln in f.read_text().splitlines()} if f.exists() else set()
    only = {int(x) for x in args.frames.split(",")} if args.frames else None
    src = TargetSource()
    src.ensure({"host": "naz_mapmad_recog", "port": args.recog_port, "model": rec_cfg["model"],
                "threshold": float(rec_cfg["threshold"]), "p99": float(rec_cfg["p99"]), "vlm": False})
    camera = camera_wire(lay.cfg["camera"])
    skip = set(hc.get("skip_scenes") or [])
    robot, cur = None, None
    with open(f, "a") as log:
        mine = [x for x in h3.frame_plan(int(hc["frames"]), int(hc["frame_seed"])) if x[0] % args.workers == args.worker]
        for k, scene, s in sorted(mine, key=lambda x: (x[1], x[0])):  # grouped by scene, as 15b's resume pass
            if k in done or (only is not None and k not in only):
                continue
            if scene in skip:
                log.write(json.dumps({"frame": k, "scene": scene, "error": "skipped: renderer abort (config skip_scenes)"}) + "\n")
                log.flush()
                continue
            if scene != cur:
                if robot is not None:
                    robot.close()
                robot = open_dev_sim(lay, f"A4 frames run {args.run}", scene, args.gpu, camera)
                cur = scene
                cat_ids = h3.instance_ids(json.loads((geo / f"{scene}.json").read_text()))
                if images and not (out / "objects" / f"{scene}.json").exists():
                    write_text_atomic(out / "objects" / f"{scene}.json",
                                      json.dumps({str(k2): v for k2, v in sorted(rigid_objects(robot.sim).items())}) + "\n")
            rng = np.random.default_rng(s)
            robot.pathfinder.seed(s % (2 ** 31))
            try:
                pos = np.array(robot.pathfinder.get_random_navigable_point(), np.float64)
                robot.place(pos, float(rng.uniform(-math.pi, math.pi)))
            except ValueError as e:
                log.write(json.dumps({"frame": k, "scene": scene, "error": str(e)[:200]}) + "\n")
                continue
            obs = robot.observe()
            sem, depth = np.asarray(obs["semantic"]), np.asarray(obs["depth"])
            dets = {cat: [(float(d.score), [float(v) for v in d.box]) for d in src.detect(obs["rgb"], depth, h3.PROMPTS[cat])
                          if d.box is not None] for cat in ha.CATS}
            rec = {"frame": k, "scene": scene, "pose": [*(round(float(v), 5) for v in robot.position), round(float(robot.yaw), 6)],
                   **frame_record(sem, depth, dets, cat_ids)}
            if images:
                cv2.imwrite(str(out / "img" / f"{k:04d}.jpg"), cv2.cvtColor(np.asarray(obs["rgb"])[..., :3], cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                cv2.imwrite(str(out / "sem" / f"{k:04d}.png"), sem.astype(np.uint16))
            log.write(json.dumps(rec) + "\n")
            log.flush()
    if robot is not None:
        robot.close()
    print(f"[{now()}] frames run {args.run} worker {args.worker}: done", flush=True)


def load_run(lay: RunLayout, run: str) -> List[Dict[str, Any]]:
    folder = lay.base / "frames" / f"run_{run}"
    rows = [json.loads(ln) for f in sorted(folder.glob("w*.jsonl")) for ln in f.read_text().splitlines()]
    return sorted(rows, key=lambda r: r["frame"])


def load_15b(lay: RunLayout, pc: Dict[str, Any]) -> List[Dict[str, Any]]:
    folder = lay.resolve(pc["source"]["h3_frames"])
    rows = [json.loads(ln) for f in sorted(folder.glob("w*.jsonl")) for ln in f.read_text().splitlines()]
    return sorted(rows, key=lambda r: r["frame"])


def cmd_compare(args) -> None:
    """Run a vs 15b per frame (row 3's precondition) and run a vs run b (row 5)."""
    lay, pc = layout(args)
    a, ref = load_run(lay, "a"), load_15b(lay, pc)
    res: Dict[str, Any] = {}
    ra = {r["frame"]: r for r in a}
    diff15 = [r["frame"] for r in ref if ("items" in r) != ("items_v1" in ra.get(r["frame"], {}))
              or ("items" in r and r["items"] != json.loads(json.dumps(ra[r["frame"]]["items_v1"])))]
    res["vs_15b"] = {"frames_15b": len(ref), "frames_a": len(a), "missing_in_a": sorted(set(r["frame"] for r in ref) - set(ra)),
                     "differing_frames": diff15[:50], "n_differing": len(diff15)}
    b_file = lay.base / "frames" / "run_b"
    if b_file.exists():
        b = {r["frame"]: r for r in load_run(lay, "b")}
        strip = lambda r: {k: v for k, v in r.items()}  # noqa: E731  (records are compared whole)
        dab = [f for f in ra if f in b and strip(ra[f]) != strip(b[f])]
        res["a_vs_b"] = {"frames_a": len(ra), "frames_b": len(b), "missing_in_b": sorted(set(ra) - set(b))[:50],
                         "differing_frames": dab[:50], "n_differing": len(dab)}
    out = lay.base / "checks"
    out.mkdir(exist_ok=True)
    write_text_atomic(out / "compare.json", json.dumps(res, indent=1) + "\n")
    print(json.dumps(res)[:1500], flush=True)


# --- truth v1 / v2 / scoring -----------------------------------------------------------------------------------------
def items_for(rec: Dict[str, Any], ids_by_cat: Dict[str, List[int]]) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """15b items of one saved frame under another truth (+ false alarms on look-alikes per category)."""
    comps = unpack_comps(rec)
    look = [c for i in ids_by_cat.get(ha.LOOKALIKE, []) for c in comps.get(int(i), [])]
    items, la = {}, {}
    for cat in ha.CATS:
        status, cl, ign = ha.truth_items(comps, ids_by_cat.get(cat, []), (H, W))
        dets = [(float(s), list(b)) for s, b in rec["dets"][cat]]
        labs = h3.label_dets(dets, cl, ign)
        items[cat] = {"status": status, "counted": sum(c["counted"] for c in cl), "dets": labs}
        boxes = sorted(dets, key=lambda d: -d[0])
        la[cat] = sum(lab == "FP" and ha.lookalike_hit(bx, look) for (_, lab), (_, bx) in zip(labs, boxes))
    return items, la


class Truths:
    """Per scene id lists for v1 (15b's H2 geometry instance lists) and v2 (mapping v2 over the object table)."""

    def __init__(self, lay: RunLayout, pc: Dict[str, Any]) -> None:
        self.lay, self.pc = lay, pc
        self.nt = names_table()
        self.mapping = load_mapping(lay)
        self.objects_dir = lay.base / "frames" / "run_a" / "objects"
        self.geo = lay.resolve(pc["source"]["geometry_dev"])
        self.cache: Dict[Tuple[str, str], Dict[str, List[int]]] = {}

    def ids(self, scene: str, version: str) -> Dict[str, List[int]]:
        key = (scene, version)
        if key not in self.cache:
            if version == "v1":
                self.cache[key] = h3.instance_ids(json.loads((self.geo / f"{scene}.json").read_text()))
            else:
                objs = {int(k): v for k, v in json.loads((self.objects_dir / f"{scene}.json").read_text()).items()}
                self.cache[key] = ha.ids_by_category(objs, self.nt, self.mapping, version, hssd_semantic_id)
        return self.cache[key]


def table_rows(res: Dict[str, Dict[str, Any]], extra: Optional[Dict[str, int]] = None) -> List[str]:
    L = []
    for key in list(ha.CATS) + ["all"]:
        r = res.get(key)
        if r is None:
            continue
        L.append(f"| {key} | {ha.fmt(r['ap50'])} | {ha.fmt(r['precision'])} | {ha.fmt(r['recall'])} | {ha.fmt(r['fa_per_free'])} | "
                 f"{r['counted']} | {r['free_items']} |" + (f" {extra.get(key, 0)} |" if extra is not None else ""))
    return L


def audited_rows(lay: RunLayout) -> List[Dict[str, Any]]:
    f = lay.base / "audit" / "frames.csv"
    if not f.exists():
        return []
    with open(f, newline="") as fh:
        return [r for r in csv.DictReader(fh)]


def det_keys(rec: Dict[str, Any]) -> Dict[str, List[Tuple[str, float]]]:
    """Sheet keys of a frame's detections: <letter><n> in score order per category."""
    out = {}
    for cat in ha.CATS:
        ds = sorted(rec["dets"][cat], key=lambda d: -d[0])
        out[cat] = [(f"{LETTER[cat]}{j + 1}", float(s)) for j, (s, _) in enumerate(ds)]
    return out


def rescore_doc(lay: RunLayout, pc: Dict[str, Any], run: str = "a") -> Dict[str, Any]:
    recs = [r for r in load_run(lay, run) if "items_v1" in r]
    tr = Truths(lay, pc)
    v1 = [{"frame": r["frame"], "items": items_for(r, tr.ids(r["scene"], "v1"))[0]} for r in recs]
    doc: Dict[str, Any] = {"run": run, "frames": len(recs), "v1": ha.score_frames(v1)}
    if tr.mapping:
        v2, la = [], Counter()
        for r in recs:
            it, l2 = items_for(r, tr.ids(r["scene"], "v2"))
            v2.append({"frame": r["frame"], "items": it})
            la.update(l2)
        doc["v2"] = ha.score_frames(v2)
        doc["v2_lookalike_fp"] = {**{c: la[c] for c in ha.CATS}, "all": sum(la.values())}
        rows = audited_rows(lay)
        if rows:
            by = {r["frame"]: r for r in recs}
            dk = {int(r["frame"]): det_keys(by[int(r["frame"])]) for r in rows}
            doc["audited"] = ha.score_audited(rows, dk)
            judged = {int(r["frame"]): [c for c in ha.CATS if r.get(f"n_{c}", "") not in ("", "unsure")] for r in rows}
            for ver, frames in (("v1_on_audited", v1), ("v2_on_audited", v2)):
                sub = [{"frame": fr["frame"], "items": {c: fr["items"][c] for c in judged[fr["frame"]]}}
                       for fr in frames if fr["frame"] in judged]
                doc[ver] = ha.score_frames(sub)
            doc["audited_frames"] = len(rows)
    return doc


def reading(doc: Dict[str, Any]) -> Dict[str, Any]:
    """The pre-set reading (rules §6) on 'all'."""
    v1 = doc["v1"]["all"]["ap50"]
    v2 = doc.get("v2", {}).get("all", {}).get("ap50")
    au = doc.get("audited", {}).get("all", {}).get("ap50")
    if v2 is None or au is None:
        return {"reading": "pending", "v1": v1, "v2": v2, "audited": au}
    if v2 >= 0.40 or v2 >= 3 * v1:
        r = "mostly a labelling artefact"
    elif v2 < 0.20 and au < 0.25:
        r = "real domain shift"
    else:
        r = "mixed"
    share = (v2 - v1) / (au - v1) if au > v1 else None
    return {"reading": r, "v1": v1, "v2": v2, "audited": au, "labelling_share": share}


def cmd_rescore(args) -> None:
    lay, pc = layout(args)
    doc = rescore_doc(lay, pc, args.run)
    doc["reading"] = reading(doc)
    ref = json.loads(lay.resolve(pc["source"]["domain_shift"]).read_text())["by_category"]
    doc["row3"] = {"exact_full_precision": all(doc["v1"].get(k) == ref[k] for k in ref),
                   "equal_3_decimals": all(ha.fmt(doc["v1"][k][m]) == ha.fmt(ref[k][m]) for k in ref
                                           for m in ("ap50", "precision", "recall", "fa_per_free"))}
    text = json.dumps(doc, indent=1, sort_keys=True) + "\n"
    tables = lay.base / "tables"
    tables.mkdir(exist_ok=True)
    name = "rescore.json" if args.run == "a" else f"rescore_run_{args.run}.json"
    if args.check:
        old = (tables / name).read_text()
        same = old == text
        (lay.base / "checks").mkdir(exist_ok=True)
        write_text_atomic(lay.base / "checks" / f"rescore_twice_{args.run}.json", json.dumps({"identical": same}) + "\n")
        print(f"[{now()}] rescore --check run {args.run}: identical = {same}", flush=True)
        if not same:
            raise SystemExit(5)
        return
    write_text_atomic(tables / name, text)
    if args.run != "a":
        print(f"[{now()}] rescore run {args.run}: v1 all AP50 {doc['v1']['all']['ap50']}", flush=True)
        return
    head = "| category | AP50 | precision | recall | false alarms / target-free picture | counted instances | target-free pictures |"
    sep = "|---|---|---|---|---|---|---|"
    L = ["# A4 · re-score of the 15b H3 frames (rules p15d_rules.md §5)", "",
         f"{doc['frames']} frames (run a). Row 3: truth v1 = 15b exactly at full precision: **{doc['row3']['exact_full_precision']}**; "
         f"at 3 decimals: **{doc['row3']['equal_3_decimals']}**.", "", "## (i) truth v1 (15b's instance lists)", "", head, sep]
    L += table_rows(doc["v1"])
    if "v2" in doc:
        L += ["", "## (ii) truth v2 (mapping v2)", "", head + " FP on look-alikes |", sep + "---|"]
        L += table_rows(doc["v2"], doc["v2_lookalike_fp"])
    if "audited" in doc:
        L += ["", f"## (iii) audited frames ({doc['audited_frames']}; auditor's labels as truth; judged categories only)", "",
              "| category | AP50 audited | AP50 v1 (same frames) | AP50 v2 (same frames) | precision audited / v1 / v2 | "
              "recall audited / v1 / v2 | counted audited / v1 / v2 | unsure detections |", "|---|---|---|---|---|---|---|---|"]
        for key in list(ha.CATS) + ["all"]:
            a, b, c = doc["audited"].get(key), doc["v1_on_audited"].get(key), doc["v2_on_audited"].get(key)
            if a is None:
                continue
            L.append(f"| {key} | {ha.fmt(a['ap50'])} | {ha.fmt(b['ap50'])} | {ha.fmt(c['ap50'])} | "
                     f"{ha.fmt(a['precision'])} / {ha.fmt(b['precision'])} / {ha.fmt(c['precision'])} | "
                     f"{ha.fmt(a['recall'])} / {ha.fmt(b['recall'])} / {ha.fmt(c['recall'])} | "
                     f"{a['counted']} / {b['counted']} / {c['counted']} | {a['unsure_dets']} |")
    rd = doc["reading"]
    L += ["", "## Pre-set reading (rules §6)", "",
          f"AP50 all: v1 {ha.fmt(rd['v1'])}, v2 {ha.fmt(rd.get('v2'))}, audited {ha.fmt(rd.get('audited'))} → **{rd['reading']}**"
          + (f" (labelling share {ha.fmt(rd.get('labelling_share'))})" if rd.get("labelling_share") is not None else "")]
    write_text_atomic(tables / "rescore.md", "\n".join(L) + "\n")
    print("\n".join(L), flush=True)


# --- A3 frame sheets ---------------------------------------------------------------------------------------------------
def overlay(img: np.ndarray, sem: np.ndarray, comps: Dict[int, List[Dict[str, Any]]], ids_by_cat: Dict[str, List[int]],
            cats: Sequence[str], lookalike: bool) -> np.ndarray:
    """Truth panel: counted components filled in the category colour + box; ignored ones: thin box only;
    look-alikes (v2) filled grey."""
    import cv2

    out = img.copy()
    fill = out.copy()
    groups = [(c, ids_by_cat.get(c, [])) for c in cats] + ([(ha.LOOKALIKE, ids_by_cat.get(ha.LOOKALIKE, []))] if lookalike else [])
    for cat, ids in groups:
        col = COLOUR.get(cat, (150, 150, 150))
        for sid in ids:
            if int(sid) not in comps:
                continue
            n, lab = cv2.connectedComponents((sem == sid).astype(np.uint8), connectivity=8)
            for j, c in enumerate(comps[int(sid)], start=1):
                x0, y0, x1, y1 = (int(v) for v in c["box"])
                if cat == ha.LOOKALIKE:
                    fill[lab == j] = col
                    continue
                if c["counted"]:
                    fill[lab == j] = col
                    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), col, 2)
                else:
                    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), col, 1)
    return cv2.addWeighted(fill, 0.45, out, 0.55, 0)


def det_panel(img: np.ndarray, rec: Dict[str, Any], cats: Sequence[str]) -> np.ndarray:
    import cv2

    out = img.copy()
    keys = det_keys(rec)
    for cat in cats:
        ds = sorted(rec["dets"][cat], key=lambda d: -d[0])
        for (key, s), (_, b) in zip(keys[cat], ds):
            x0, y0, x1, y1 = (int(round(v)) for v in b)
            cv2.rectangle(out, (x0, y0), (x1, y1), COLOUR[cat], 2)
            cv2.putText(out, f"{key} {s:.2f}", (x0 + 2, max(y0 + 12, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, f"{key} {s:.2f}", (x0 + 2, max(y0 + 12, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def cmd_frame_sheets(args) -> None:
    import cv2

    lay, pc = layout(args)
    fc = pc["frames"]
    recs = [r for r in load_run(lay, "a") if "items_v1" in r]
    by = {r["frame"]: r for r in recs}
    sel = ha.select_frames(recs, int(fc["seed"]), int(fc["per_cat"]), int(fc["free"]))
    if args.frames:
        sel = [{"frame": int(x), "scene": by[int(x)]["scene"], "focus": "free", "pool": "dry"} for x in args.frames.split(",")]
    out = lay.base / "audit" / "frames"
    out.mkdir(parents=True, exist_ok=True)
    tr = Truths(lay, pc)
    run = lay.base / "frames" / "run_a"
    per = int(fc["per_sheet"])
    cap = 22
    rows_csv = []
    for s0 in range(0, len(sel), per):
        chunk = sel[s0:s0 + per]
        sheet = np.full((len(chunk) * (H + cap), 4 * W + 3 * 4, 3), 255, np.uint8)
        name = f"sheet_{s0 // per + 1:03d}.png"
        for j, s in enumerate(chunk):
            rec = by[s["frame"]]
            cats = list(ha.CATS) if s["focus"] == "free" else [s["focus"]]
            img = cv2.imread(str(run / "img" / f"{s['frame']:04d}.jpg"))
            sem = cv2.imread(str(run / "sem" / f"{s['frame']:04d}.png"), cv2.IMREAD_UNCHANGED).astype(np.int64)
            comps = unpack_comps(rec)
            v1 = tr.ids(s["scene"], "v1")
            panels = [img, overlay(img, sem, comps, v1, cats, False)]
            if tr.mapping:
                v2 = tr.ids(s["scene"], "v2")
                panels.append(overlay(img, sem, comps, v2, cats, True))
                it2, _ = items_for(rec, v2)
            else:
                panels.append(np.full_like(img, 230))
                it2 = None
            panels.append(det_panel(img, rec, cats))
            y = j * (H + cap)
            for p, panel in enumerate(panels):
                sheet[y + cap:y + cap + H, p * (W + 4):p * (W + 4) + W] = panel
            it1 = rec["items_v1"]
            def st(it, c):  # noqa: E306
                return "-" if it is None else f"{it[c]['status'][:3]}{it[c]['counted']}"
            txt = (f"#{s['frame']} {s['scene'][:20]} focus={s['focus']} ({s['pool']}) | v1 " +
                   " ".join(f"{LETTER[c]}:{st(it1, c)}" for c in cats) + " | v2 " + " ".join(f"{LETTER[c]}:{st(it2, c)}" for c in cats))
            cv2.putText(sheet, txt, (4, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            keys = det_keys(rec)
            rows_csv.append({"sheet": name, "row": j + 1, "frame": s["frame"], "scene": s["scene"], "focus": s["focus"],
                             "pool": s["pool"], "v1": " ".join(f"{c}:{st(it1, c)}" for c in cats),
                             "v2": " ".join(f"{c}:{st(it2, c)}" for c in cats),
                             "det_keys": " ".join(k for c in cats for k, _ in keys[c]),
                             **{f"n_{c}": "" for c in ha.CATS}, "present": "", "v1_ok": "", "v2_ok": "", "dets": "", "note": ""})
        cv2.imwrite(str(out / name), sheet)
    write_text_atomic(out / "selection.json", json.dumps(sel, indent=0) + "\n")
    with open(out / "frames_template.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)
    print(f"[{now()}] frame-sheets: {len(sel)} frames on {math.ceil(len(sel) / per)} sheets "
          f"({Counter(s['focus'] for s in sel)}; pools {Counter(s['pool'] for s in sel)})", flush=True)


# --- A5 exam check (geometry only) ---------------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def exam_hashes(lay: RunLayout, pc: Dict[str, Any]) -> Dict[str, str]:
    d = lay.resolve(pc["source"]["exam_set"])
    return {f.name: sha256(f) for f in sorted(d.iterdir()) if f.is_file()}


def cmd_exam(args) -> None:
    import habitat_sim

    from mapmad_sim.hssd_set import GeometryScene, HssdRules
    from mapmad_sim.search_wire import camera_wire

    lay, pc = layout(args)
    mapping = load_mapping(lay)
    assert mapping, "mapping_v2.json first"
    nt = names_table()
    before = exam_hashes(lay, pc)
    eps = json.loads((lay.resolve(pc["source"]["exam_set"]) / "episodes.json").read_text())["episodes"]
    rules = HssdRules.from_config(lay.cfg["hssd"]["rules"], camera=camera_wire(lay.cfg["camera"]))
    by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in eps:
        by_scene[e["home"]].append(e)
    rows = []
    glog = lay.base / "audit" / "geometry_opens.jsonl"
    for scene in sorted(by_scene)[: args.limit_scenes or None]:
        with open(glog, "a") as f:
            f.write(json.dumps({"time": time.strftime("%F %T"), "step": "A5 exam (geometry, no sensor)", "scene": scene}) + "\n")
        with GeometryScene(scene) as gs:
            assert not gs.sim._sensors
            boxes = {b["object_id"]: b for b in gs.boxes()}
            rom = gs.sim.get_rigid_object_manager()
            objs = {int(o.object_id): h for h, o in rom.get_objects_by_handle_substring("").items()}
            v2ids = ha.ids_by_category(objs, nt, mapping, "v2", hssd_semantic_id)
            v1ids = ha.ids_by_category(objs, nt, mapping, "v1", hssd_semantic_id)
            vp_cache: Dict[int, List[List[float]]] = {}
            for e in by_scene[scene]:
                cat = e["target"]["category"]
                cur = set(e["target"]["category_ids"])
                new = set(v2ids.get(cat, []))
                added, removed = sorted(new - cur), sorted(cur - new)
                closer, best = False, math.inf
                start = np.asarray(e["start_position"], np.float64)
                for sid in added:
                    oid = sid - 1
                    if oid not in boxes:
                        continue
                    if oid not in vp_cache:
                        b = boxes[oid]
                        inst = {"object_id": oid, "centre": [float(v) for v in (b["lo"] + b["hi"]) / 2.0],
                                "size": [float(v) for v in b["hi"] - b["lo"]], "support": gs.support(oid, b["lo"], b["hi"])}
                        vp_cache[oid] = gs.view_points(inst, rules)
                    same = [vp for vp in vp_cache[oid] if abs(vp[1] - start[1]) <= rules.same_storey_dy_m]
                    best = min(best, gs.geodesic(start, same))
                if best < float(e["start_geodesic_m"]):
                    closer = True
                rows.append({"episode_id": e["episode_id"], "scene": scene, "category": cat, "v1": len(cur), "v2": len(new),
                             "added": len(added), "removed": len(removed), "invalid": not new,
                             "v1_matches_names": sorted(cur) == sorted(v1ids.get(cat, [])),
                             "closer": closer, "closer_geodesic_m": None if not math.isfinite(best) else round(best, 3),
                             "start_geodesic_m": e["start_geodesic_m"], "changed_half": (len(added) + len(removed)) >= 0.5 * max(len(cur), 1)})
        print(f"[{now()}] exam {scene}: {len(by_scene[scene])} episodes", flush=True)
    after = exam_hashes(lay, pc)
    n = len(rows)
    cats = Counter(r["category"] for r in rows)
    valid = Counter(r["category"] for r in rows if not r["invalid"])
    doc = {"episodes": n, "rows": rows, "sha256_before": before, "sha256_after": after, "unchanged": before == after,
           "summary": {"any_change": sum(r["added"] > 0 or r["removed"] > 0 for r in rows),
                       "added_any": sum(r["added"] > 0 for r in rows), "removed_any": sum(r["removed"] > 0 for r in rows),
                       "instances_added": sum(r["added"] for r in rows), "instances_removed": sum(r["removed"] for r in rows),
                       "invalid": sum(r["invalid"] for r in rows), "closer": sum(r["closer"] for r in rows),
                       "changed_half": sum(r["changed_half"] for r in rows),
                       "v1_name_mismatch": sum(not r["v1_matches_names"] for r in rows),
                       "per_category_now": dict(cats), "per_category_valid_v2": dict(valid)}}
    a = lay.base / "audit"
    write_text_atomic(a / "exam_truth_v2.json", json.dumps(doc, indent=1) + "\n")
    s = doc["summary"]
    L = ["# A5 · HSSD exam set under truth v2 — PROPOSAL ONLY (rules p15d_rules.md §7)", "",
         f"The frozen exam set ({n} episodes) is **not changed**: files read only, sha256 before = after: **{doc['unchanged']}**. "
         "No picture: the scenes were opened as geometry only (no sensor, no renderer), as 15b's H2. The decision is Naz's, in the "
         "final-exam kickoff.", "",
         "| what | episodes |", "|---|---|",
         f"| goal set would change (any instance added or removed) | {s['any_change']} |",
         f"| gain >= 1 goal instance | {s['added_any']} (+{s['instances_added']} instances) |",
         f"| lose >= 1 goal instance | {s['removed_any']} (−{s['instances_removed']} instances) |",
         f"| goal set changes by >= 50 % | {s['changed_half']} |",
         f"| no goal left (invalid under v2) | {s['invalid']} |",
         f"| a v2-added goal is closer (walking distance to its view points < start_geodesic_m) | {s['closer']} |",
         f"| v1 check: episode ids = the 15b names in the scene (should be all) | {n - s['v1_name_mismatch']} / {n} |", "",
         "| category | episodes now | still valid under v2 | episodes with a change | closer goal |", "|---|---|---|---|---|"]
    for c in ha.CATS:
        rr = [r for r in rows if r["category"] == c]
        L.append(f"| {c} | {len(rr)} | {valid.get(c, 0)} | {sum(r['added'] > 0 or r['removed'] > 0 for r in rr)} | "
                 f"{sum(r['closer'] for r in rr)} |")
    write_text_atomic(a / "exam_truth_v2.md", "\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def cmd_guardcheck(args) -> None:
    lay, pc = layout(args)
    g = guard()
    log = lay.base / "audit" / "render_guard.jsonl"
    rows = [json.loads(ln) for ln in log.read_text().splitlines()] if log.exists() else []
    bad = [r for r in rows if not r["dev_pool"] or r["scene"] in g["_exam"] or r["scene"] not in set(g["dev_pool"])]
    rec_f = lay.base / "checks" / "exam_sha256_before.json"
    now_h = exam_hashes(lay, pc)
    if not rec_f.exists():
        (lay.base / "checks").mkdir(exist_ok=True)
        write_text_atomic(rec_f, json.dumps(now_h, indent=1) + "\n")
    before = json.loads(rec_f.read_text())
    res = {"renders": len(rows), "scenes": len({r["scene"] for r in rows}), "non_dev": bad[:20], "n_non_dev": len(bad),
           "exam_sha256_unchanged": before == now_h, "pass": not bad and before == now_h}
    write_text_atomic(lay.base / "checks" / "guardcheck.json", json.dumps(res, indent=1) + "\n")
    print(json.dumps(res), flush=True)
    if not res["pass"]:
        raise SystemExit(6)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("names", "names-table", "thumbs", "thumb-sheets", "mapping", "frames", "compare", "frame-sheets",
                 "rescore", "exam", "guardcheck"):
        s = sub.add_parser(name)
        s.add_argument("--config", type=Path, required=True)
        if name in ("names", "frames"):
            s.add_argument("--worker", type=int, default=0)
            s.add_argument("--workers", type=int, default=1)
        if name in ("thumbs", "frames"):
            s.add_argument("--gpu", type=int, required=True)
        if name == "names":
            s.add_argument("--scenes", default="")
        if name == "thumbs":
            s.add_argument("--names", default="")
        if name == "frames":
            s.add_argument("--recog-port", type=int, required=True)
            s.add_argument("--run", choices=("a", "b"), required=True)
        if name in ("frames", "frame-sheets"):
            s.add_argument("--frames", default="")
        if name == "exam":
            s.add_argument("--limit-scenes", type=int, default=0)  # DRY only
        if name == "rescore":
            s.add_argument("--run", default="a")
            s.add_argument("--check", action="store_true")
    a = ap.parse_args()
    {"names": cmd_names, "names-table": cmd_names_table, "thumbs": cmd_thumbs, "thumb-sheets": cmd_thumb_sheets,
     "mapping": cmd_mapping, "frames": cmd_frames, "compare": cmd_compare, "frame-sheets": cmd_frame_sheets,
     "rescore": cmd_rescore, "exam": cmd_exam, "guardcheck": cmd_guardcheck}[a.cmd](a)


if __name__ == "__main__":
    main()
