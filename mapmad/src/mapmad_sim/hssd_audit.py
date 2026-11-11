"""Phase 15d HSSD truth audit (p15d_rules.md): pure helpers, no simulator and no model.

Is the FT detector's AP50 0.078 on HSSD dev renders (15b H3) real, or do HSSD's object names give a wrong "correct
answer"? This module holds what the audit decides with:

- `NameTable`: object template hash -> its HSSD name (metadata/hssd_obj_semantics_condensed.csv, primary category =
  the field 15b's mapping used), with the fallback of rules §2 (fpmodels `main_category` as `meta:<x>`, else
  `unnamed`) and the extra fields HSSD provides (condensed category, WordNet synset, main / super category);
- `V1_MAPPING`: 15b's name -> category mapping (hssd_set.CATEGORY_NAMES, unambiguous names only);
- `draw_instances` / `vote` / `mapping_v2`: the name audit (3 thumbnails per name, seed 15701; pre-set rule: >= 2 of 3
  thumbnails clearly one category -> that category, >= 2 look-alikes -> look-alike, else other; < 2 viewable ->
  not audited = the 15b mapping stays);
- `truth_items` / `score_frames`: 15b H3's truth and scoring (p15b_hssd_h3.py) re-done from saved per-object
  components, so any mapping can be scored without a new render; `score_frames` on 15b's own records must give 15b's
  numbers bit for bit;
- `select_frames`: the 140 audited frames (seed 15702);
- `score_audited`: the 140 frames scored with the auditor's own labels as truth.
"""

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from mapmad_sim.hssd_set import CATEGORY_NAMES, template_hash
from mapmad_sim.photo_scoring import Det, ap50, iou

CATS: Tuple[str, ...] = tuple(CATEGORY_NAMES)  # chair, sofa, bed, toilet, tv_monitor, plant (15b H3's item order)
LOOKALIKE = "lookalike"
OTHER = "other"
LABELS: Tuple[str, ...] = CATS + (LOOKALIKE, OTHER)
V1_MAPPING: Dict[str, str] = {n: c for c, names in CATEGORY_NAMES.items() for n in names}
REF_15B = {"ap50": 0.078, "precision": 0.128, "recall": 0.220, "fa_per_free": 0.101}  # 15b H3, all, 3 decimals


# --- names --------------------------------------------------------------------------------------------------------
class NameTable:
    """Object template hash -> HSSD name + the other class fields HSSD provides (module docstring)."""

    def __init__(self, metadata_dir: Path) -> None:
        self.fields: Dict[str, Dict[str, str]] = {}
        with open(Path(metadata_dir) / "hssd_obj_semantics_condensed.csv", newline="") as f:
            rows = csv.reader(f)
            next(rows)
            for r in rows:
                if r:
                    self.fields[r[0].strip()] = {"primary": r[4].strip() if len(r) > 4 else "",
                                                 "condensed": r[3].strip() if len(r) > 3 else ""}
        with open(Path(metadata_dir) / "fpmodels-with-decomposed.csv", newline="") as f:
            for r in csv.DictReader(f):
                d = self.fields.setdefault(r["id"].strip(), {"primary": "", "condensed": ""})
                d.update({"wnsynset": r.get("wnsynsetkey", "").strip(), "main_category": r.get("main_category", "").strip(),
                          "super_category": r.get("super_category", "").strip()})

    def field(self, key: str, field: str) -> str:
        """A field of an object key (part key or template hash), else of its parent template."""
        v = self.fields.get(key, {}).get(field, "")
        return v or self.fields.get(template_hash(key), {}).get(field, "")

    def name(self, key: str) -> str:
        """The audited name of an object key (rules v2 §2): the decomposed part's own primary category when HSSD lists
        one, else the parent template's; else `meta:<main_category>` (own, then parent); else `unnamed`."""
        for k in (key, template_hash(key)):
            if self.fields.get(k, {}).get("primary"):
                return self.fields[k]["primary"]
        for k in (key, template_hash(key)):
            if self.fields.get(k, {}).get("main_category"):
                return "meta:" + self.fields[k]["main_category"]
        return "unnamed"

    def name_15b(self, key: str) -> str:
        """15b's name: always the parent template's primary category (hssd_set.category_table + template_hash)."""
        return self.fields.get(template_hash(key), {}).get("primary", "")


def object_hash(handle: str) -> str:
    """Template hash of a rigid-object handle ('<hash>_:0003') or template path (decomposed parts -> the parent)."""
    return template_hash(handle)


def part_key(handle: str) -> str:
    """Object key of a rigid-object handle or template path: the template id INCLUDING a decomposed part's suffix
    ('<hash>_part_3_:0000' -> '<hash>_part_3'; '<hash>_:0001' -> '<hash>')."""
    return re.split(r"_:", Path(handle).name.split(".")[0])[0]


# --- name audit ---------------------------------------------------------------------------------------------------
def draw_instances(by_name: Dict[str, List[Tuple[str, int]]], k: int, seed: int,
                   skip_scenes: Iterable[str] = ()) -> Dict[str, List[Tuple[str, int]]]:
    """k (scene, object_id) instances per name, seeded: one shuffle per name (names in sorted order, one generator),
    distinct scenes first, then any. Instances in skip_scenes are never drawn."""
    rng = np.random.default_rng(seed)
    skip = set(skip_scenes)
    out = {}
    for name in sorted(by_name):
        pool = sorted(i for i in by_name[name] if i[0] not in skip)
        order = [pool[j] for j in rng.permutation(len(pool))]
        pick, scenes = [], set()
        for inst in order:
            if len(pick) < k and inst[0] not in scenes:
                pick.append(inst)
                scenes.add(inst[0])
        for inst in order:
            if len(pick) < k and inst not in pick:
                pick.append(inst)
        out[name] = pick
    return out


def vote(labels: Sequence[str]) -> Tuple[str, str]:
    """Pre-set rule (rules §3) on one name's thumbnail labels (viewable thumbnails only; 'unsure' counts as no
    vote) -> (v2 label, reason). < 2 viewable -> ('not_audited', ...)."""
    if len(labels) < 2:
        return "not_audited", f"{len(labels)} viewable thumbnail(s)"
    c = Counter(labels)
    for cat in CATS:
        if c[cat] >= 2:
            return cat, f"{c[cat]}/{len(labels)} {cat}"
    if c[LOOKALIKE] >= 2:
        return LOOKALIKE, f"{c[LOOKALIKE]}/{len(labels)} look-alike"
    return OTHER, "no label on >= 2 thumbnails: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items()))


def mapping_v2(names: Dict[str, int], labels: Dict[str, List[str]], min_instances: int) -> Dict[str, Dict[str, Any]]:
    """name -> {v1, v2, status, reason}. Audited names (>= min_instances in dev) take the vote; names below that or
    not viewable keep the 15b mapping (v1)."""
    out = {}
    for name, n in sorted(names.items()):
        v1 = V1_MAPPING.get(name, "")
        if n < min_instances:
            out[name] = {"v1": v1, "v2": v1, "status": "below_min", "reason": f"{n} instance(s) in dev"}
            continue
        lab, why = vote(labels.get(name, []))
        if lab == "not_audited":
            out[name] = {"v1": v1, "v2": v1, "status": "not_audited", "reason": why}
        else:
            out[name] = {"v1": v1, "v2": lab if lab in CATS else "", "status": "audited", "reason": why,
                         "negative": lab if lab not in CATS else ""}
    return out


def category_of(name: str, mapping: Dict[str, Dict[str, Any]], version: str) -> str:
    """'' if the name is not a target under that mapping version (v1 / v2)."""
    if version == "v1":
        return V1_MAPPING.get(name, "")
    return mapping.get(name, {}).get("v2", V1_MAPPING.get(name, ""))


def ids_by_category(objects: Dict[int, str], names: NameTable, mapping: Dict[str, Dict[str, Any]],
                    version: str, semantic_id: Callable[[int], int]) -> Dict[str, List[int]]:
    """Semantic ids per category for one scene (objects: object_id -> rigid-object handle); v1 = 15b's names and
    mapping, v2 = object-level names (NameTable.name) and mapping v2; key LOOKALIKE = the ids of look-alike names
    (v2 only; for reporting false alarms on them)."""
    out: Dict[str, List[int]] = defaultdict(list)
    for oid, handle in objects.items():
        key = part_key(handle)
        n = names.name_15b(key) if version == "v1" else names.name(key)
        cat = category_of(n, mapping, version)
        if cat:
            out[cat].append(semantic_id(oid))
        elif version == "v2" and mapping.get(n, {}).get("negative") == LOOKALIKE:
            out[LOOKALIKE].append(semantic_id(oid))
    return {c: sorted(v) for c, v in out.items()}


# --- truth + scoring (15b H3, from saved components) -------------------------------------------------------------
def truth_items(comps: Dict[int, List[Dict[str, Any]]], ids: Sequence[int], shape: Tuple[int, int]) -> Tuple[
        str, List[Dict[str, Any]], np.ndarray]:
    """One category in one frame: (status, its components in 15b order, ignore mask). comps = semantic id -> its
    connected components (box, pixels, median_depth, counted) in cv2 order; ids sorted as 15b's instance_ids."""
    cl = [c for i in ids for c in comps.get(int(i), [])]
    ign = np.zeros(shape, np.float32)
    for c in cl:
        if not c["counted"]:
            x0, y0, x1, y1 = c["box"]
            ign[y0:y1, x0:x1] = np.maximum(ign[y0:y1, x0:x1], 1.0)
    status = "positive" if any(c["counted"] for c in cl) else ("free" if not cl else "ignore_only")
    return status, cl, ign


def score_frames(frames: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """15b H3's score (p15b_hssd_h3.cmd_score), unchanged: frames = [{frame, items: {cat: {status, counted, dets:
    [[score, TP|FP|IGN], ...]}}}] -> per category + 'all': ap50, precision, recall, counted, positive_items,
    free_items, fa_per_free."""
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
                    p["fp_free"] = p.get("fp_free", 0) + sum(lab == "FP" for _, lab in it["dets"])
    res = {}
    for key, p in per.items():
        tp = sum(d.pix == "TP" for d in p["dets"])
        fp = sum(d.pix == "FP" for d in p["dets"])
        res[key] = {"ap50": ap50(p["dets"], p["npos"]), "precision": tp / (tp + fp) if tp + fp else None,
                    "recall": tp / p["npos"] if p["npos"] else None, "counted": p["npos"], "positive_items": p["pos_items"],
                    "free_items": p["free"], "fa_per_free": p.get("fp_free", 0) / p["free"] if p["free"] else None}
    return res


def lookalike_hit(box: Sequence[float], comps: Sequence[Dict[str, Any]]) -> bool:
    """A detection lies on a look-alike: IoU >= 0.5 with one of its components, or >= 50 % of the detection box
    inside one component's box."""
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    for c in comps:
        b = c["box"]
        if iou(box, b) >= 0.5:
            return True
        ix = max(0.0, min(box[2], b[2]) - max(box[0], b[0]))
        iy = max(0.0, min(box[3], b[3]) - max(box[1], b[1]))
        if ix * iy / area >= 0.5:
            return True
    return False


# --- frame audit --------------------------------------------------------------------------------------------------
def select_frames(frames: Sequence[Dict[str, Any]], seed: int, per_cat: int, n_free: int) -> List[Dict[str, Any]]:
    """The audited frames (rules §4): per category (CATS order) per_cat frames, half where 15b's truth says present
    (status positive) and half where only the detector does (>= 1 detection, truth not positive), the other half
    filling a shortfall; then n_free frames free of every category under 15b's truth. A frame is used once.
    frames = run records with `items_v1` ({cat: {status, dets}}). -> [{frame, scene, focus, pool}]."""
    rng = np.random.default_rng(seed)
    used: set = set()
    out = []
    order = sorted(frames, key=lambda r: r["frame"])
    for cat in CATS:
        truth = [r for r in order if r["items_v1"][cat]["status"] == "positive"]
        det = [r for r in order if r["items_v1"][cat]["status"] != "positive" and r["items_v1"][cat]["dets"]]
        pools = {"truth": [truth[j] for j in rng.permutation(len(truth))],
                 "detector": [det[j] for j in rng.permutation(len(det))]}
        want = {"truth": per_cat // 2, "detector": per_cat - per_cat // 2}
        got: Dict[str, List[Dict[str, Any]]] = {"truth": [], "detector": []}
        for key in ("truth", "detector"):
            for r in pools[key]:
                if len(got[key]) >= want[key]:
                    break
                if r["frame"] not in used:
                    got[key].append(r)
                    used.add(r["frame"])
        for key, other in (("truth", "detector"), ("detector", "truth")):  # shortfall -> the other pool
            short = want[key] - len(got[key])
            for r in pools[other]:
                if short <= 0:
                    break
                if r["frame"] not in used:
                    got[other].append(r)
                    used.add(r["frame"])
                    short -= 1
        for key in ("truth", "detector"):
            out += [{"frame": r["frame"], "scene": r["scene"], "focus": cat, "pool": key} for r in got[key]]
    free = [r for r in order if r["frame"] not in used and all(it["status"] == "free" for it in r["items_v1"].values())]
    for j in rng.permutation(len(free))[:n_free]:
        r = free[int(j)]
        out.append({"frame": r["frame"], "scene": r["scene"], "focus": "free", "pool": "free"})
        used.add(r["frame"])
    return out


def parse_det_labels(text: str) -> Dict[str, str]:
    """'c1:ok;c2:fp;s1:unsure' -> {'c1': 'ok', ...} (detection key = category letter + index on the sheet)."""
    out = {}
    for part in (text or "").split(";"):
        part = part.strip()
        if part:
            k, v = part.split(":")
            out[k.strip()] = v.strip()
    return out


def score_audited(rows: Sequence[Dict[str, Any]], dets: Dict[int, Dict[str, List[Tuple[str, float]]]]) -> Dict[str, Dict[str, Any]]:
    """The audited frames with the auditor's labels as truth. rows = frames.csv rows with per category `n_<cat>`
    (real instances counted by eye: >= ~200 px, <= 4 m; '' = not judged) and `dets` ('<key>:ok|fp|unsure' per
    detection); dets = frame -> category -> [(key, score)]. ok = TP, fp = FP, unsure = IGN; npos = the counted
    instances. Only categories judged on a frame are scored there. -> per category + 'all' (ap50, precision, recall,
    counted, fa_per_free = false alarms per frame judged free of that category, unsure detections)."""
    frames = []
    unsure = Counter()
    for r in rows:
        f = int(r["frame"])
        labs = parse_det_labels(r.get("dets", ""))
        items = {}
        for cat in CATS:
            n = r.get(f"n_{cat}", "")
            if n in ("", None, "unsure"):
                continue
            n = int(n)
            dl = []
            for key, s in dets.get(f, {}).get(cat, []):
                v = labs.get(key, "fp")
                dl.append([s, {"ok": "TP", "fp": "FP", "dup": "FP"}.get(v, "IGN")])
                unsure[cat] += v == "unsure"
            items[cat] = {"status": "positive" if n > 0 else "free", "counted": n, "dets": dl}
        frames.append({"frame": f, "items": items})
    res = score_frames(frames)
    for k in res:
        res[k]["unsure_dets"] = unsure[k] if k != "all" else sum(unsure.values())
    return res


def fmt(x: Optional[float]) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


__all__ = ["CATS", "LABELS", "LOOKALIKE", "OTHER", "V1_MAPPING", "NameTable", "draw_instances", "vote", "mapping_v2",
           "category_of", "ids_by_category", "truth_items", "score_frames", "lookalike_hit", "select_frames",
           "score_audited", "parse_det_labels", "object_hash", "part_key", "fmt"]
