"""Phase 15a VLM check at the stop (simulator side; search_v2 setting `stop_check`; kickoff §3 item 3, p15a_rules.md
§4). Plain words: when the stop rule wants to stop, the robot first looks at the spot and asks Qwen3-VL "is there a
<target> inside the marked box?". Yes -> it stops. No -> the spot is remembered as wrong and the search goes on.
Unsure -> it drives closer once and asks again; a second unsure counts as no.

Per control step t >= 1 (after the frame's rule value), `VlmCheck.step`:
- **idle:** the *gated* rule value (search_exam.rule_value's cells: <= 1.0 m ahead, +-30 deg, seen from >= 2 views,
  minus every cell within spot_m (0.5 m) of a rejected spot) >= tau -> the rule *fires* on its strongest cell (ties:
  first in row-major order). The cell in this frame's view -> ask now; else **turn** in place toward it.
- **turn** (<= turn_steps = 20 steps; arm F's steering, mode "arrived" with face_yaw = the bearing to the cell): the
  cell in view -> ask; facing it (within the teacher's face tolerance) but still not in view, or 20 steps used ->
  **unasked**: the robot stops at the firing step, exactly as P* would.
- **ask** (variant V1 = the newest frame that sees the cell; V3 = up to the 3 newest frames that see it, from the last
  `buffer` = 40 frames; each picture = the full frame with the asked box drawn): box = the frame's recogniser box
  covering the cell with the largest map value (ties: more mask pixels), else the cell's projection (14a's
  cell_box); no box -> "unsure" without a call. Answer = the first word: yes | no, anything else unsure.
  - yes -> stop at this step (`stop`), the check is done (the robot drives on unchecked; the run still drives
    max_steps, so oracle success means what it meant in P*);
  - no -> reject: the cell's centre joins `rejected` (the gated rule and A-mark both skip a spot_m disk around it);
  - unsure (first) -> **approach** once: the A-mark goal (nearest free point <= goal_m = 0.9 m of the cell), arm F's
    planner, <= approach_steps = 60 steps; arrived and facing it, timeout or no path -> ask again; unsure again ->
    reject. No free point -> reject.
- **done:** after a stop nothing more is checked.
The robot is steered by the check only in turn / approach (`steer` True; the NoMaD side steers as A-mark, W4 has
priority). Every ask is logged with its simulator truth (14a Decision 10: map = the cell within 1.0 m of a usable
instance's box; picture = a true instance's box covers >= 25 % of the asked box), which never changes a decision.

Answers are cached by (model, variant, question, episode, step, sha256 of the pictures) in `cache_dir` (one JSON per
key); cache "on" reads a stored answer, "off" always asks the model (and stores the answer). A re-run therefore gives
the same answers. VLM server: mapmad_recog.server --model qwen3vl (one per GPU, `--clients` > 1); the server must hold
the model the arm asks for (model guard), else the run fails.
"""

import hashlib
import json
import math
import os
import time
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mapmad_sim.explorer import APPROACH, ARRIVED, OwnMap, SeenInstance, TeacherSpec, TeacherState, teacher_step
from mapmad_sim.search_exam import RuleSpec, ahead_cells, cell_centre, nearest_free

QUESTION = "Is there a {word} inside the marked box? Answer yes, no, or unsure."  # 14a's question (three answers)
VARIANT_FRAMES = {"v1": 1, "v3": 3}
STATES = ("idle", "turn", "approach", "done")
EVENTS = ("fire", "asked", "yes", "no", "unsure", "unasked", "rejected", "approach", "no_free", "stop")


def answer_of(text: str) -> str:
    """yes | no | unsure from the model's text (first word, lower case, punctuation stripped; 14a's parser)."""
    words = text.strip().lower().replace(".", " ").replace(",", " ").replace("!", " ").split()
    w = words[0] if words else ""
    return w if w in ("yes", "no") else "unsure"


def cell_box(cell_xy: Tuple[float, float], res: float, floor_y: float, cam_tf: np.ndarray, hfov_deg: float,
             hw: Tuple[int, int]) -> Optional[List[float]]:
    """The cell's projection (corners x heights 0.05 / 1.0 m above the floor) as a padded pixel box, or None when
    behind the camera / outside the picture (14a's p14_qwen_check.cell_box)."""
    h, w = hw
    f = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    inv = np.linalg.inv(cam_tf)
    X, Y = cell_xy
    pts = []
    for dx in (-res / 2, res / 2):
        for dy in (-res / 2, res / 2):
            for hgt in (0.05, 1.0):
                p = inv @ np.array([-(Y + dy), floor_y + hgt, -(X + dx), 1.0])
                if p[2] >= -1e-3:
                    return None
                pts.append((w / 2.0 + f * p[0] / -p[2], h / 2.0 - f * p[1] / -p[2]))
    us, vs = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(us), max(us), min(vs), max(vs)
    px, py = 0.3 * (x1 - x0), 0.3 * (y1 - y0)
    box = [max(0.0, x0 - px), max(0.0, y0 - py), min(float(w), x1 + px), min(float(h), y1 + py)]
    return box if box[2] - box[0] >= 2 and box[3] - box[1] >= 2 else None


def marked(rgb: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """The full picture with the asked box drawn (red, 2 px; 14a's `marked`)."""
    import cv2

    out = np.ascontiguousarray(np.asarray(rgb, np.uint8).copy())
    cv2.rectangle(out, (int(box[0]), int(box[1])), (int(box[2]) - 1, int(box[3]) - 1), (255, 0, 0), 2)
    return out


def box_overlap(asked: Sequence[float], true: Sequence[float]) -> float:
    """Intersection area / asked-box area of two (x0, y0, x1, y1) pixel boxes (14a audit)."""
    w = min(asked[2], true[2]) - max(asked[0], true[0])
    h = min(asked[3], true[3]) - max(asked[1], true[1])
    area = max(asked[2] - asked[0], 1e-9) * max(asked[3] - asked[1], 1e-9)
    return max(w, 0.0) * max(h, 0.0) / area


def box_distance_2d(cell: Sequence[float], inst: Dict[str, Any]) -> float:
    """Horizontal distance from a 2D-frame point to an instance's Habitat box (p12_score's wrong-object test)."""
    cx, _, cz = inst["centre"]
    sx, _, sz = inst["size"]
    x, z = -cell[1], -cell[0]
    return math.hypot(max(abs(x - cx) - sx / 2.0, 0.0), max(abs(z - cz) - sz / 2.0, 0.0))


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass(frozen=True)
class VlmSpec:
    """The `stop_check` wire block (search_wire.arm_wire; p15a_stop.yaml `switches.vlm`)."""

    teacher: TeacherSpec
    rule: RuleSpec
    vlm: Dict[str, Any]  # {host, port, model}
    tau: float = 0.45
    variant: str = "v1"
    turn_steps: int = 20
    approach_steps: int = 60
    spot_m: float = 0.5
    goal_m: float = 0.9
    buffer: int = 40
    wrong_m: float = 1.0
    picture_share: float = 0.25
    cache_dir: Optional[str] = None
    cache_mode: str = "on"
    question: str = QUESTION
    max_new_tokens: int = 8

    @classmethod
    def from_wire(cls, d: Dict[str, Any], rule: RuleSpec) -> "VlmSpec":
        if d["variant"] not in VARIANT_FRAMES:
            raise ValueError(f"stop_check variant {d['variant']!r} not in {sorted(VARIANT_FRAMES)}")
        if d.get("cache_mode", "on") not in ("on", "off"):
            raise ValueError("stop_check cache_mode: on | off")
        return cls(TeacherSpec.from_config(d["spec"]), rule, dict(d["vlm"]), float(d["tau"]), str(d["variant"]),
                   int(d["turn_steps"]), int(d["approach_steps"]), float(d["spot_m"]), float(d["goal_m"]),
                   int(d["buffer"]), float(d.get("wrong_m", 1.0)), float(d.get("picture_share", 0.25)),
                   d.get("cache_dir"), str(d.get("cache_mode", "on")), str(d.get("question", QUESTION)),
                   int(d.get("max_new_tokens", 8)))


# --- the VLM connection and the answer cache ---------------------------------------------------------------------------
class VlmSource:
    """One connection to a VLM server (mapmad_recog.server --model qwen3vl), kept across episodes; reconnected once
    on a broken connection (still down -> RuntimeError "recogniser sidecar down", an infrastructure failure)."""

    def __init__(self) -> None:
        self.rec: Optional[Any] = None
        self.key: Optional[Tuple[str, int, str]] = None
        self.last_ms = 0.0

    def ensure(self, spec: Dict[str, Any]) -> None:
        key = (str(spec["host"]), int(spec["port"]), str(spec["model"]))
        if key != self.key:
            self.close()
            self._connect(key)

    def _connect(self, key: Tuple[str, int, str], wait_s: float = 1800.0) -> None:
        from mapmad_bridge import protocol
        from mapmad_sim.recogniser import connect

        host, port, model = key
        self.rec = connect(model, host, port, 0.0, 1.0, True, protocol.auth_key(), wait_s=wait_s)
        held = self.rec.info.get("model")
        if held != model:  # model guard (as the recogniser's, Phase 14b-2): never answer under another model's name
            self.rec.close()
            self.rec = None
            raise ValueError(f"VLM server on port {port} holds {held!r}, the arm asks for {model!r}")
        self.key = key

    def ask(self, images: List[np.ndarray], question: str, max_new_tokens: int) -> Dict[str, Any]:
        msg = {"cmd": "ask", "images": [np.ascontiguousarray(im, np.uint8) for im in images], "question": question,
               "max_new_tokens": int(max_new_tokens)}
        t0 = time.perf_counter()
        try:
            r = self.rec.request(msg)
        except (OSError, EOFError, RuntimeError) as exc:
            key = self.key
            self.close()
            try:
                self._connect(key, wait_s=300.0)
                r = self.rec.request(msg)
            except (OSError, EOFError, RuntimeError) as exc2:
                self.close()
                raise RuntimeError(f"recogniser sidecar down (VLM): {type(exc).__name__}: {exc}; then "
                                   f"{type(exc2).__name__}: {exc2}") from exc2
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return {"text": str(r["text"]), "model_ms": float(r.get("model_ms", 0.0)), "ms": self.last_ms}

    def close(self) -> None:
        if self.rec is not None:
            self.rec.close()
        self.rec, self.key = None, None


def cache_key(model: str, variant: str, question: str, episode_id: str, step: int, images: Sequence[np.ndarray]) -> str:
    """sha256 over the ask's identity and the exact pictures sent (kickoff: episode, step, frames hash)."""
    h = hashlib.sha256()
    h.update(json.dumps([model, variant, question, episode_id, int(step)]).encode())
    for im in images:
        a = np.ascontiguousarray(im, np.uint8)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class AnswerCache:
    """One JSON per key below `root` (<root>/<key[:2]>/<key>.json, written atomically). mode "on": a stored answer
    is used; "off": the model is always asked (and the answer stored, so a later "on" run reads it)."""

    def __init__(self, root: Optional[str], mode: str = "on") -> None:
        self.root, self.mode = (Path(root) if root else None), mode

    def path(self, key: str) -> Optional[Path]:
        return None if self.root is None else self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        p = self.path(key)
        if self.mode != "on" or p is None or not p.exists():
            return None
        return json.loads(p.read_text())

    def put(self, key: str, value: Dict[str, Any]) -> None:
        p = self.path(key)
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(value, sort_keys=True) + "\n")
        os.replace(tmp, p)


# --- one frame as the check sees it ---------------------------------------------------------------------------------
@dataclass
class Look:
    """One frame kept in the buffer: picture, semantic picture, view cells, the recogniser detections with their stop
    cells, the camera at that frame."""

    t: int
    rgb: np.ndarray
    semantic: Optional[np.ndarray]
    view: np.ndarray  # sorted flat cells in view
    dets: List[Tuple[float, int, Optional[Tuple[float, float, float, float]], np.ndarray]]  # (value, px, box, cells)
    cam_tf: np.ndarray
    floor_y: float

    def sees(self, cell: int) -> bool:
        i = np.searchsorted(self.view, cell)
        return bool(i < self.view.size and self.view[i] == cell)

    def box(self, cell: int, xy: Tuple[float, float], res: float, hfov_deg: float) -> Tuple[Optional[List[float]], str]:
        """The asked box: the recogniser box covering the cell with the largest map value (ties: more pixels), else
        the cell's projection (module docstring)."""
        best = None
        for value, px, box, cells in self.dets:
            if box is None or not np.isfinite(box).all():
                continue
            j = np.searchsorted(cells, cell)
            if j < cells.size and cells[j] == cell and (best is None or (value, px) > best[:2]):
                best = (value, px, box)
        if best is not None:
            return [float(v) for v in best[2]], "recogniser"
        return cell_box(xy, res, self.floor_y, self.cam_tf, hfov_deg, self.rgb.shape[:2]), "projection"


def gated_rule(value: np.ndarray, count: np.ndarray, shape: Tuple[int, int], origin: Sequence[float], res: float,
               pose: Sequence[float], rule: RuleSpec, rejected: Sequence[Tuple[float, float]],
               spot_m: float) -> Tuple[float, int]:
    """(largest value, its flat cell; -1 if none) among today's rule cells (search_exam.rule_value) minus the cells
    within spot_m of a rejected spot. With no rejected spot = rule_value exactly."""
    cells = ahead_cells(shape, origin, res, pose, rule)
    cells = cells[count[cells] >= rule.min_views]
    if rejected and cells.size:
        i, j = np.divmod(cells, shape[1])
        cx, cy = origin[0] + (i + 0.5) * res, origin[1] + (j + 0.5) * res
        keep = np.ones(cells.size, bool)
        for x, y in rejected:
            keep &= np.hypot(cx - x, cy - y) > spot_m
        cells = cells[keep]
    if cells.size == 0:
        return 0.0, -1
    k = int(cells[int(np.argmax(value[cells]))])  # ties: the first in row-major order
    return float(value[k]), k


# --- the check of one episode ---------------------------------------------------------------------------------------
@dataclass
class VlmCheck:
    """The VLM check on the live map of one episode (module docstring)."""

    spec: VlmSpec
    source: Any  # VlmSource (or a stand-in with .ask(images, question, max_new_tokens))
    cache: AnswerCache
    episode: Dict[str, Any]
    word: str
    hfov_deg: float
    state: str = "idle"
    pending: Optional[Dict[str, Any]] = None
    rejected: List[Tuple[float, float]] = field(default_factory=list)
    stop: Optional[Dict[str, Any]] = None
    asks: List[Dict[str, Any]] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    teacher: TeacherState = field(default_factory=TeacherState)
    looks: Deque[Look] = field(default_factory=deque)
    _own: Optional[OwnMap] = None

    def __post_init__(self) -> None:
        self.looks = deque(maxlen=self.spec.buffer)

    # --- one step -----------------------------------------------------------------------------------------------
    def step(self, t: int, look: Look, search: Any, own: OwnMap, pose: Tuple[float, float, float]) -> Dict[str, Any]:
        """This step's output {"state", "steer", "event", "cell", ...} (module docstring)."""
        self.looks.append(look)
        self._own = own  # the planner map of this step (approach goal)
        out: Dict[str, Any] = {"steer": False, "state": self.state, "event": None, "cell": None}
        if self.state == "done" or t < 1:
            return out
        fus = search.stop_fusion
        shape, origin, res = search.fmap.shape, search.fmap.origin, own.res
        if self.state == "idle":
            v, k = gated_rule(fus.value, fus.count, shape, origin, res, pose, self.spec.rule, self.rejected,
                              self.spec.spot_m)
            if k < 0 or v < self.spec.tau - 1e-12:
                return out
            xy = cell_centre(k, shape, origin, res)
            self.pending = {"cell": k, "xy": xy, "fired": t, "asks": 0, "turn": 0, "approach": 0, "goal": None,
                            "value": v}
            self.counts["fire"] += 1
            out.update(event="fire", cell=list(xy))
            if look.sees(k):
                return self._ask(t, res, out)
            self.state = "turn"
        p = self.pending
        out["cell"] = list(p["xy"])
        if self.state == "turn":
            if out["event"] is None and look.sees(p["cell"]):
                return self._ask(t, res, out)
            face = math.atan2(p["xy"][1] - pose[1], p["xy"][0] - pose[0])
            facing = abs(wrap(face - pose[2])) <= math.radians(self.spec.teacher.face_tolerance_deg)
            if facing or p["turn"] >= self.spec.turn_steps:  # facing it and still not in view: turning cannot help
                return self._finish(t, "unasked", p["fired"], out)
            p["turn"] += 1
            return self._steer(out, {"mode": ARRIVED, "face_yaw": face, "next_point": None}, pose)
        if self.state == "approach":
            p["approach"] += 1
            if p["approach"] > self.spec.approach_steps:
                return self._ask(t, res, out, why="timeout")
            dec, self.teacher = teacher_step(own, pose, self.teacher, [SeenInstance(int(p["cell"]), p["xy"],
                                                                                     (p["goal"],))],
                                             self.spec.teacher, True)
            if dec.mode not in (APPROACH, ARRIVED):
                return self._ask(t, res, out, why="no_path")
            if (dec.mode == ARRIVED and dec.face_yaw is not None
                    and abs(wrap(dec.face_yaw - pose[2])) <= math.radians(self.spec.teacher.face_tolerance_deg)):
                return self._ask(t, res, out, why="arrived")
            return self._steer(out, {"mode": dec.mode, "face_yaw": dec.face_yaw,
                                     "next_point": None if dec.next_point is None else
                                     [float(dec.next_point[0]), float(dec.next_point[1])]}, pose)
        raise RuntimeError(f"stop check in state {self.state!r}")

    def _steer(self, out: Dict[str, Any], dec: Dict[str, Any], pose: Sequence[float]) -> Dict[str, Any]:
        out.update(steer=True, state=self.state, pose=[float(v) for v in pose], **dec)
        return out

    # --- asking -------------------------------------------------------------------------------------------------
    def _frames(self, cell: int) -> List[Look]:
        """The newest buffered frames that see the cell (V1: 1, V3: up to 3), oldest first."""
        n = VARIANT_FRAMES[self.spec.variant]
        got = [lk for lk in reversed(self.looks) if lk.sees(cell)][:n]
        return list(reversed(got))

    def _ask(self, t: int, res: float, out: Dict[str, Any], why: str = "") -> Dict[str, Any]:
        p = self.pending
        p["asks"] += 1
        a = self._answer(t, p, res, why)
        out["answer"] = a
        if a == "yes":
            return self._finish(t, "yes", t, out)
        if a == "unsure" and p["asks"] == 1:
            goal = nearest_free(self._own, p["xy"], self.spec.goal_m, self.spec.teacher.inflation_m)
            if goal is None:
                self.counts["no_free"] += 1
                return self._reject(out, "unsure_no_free")
            p["goal"] = goal
            self.state = "approach"
            self.counts["approach"] += 1
            self.teacher = replace(TeacherState())
            out.update(event=out["event"] or "approach", state=self.state)
            return out
        return self._reject(out, a)

    def _answer(self, t: int, p: Dict[str, Any], res: float, why: str) -> str:
        frames = self._frames(p["cell"])
        record: Dict[str, Any] = {"step": t, "fired": p["fired"], "ask": p["asks"], "why": why or "fire",
                                  "cell": [round(p["xy"][0], 3), round(p["xy"][1], 3)],
                                  "frames": [lk.t for lk in frames], "variant": self.spec.variant}
        images, boxes, sources = [], [], []
        for lk in frames:
            box, src = lk.box(p["cell"], p["xy"], res, self.hfov_deg)
            if box is None:
                continue
            images.append(marked(lk.rgb, box))
            boxes.append([round(v, 1) for v in box])
            sources.append(src)
        record.update(boxes=boxes, sources=sources, truth=self._truth(p["xy"], frames, boxes))
        self.counts["asked"] += 1
        if not images:  # no picture sees the cell with a usable box: unsure without a call (14a)
            record.update(answer="unsure", text="", ms=0.0, cached=False, called=False)
            self.asks.append(record)
            self.counts["unsure"] += 1
            return "unsure"
        question = self.spec.question.format(word=self.word)
        key = cache_key(self.spec.vlm["model"], self.spec.variant, question, self.episode["episode_id"], t, images)
        hit = self.cache.get(key)
        if hit is None:
            r = self.source.ask(images, question, self.spec.max_new_tokens)
            hit = {"text": r["text"], "model_ms": round(r["model_ms"], 1), "ms": round(r["ms"], 1)}
            self.cache.put(key, hit)
            record["cached"] = False
        else:
            record["cached"] = True
        a = answer_of(hit["text"])
        record.update(answer=a, text=hit["text"], ms=hit.get("ms", 0.0), model_ms=hit.get("model_ms", 0.0),
                      called=True, key=key[:16])
        self.asks.append(record)
        self.counts[a] += 1
        return a

    def _truth(self, xy: Tuple[float, float], frames: Sequence[Look], boxes: Sequence[List[float]]) -> Dict[str, Any]:
        """14a Decision 10 truth of one ask (log only): map = the cell within wrong_m of a usable instance's box;
        picture = in the newest asked frame a true instance's box covers >= picture_share of the asked box."""
        insts = self.episode["target"].get("instances") or []
        on_map = bool(insts) and min(box_distance_2d(xy, i) for i in insts) <= self.spec.wrong_m
        pic = None
        if frames and boxes and frames[-1].semantic is not None:
            from mapmad_sim.video_events import true_boxes

            tb = true_boxes(frames[-1].semantic, self.episode["target"]["category_ids"])
            pic = any(box_overlap(boxes[-1], b["box"]) >= self.spec.picture_share for b in tb)
        return {"map": on_map, "picture": pic}

    # --- endings ------------------------------------------------------------------------------------------------
    def _reject(self, out: Dict[str, Any], why: str) -> Dict[str, Any]:
        xy = self.pending["xy"]
        self.rejected.append((float(xy[0]), float(xy[1])))
        self.counts["rejected"] += 1
        self.pending, self.state = None, "idle"
        out.update(event="rejected", why=why, state=self.state, steer=False)
        return out

    def _finish(self, t: int, how: str, stop_step: int, out: Dict[str, Any]) -> Dict[str, Any]:
        xy = self.pending["xy"]
        self.stop = {"step": int(stop_step), "cell": [float(xy[0]), float(xy[1])], "how": how, "decided": int(t)}
        self.counts[how] += 1
        self.counts["stop"] += 1
        self.pending, self.state = None, "done"
        out.update(event="stop", how=how, stop=self.stop, state=self.state, steer=False)
        return out

    def result(self) -> Dict[str, Any]:
        """The run's check summary (the runner puts it into the result line)."""
        return {"stop": self.stop, "counts": {e: int(self.counts.get(e, 0)) for e in EVENTS}, "asks": self.asks,
                "rejected": [[round(x, 3), round(y, 3)] for x, y in self.rejected]}
