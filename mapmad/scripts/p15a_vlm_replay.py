"""Phase 15a R1: pick the VLM check's input variant (V1 / V3) on half A by REPLAY of the P* runs (kickoff §3 item 3;
p15a_rules.md §4). The robot's path stays as logged (the 14b-2 "both" cell, p14b2_recog/runs/detam): the check's
decisions are replayed on the run's stop evidence (stop_rules.EvidenceReplay, today's rule at tau 0.45, rejected spots
excluded within 0.5 m) and the pictures are re-rendered at the logged poses with the arm's camera (14a's method).
Inside naz_mapmad_habitat, from /app/visualnav-transformer, with one Qwen3-VL server (mapmad_recog.server --model
qwen3vl --clients N) per GPU:

    python mapmad/scripts/p15a_vlm_replay.py --config mapmad/configs/p15a_stop.yaml --vlm-port 5991 --gpu 1 \
        --worker 0 --workers 4 [--half A] [--episodes E ...]

Per run and variant (V1 = the newest frame that sees the cell; V3 = up to the 3 newest, from the last 40 frames):
the rule fires on a cell (not within 0.5 m of a rejected spot) -> asked at once if the frame sees it; otherwise the
first frame within 20 steps that sees it (the logged robot did not turn; the live check turns), none -> "unasked":
stop at the firing step (P*'s stop). yes -> stop; no -> reject the spot; unsure -> asked again at the next frame
that sees it within 60 steps (the live check approaches), else at the newest buffered frames; unsure again -> reject.
Box, picture, question, answer parsing, the answer cache and the truth of each ask: mapmad_sim/stop_check.py (the
live check's own functions). Writes <out_dir>/vlm/replay/<arm>/<run>.json ({"v1": {"stop", "asks"}, "v3": ...});
resumable (a run with its file is skipped).
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Tuple  # noqa: E402

import numpy as np  # noqa: E402

from mapmad_bridge import steplog  # noqa: E402
from mapmad_sim.arm_table import ArmTable  # noqa: E402
from mapmad_sim.episodes import load_episodes  # noqa: E402
from mapmad_sim.photo_labels import PROMPTS  # noqa: E402
from mapmad_sim.run_layout import RunLayout, parse_run_id, write_text_atomic  # noqa: E402
from mapmad_sim.search_wire import camera_wire  # noqa: E402
from mapmad_sim.sidecar_server import limo_factory  # noqa: E402
from mapmad_sim.stop_check import (QUESTION, VARIANT_FRAMES, AnswerCache, Look, VlmSource, answer_of,  # noqa: E402
                                   box_distance_2d, box_overlap, cache_key, marked)
from mapmad_sim.stop_evidence import load as load_evidence  # noqa: E402
from mapmad_sim.stop_rules import EvidenceReplay, StopSpec  # noqa: E402

REUSE = "p14b2_recog/runs/detam"  # below <outputs>: C0's network arms
ARMS = ("M21b_w4_d_am", "M21bh_w4_d_am", "N_w4_d_am")
TURN_STEPS, APPROACH_STEPS, BUFFER, SPOT_M, TAU = 20, 60, 40, 0.5, 0.45


class Renderer:
    """Pictures (RGB + semantic) of one run at its logged poses, rendered once per frame."""

    def __init__(self, robot: Any, log: List[Dict[str, Any]], ev: Dict[str, np.ndarray]) -> None:
        self.robot, self.ev = robot, ev
        self.poses = [(log[0]["start"]["position"], log[0]["start"]["yaw"])] + \
            [(s["position"], s["yaw"]) for s in log if s["kind"] == "step"]
        self.cache: Dict[int, Look] = {}

    def look(self, t: int) -> Look:
        if t not in self.cache:
            pos, yaw = self.poses[t]
            self.robot.move_to(np.asarray(pos, np.float64), float(yaw))
            obs = self.robot.observe()
            ev = self.ev
            view = np.sort(ev["view"][ev["view_ptr"][t]:ev["view_ptr"][t + 1]].astype(np.int64))
            dets = []
            for k in np.flatnonzero(ev["det_t"] == t).tolist():
                cells = np.sort(ev["det_cells"][ev["det_cells_ptr"][k]:ev["det_cells_ptr"][k + 1]].astype(np.int64))
                box = ev["det_box"][k]
                dets.append((float(ev["det_value"][k]), int(ev["det_px"][k]),
                             tuple(float(v) for v in box) if np.isfinite(box).all() else None, cells))
            self.cache[t] = Look(t, obs["rgb"], obs.get("semantic"), view, dets,
                                 np.asarray(self.robot.camera_transform()), float(self.robot.floor_y))
        return self.cache[t]


def sees(ev: Dict[str, np.ndarray], t: int, cell: int) -> bool:
    return bool(np.any(ev["view"][ev["view_ptr"][t]:ev["view_ptr"][t + 1]] == cell))


class Asker:
    """The live check's ask (stop_check.VlmCheck._answer) on replayed frames."""

    def __init__(self, rend: Renderer, ev: Dict[str, np.ndarray], episode: Dict[str, Any], word: str, hfov: float,
                 source: Any, cache: AnswerCache, model: str) -> None:
        self.rend, self.ev, self.episode, self.word, self.hfov = rend, ev, episode, word, hfov
        self.source, self.cache, self.model = source, cache, model
        self.res = float(ev["res"])

    def ask(self, t: int, cell: int, xy: Tuple[float, float], variant: str, why: str) -> Dict[str, Any]:
        n = VARIANT_FRAMES[variant]
        ts = [k for k in range(t, max(-1, t - BUFFER), -1) if sees(self.ev, k, cell)][:n][::-1]
        looks = [self.rend.look(k) for k in ts]
        images, boxes, sources = [], [], []
        for lk in looks:
            box, src = lk.box(cell, xy, self.res, self.hfov)
            if box is None:
                continue
            images.append(marked(lk.rgb, box))
            boxes.append([round(v, 1) for v in box])
            sources.append(src)
        insts = self.episode["target"].get("instances") or []
        truth = {"map": bool(insts) and min(box_distance_2d(xy, i) for i in insts) <= 1.0, "picture": None}
        if looks and boxes and looks[-1].semantic is not None:
            from mapmad_sim.video_events import true_boxes

            tb = true_boxes(looks[-1].semantic, self.episode["target"]["category_ids"])
            truth["picture"] = any(box_overlap(boxes[-1], b["box"]) >= 0.25 for b in tb)
        rec: Dict[str, Any] = {"step": t, "why": why, "cell": [round(xy[0], 3), round(xy[1], 3)], "frames": ts,
                               "boxes": boxes, "sources": sources, "truth": truth}
        if not images:
            rec.update(answer="unsure", text="", called=False, cached=False)
            return rec
        question = QUESTION.format(word=self.word)
        key = cache_key(self.model, variant, question, self.episode["episode_id"], t, images)
        hit = self.cache.get(key)
        rec["cached"] = hit is not None
        if hit is None:
            r = self.source.ask(images, question, 8)
            hit = {"text": r["text"], "model_ms": round(r["model_ms"], 1), "ms": round(r["ms"], 1)}
            self.cache.put(key, hit)
        rec.update(answer=answer_of(hit["text"]), text=hit["text"], ms=hit.get("ms", 0.0),
                   model_ms=hit.get("model_ms", 0.0), called=True)
        return rec


def replay_check(ev: Dict[str, np.ndarray], asker: Asker, variant: str) -> Dict[str, Any]:
    """The check's stop of one logged run for one variant (module docstring) -> {"stop", "asks", "rejected"}."""
    rep = EvidenceReplay(ev, StopSpec(tau=TAU, spot_m=SPOT_M))
    rep.advance()
    rejected: List[Tuple[float, float]] = []
    asks: List[Dict[str, Any]] = []
    pend: Optional[Dict[str, Any]] = None

    def done(t: int, how: str) -> Dict[str, Any]:
        return {"stop": {"step": int(t), "cell": [float(pend["xy"][0]), float(pend["xy"][1])], "how": how},
                "asks": asks, "rejected": rejected}

    def answer(t: int, why: str) -> str:
        pend["asks"] += 1
        pend["last"] = t
        rec = asker.ask(t, pend["cell"], pend["xy"], variant, why)
        asks.append(rec)
        return rec["answer"]

    for t in range(1, rep.frames):
        rep.advance()
        if pend is not None:
            a = None
            if pend["asks"] == 0:  # waiting for a frame that sees the fired cell (the live check turns)
                if sees(ev, t, pend["cell"]):
                    a = answer(t, "turn")
                elif t - pend["fired"] >= TURN_STEPS:
                    return done(pend["fired"], "unasked")
                else:
                    continue
            else:  # after a first "unsure": the next frame that sees it (the live check approaches)
                if sees(ev, t, pend["cell"]):
                    a = answer(t, "approach")
                elif t - pend["last"] >= APPROACH_STEPS:
                    a = answer(t, "timeout")
                else:
                    continue
            if a == "yes":
                return done(t, "yes")
            if a == "unsure" and pend["asks"] == 1:
                continue
            rejected.append(pend["xy"])
            pend = None
            continue
        if not rep.ever.any():
            continue
        f = rep.today(TAU)
        cells = f.cells[~rep.excluded(f.cells, rejected)] if rejected else f.cells
        if cells.size == 0:
            continue
        c = int(cells[0])
        pend = {"cell": c, "xy": rep.cell_xy(c), "fired": t, "asks": 0, "last": t}
        if sees(ev, t, c):
            a = answer(t, "fire")
            if a == "yes":
                return done(t, "yes")
            if a == "no" or pend["asks"] >= 2:
                rejected.append(pend["xy"])
                pend = None
    if pend is not None and pend["asks"] == 0:  # the run ended while waiting to see the cell
        return done(pend["fired"], "unasked")
    return {"stop": None, "asks": asks, "rejected": rejected}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--vlm-host", default="naz_mapmad_recog")
    p.add_argument("--vlm-port", type=int, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--half", default="A")
    p.add_argument("--episodes", nargs="*", default=[])
    p.add_argument("--out", default="vlm/replay")
    args = p.parse_args()
    layout = RunLayout.load(args.config)
    table = ArmTable.from_layout(layout)
    model = str(layout.cfg["switches"]["vlm"]["model"])
    prac = json.loads((layout.base / layout.cfg["sets"]["practice"]["file"]).read_text())
    eps: Dict[str, Dict[str, Any]] = {}
    for name in layout.cfg["sets"]["practice"]["parts"]:
        e, _ = load_episodes(layout.base / layout.cfg["sets"][name]["folder"] / "episodes.json")
        eps.update({x["episode_id"]: x for x in e})
    root = layout.outputs / REUSE
    only = set(args.episodes) | set(os.environ.get("P14_EPISODES", "").split())
    jobs = []
    for arm in ARMS:
        for f in sorted((root / "logs" / arm).glob("*.jsonl")):
            rid = f.name[:-len(".jsonl")]
            eid = parse_run_id(rid)[0]
            if prac["episode_half"].get(eid) != args.half or (only and eid not in only):
                continue
            jobs.append((eps[eid]["home"], arm, rid, eid))
    jobs = sorted(jobs)[args.worker::args.workers]
    source = VlmSource()
    source.ensure({"host": args.vlm_host, "port": args.vlm_port, "model": model})
    cache = AnswerCache(str(layout.base / "vlm" / "replay_cache"), "on")
    factory = limo_factory(args.gpu)
    robot, robot_key = None, None
    out = layout.base / args.out
    print(f"worker {args.worker}: {len(jobs)} runs", flush=True)
    try:
        for home, arm, rid, eid in jobs:
            res_file = out / arm / f"{rid}.json"
            if res_file.exists():
                continue
            cam = table.camera_name(table.arm(arm))
            camera = camera_wire(cam) if cam.endswith(".yaml") else {"name": cam, **layout.cfg["cameras"][cam]}
            e = eps[eid]
            rk = (e["split"], home, json.dumps(camera, sort_keys=True))
            if rk != robot_key:
                if robot is not None:
                    robot.close()
                robot = factory(e["split"], home, float(camera["hfov_deg"]), depth=True, camera=camera, semantic=True)
                robot_key = rk
            log = steplog.read(root / "logs" / arm / f"{rid}.jsonl")
            ev = load_evidence(root / "evidence" / arm / f"{rid}.npz")
            word = e["target"].get("prompt") or PROMPTS[e["target"]["category"]]
            t0 = time.time()
            rend = Renderer(robot, log, ev)
            asker = Asker(rend, ev, e, word, float(camera["hfov_deg"]), source, cache, model)
            res = {v: replay_check(ev, asker, v) for v in ("v1", "v3")}
            res["seconds"] = round(time.time() - t0, 1)
            res["rendered"] = len(rend.cache)
            write_text_atomic(res_file, json.dumps(res, sort_keys=True) + "\n")
            print(json.dumps({"arm": arm, "run": rid, "v1": res["v1"]["stop"], "v3": res["v3"]["stop"],
                              "asks": [len(res["v1"]["asks"]), len(res["v3"]["asks"])]}), flush=True)
    finally:
        if robot is not None:
            robot.close()
        source.close()


if __name__ == "__main__":
    main()
