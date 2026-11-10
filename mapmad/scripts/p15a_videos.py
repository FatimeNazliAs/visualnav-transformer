"""Phase 15a videos (Part 3, report only; kickoff §4 step T): MapMaD v2.1b + P* + the VLM check (C2, arm
M21b_w4_d_am_vlm) on 12 practice runs = the 8 episodes of the 14a / 14b-2 mark-check videos
(p14a_finish/videos_marks/picks.json) + 4 runs with a VLM reject ("no"), drawn with seed 15001. Inside
naz_mapmad_habitat, from /app/visualnav-transformer (one FT-YOLOE sidecar per shard, as p14_videos.py render):

    python mapmad/scripts/p15a_videos.py pick --config mapmad/configs/p15a_stop.yaml --out <p15a>/videos
    python mapmad/scripts/p15a_videos.py render --config ... --gpu G --recog-port P --out <p15a>/videos [--shard k/n]
    python mapmad/scripts/p13_videos.py check --out <p15a>/videos                 # boxes + poses (Phase 13 check)

Frame = p14_videos.py render --zoom (camera with boxes, storey map, the network's near window, timeline, checks) with
two changes: (1) the replay never asks the VLM (the arm's `stop_check` block is dropped from the replayed settings; the
run's logged answers are shown instead), (2) under the per-step numbers, the VLM check's state of that step and its last
answer (yes / no / unsure, why, the asked cell), and the timeline's stop marker = the check's stop (p12_score "vlm").
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p13_videos as pv  # noqa: E402
import p14_videos as zv  # noqa: E402

from mapmad_bridge import steplog  # noqa: E402
from mapmad_sim import video_events as ve  # noqa: E402
from mapmad_sim.run_layout import RunLayout, run_id, write_text_atomic  # noqa: E402

ARM = "M21b_w4_d_am_vlm"
SUBDIR = "runs/c2_vlm"
BASE_PICKS = "p14a_finish/videos_marks/picks.json"  # below <outputs>
_V: Dict[str, Any] = {}


def no_vlm_wire(fn):
    """arm_wire without the stop_check block: the replay shows the logged answers, it never asks the VLM again.
    arm_wire refuses a VLM arm without a server address, so a placeholder one is passed; the block that holds it is
    dropped right after, so nothing ever connects to it."""
    def wrapped(*a, **k):
        w = fn(*a, **{**k, "vlm": k.get("vlm") or ("unused", 0)})
        sv = {key: v for key, v in w.search_v2.items() if key != "stop_check"}
        return type(w)(sv, w.extra, w.camera)
    return wrapped


def checked_events(fn):
    """timeline_events with the run's stop = the VLM check's stop (p12_score 'vlm') when the run has one."""
    def wrapped(score, tau, hit_step, box_step=None):
        if "vlm" in score:
            score = dict(score, rule={f"{tau:.2f}": score["vlm"]})
        from dataclasses import replace

        return [replace(e, text=e.text.replace("rule stop", "checked stop")) if e.kind == "rule" else e
                for e in fn(score, tau, hit_step, box_step)]
    return wrapped


def vlm_lines(t: int) -> List[str]:
    """The check's state at step t and its newest answer up to t (from the step log)."""
    steps: Dict[int, Dict[str, Any]] = _V.get("steps", {})
    s = steps.get(t) or {}
    lines = [f"VLM check: {s.get('state', 'idle')}" + (f" · event {s['event']}" if s.get("event") else "")]
    last = None
    for a in _V.get("asks", []):
        if a["step"] <= t:
            last = a
    if last is not None:
        lines.append(f"last ask @{last['step']} ({last['why']}): {last['answer'].upper()}"
                     f" · frames {last.get('frames')} · {'/'.join(last.get('sources') or [])}")
    st = _V.get("stop")
    if st is not None and t >= st["step"]:
        lines.append(f"STOP @{st['step']} ({st['how']})")
    return lines


def patch() -> None:
    zv.patch_zoom()
    pv.arm_wire = no_vlm_wire(pv.arm_wire)
    pv.ve.timeline_events = checked_events(ve.timeline_events)
    base_caption, base_render = pv.caption, pv.render_one

    def caption(text, episode, name, t, n, events):
        base_caption(text, episode, name, t, n, events)
        nx, ny = zv.NUM_XY
        for k, line in enumerate(vlm_lines(t)):
            colour = (255, 120, 120) if "NO" in line else ((120, 255, 120) if "YES" in line or "STOP" in line
                                                           else (230, 230, 230))
            text.add((nx + 8, ny + 70 + 22 * (11 + k)), line, 17, colour)

    def render_one(service, boxes, layout, table, arm, episode, k, args, tau, vname):
        log = steplog.read(layout.log(arm, run_id(episode["episode_id"], k)))
        _V.clear()
        _V.update(steps={int(s["step"]): s.get("vlm") or {} for s in steplog.steps(log)},
                  asks=log[-1].get("vlm_asks") or [], stop=log[-1].get("vlm_stop"))
        return base_render(service, boxes, layout, table, arm, episode, k, args, tau, vname)

    pv.caption, pv.render_one = caption, render_one


def cmd_pick(args) -> None:
    lay = RunLayout.load(args.config, subdir=SUBDIR)
    base = json.loads((lay.outputs / BASE_PICKS).read_text())["picks"]
    rejects = []
    for f in sorted((lay.root / "logs" / ARM).glob("*.jsonl")):
        res = json.loads(f.read_text().splitlines()[-1])
        if any(a["answer"] == "no" for a in res.get("vlm_asks") or []):
            e = f.name.split("__")[0]
            if e not in {p["episode"] for p in base}:
                rejects.append(e)
    rng = np.random.default_rng(int(lay.cfg["p15a"]["video_seed"]))
    pick = sorted(rng.choice(len(rejects), size=min(4, len(rejects)), replace=False).tolist())
    extra = [{"name": f"vlm_reject_{i + 1}", "episode": rejects[k], "set": rejects[k].split("-")[0]}
             for i, k in enumerate(pick)]
    out = {"seed": int(lay.cfg["p15a"]["video_seed"]), "arm": ARM, "subdir": SUBDIR, "base": BASE_PICKS,
           "runs_with_a_reject": len(rejects), "picks": base + extra,
           "note": "8 = the 14a / 14b-2 mark-check episodes; 4 = seeded among C2 M21b runs with a VLM 'no'"}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    write_text_atomic(Path(args.out) / "picks.json", json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def cmd_render(args) -> None:
    patch()
    picks = json.loads((Path(args.out) / "picks.json").read_text())["picks"]
    k, n = (int(x) for x in args.shard.split("/"))
    picks = [p for i, p in enumerate(picks) if i % n == k]
    args.subdir, args.arm, args.itm_port = SUBDIR, ARM, None
    for set_name in sorted({p["set"] for p in picks}):
        args.set = set_name
        args.seed_index = 0
        pv.render_all(args, [(f"{p['name']}__{ARM}", ARM, p["episode"]) for p in picks if p["set"] == set_name])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["pick", "render"])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--recog-port", type=int)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    {"pick": cmd_pick, "render": cmd_render}[args.cmd](args)


if __name__ == "__main__":
    main()
