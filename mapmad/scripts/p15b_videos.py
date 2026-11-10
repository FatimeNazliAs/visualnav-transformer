"""Phase 15b videos (Part 3, report only; kickoff §4 step T, rules §4): MapMaD v2.1b + P* + CARE (E1, arm
M21b_w4_d_am_care) on the 6 practice episodes of tables/video_pick.json (3 largest |E1 - C0| collisions per 100 steps,
3 largest |E1 - C0| correct stops, mean over the network arms; ties by seed 15601). Inside naz_mapmad_habitat, from
/app/visualnav-transformer (one FT-YOLOE sidecar per shard, as p14_videos.py render):

    python mapmad/scripts/p15b_videos.py pick --config mapmad/configs/p15b_care.yaml --out <p15b>/videos
    python mapmad/scripts/p15b_videos.py render --config ... --gpu G --recog-port P --out <p15b>/videos [--shard k/n]
    python mapmad/scripts/p13_videos.py check --out <p15b>/videos                 # boxes + poses (Phase 13 check)

Frame = p14_videos.py render --zoom (camera with boxes, storey map, the network's near window, timeline, checks) with
CARE lines under the per-step numbers, from the run's step log: obstacle points in range, the rotation CARE applied to
the executed path (degrees, + = left), the repulsive force at the strongest waypoint, Safe-FOV ("TURN IN PLACE"), and
W4 / A-mark steps (CARE not active there).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p13_videos as pv  # noqa: E402
import p14_videos as zv  # noqa: E402

from mapmad_bridge import steplog  # noqa: E402
from mapmad_sim.run_layout import RunLayout, run_id, write_text_atomic  # noqa: E402

ARM = "M21b_w4_d_am_care"
SUBDIR = "runs/e1_care"
_V: Dict[str, Any] = {}


def care_lines(t: int) -> List[str]:
    """CARE's record at step t (the step log's policy info), or what drove instead."""
    s = _V.get("steps", {}).get(t) or {}
    pol = s.get("policy") or {}
    c = pol.get("care")
    if c is None:
        who = "W4 get-unstuck" if "unstuck" in pol else ("A-mark" if "amark" in pol else "waiting")
        return [f"CARE: not active ({who} drives)"]
    lines = [f"CARE: {c['n']} obstacle pts (<= 1.2 m) · rot {c['rot_deg']:+.1f} deg",
             f"force at k* ({c['force'][0]:+.2f}, {c['force'][1]:+.2f})"]
    if c.get("fov"):
        lines.append("Safe-FOV: TURN IN PLACE (|heading| > 30 deg)")
    return lines


def patch() -> None:
    zv.patch_zoom()
    base_caption, base_render = pv.caption, pv.render_one

    def caption(text, episode, name, t, n, events):
        base_caption(text, episode, name, t, n, events)
        nx, ny = zv.NUM_XY  # CARE lines: right column under the near-window legend (free; the per-step box list and
        for k, line in enumerate(care_lines(t)):  # the timeline title sit left / below)
            colour = (255, 170, 90) if "TURN" in line else ((150, 200, 255) if " rot " in line else (230, 230, 230))
            text.add((nx + 462, ny + 140 + 24 * k), line, 17, colour)

    def render_one(service, boxes, layout, table, arm, episode, k, args, tau, vname):
        log = steplog.read(layout.log(arm, run_id(episode["episode_id"], k)))
        _V.clear()
        _V.update(steps={int(s["step"]): s for s in steplog.steps(log)})
        return base_render(service, boxes, layout, table, arm, episode, k, args, tau, vname)

    pv.caption, pv.render_one = caption, render_one


def cmd_pick(args) -> None:
    lay = RunLayout.load(args.config, subdir=SUBDIR)
    picks = json.loads((lay.base / "tables" / "video_pick.json").read_text())
    out = {"seed": int(lay.cfg["p15b"]["video_seed"]), "arm": ARM, "subdir": SUBDIR,
           "picks": [{"name": f"{p['why'].replace('_per_100', '')}_{i + 1}", "episode": p["episode_id"],
                      "set": p["episode_id"].split("-")[0], "why": p["why"], "e1": p["e1"], "c0": p["c0"]}
                     for i, p in enumerate(picks)],
           "note": "3 largest |E1 - C0| collisions / 100 steps + 3 largest |E1 - C0| correct stops (mean M21b, M21bh, N)"}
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
