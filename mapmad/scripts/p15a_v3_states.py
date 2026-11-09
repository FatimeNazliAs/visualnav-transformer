"""Phase 15c (inside 15a), step 1 of 2: sample v3's states and render their context pictures (kickoff §3 item 8;
p15a_rules.md §6). Offline: no robot drives; pictures are rendered at poses v3 actually visited in its 14b-3 PRACTICE
runs (p14b3_v3/runs/practice; no exam episode). Inside naz_mapmad_habitat, from /app/visualnav-transformer:

    python mapmad/scripts/p15a_v3_states.py sample --config mapmad/configs/p15a_stop.yaml          # CPU
    python mapmad/scripts/p15a_v3_states.py render --config ... --gpu 1 --worker k --workers n     # GPU (rendering)

sample: per mode (maps shown = M3_P, maps hidden = M3h_P), states_per_mode (1,000) (run, step) pairs drawn without
replacement (numpy default_rng([seed, mode index]), seed 15): half from steps 1-40, half from steps 41-1,000 ->
<out_dir>/v3diag/states.json ({"runs_root", "states": [{"id", "mode", "arm", "run", "step", "frames"}]}); frames =
the 4 context steps max(t - 15, 0), max(t - 10, 0), max(t - 5, 0), t (the policy's context: 4 pictures, spacing 5).
render: per run (sorted by home; this worker's share), the pictures of all its states' context steps at the logged
poses with the arm's camera -> <out_dir>/v3diag/frames/<run>.npz ({"steps", "rgb" (n, H, W, 3) uint8}); resumable.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from mapmad_bridge import steplog
from mapmad_sim.arm_table import ArmTable
from mapmad_sim.episodes import load_episodes
from mapmad_sim.run_layout import RunLayout, parse_run_id
from mapmad_sim.search_wire import camera_wire

CONTEXT = (15, 10, 5, 0)  # context_size 3 x spacing 5 (asserted against the config on the NoMaD side)


def cmd_sample(args) -> None:
    lay = RunLayout.load(args.config)
    d = lay.cfg["p15a"]["v3diag"]
    root = lay.outputs / d["runs"]
    n_mode, early = int(d["states_per_mode"]), int(d["early_steps"])
    states: List[Dict[str, Any]] = []
    for mi, (mode, arm) in enumerate(sorted(d["arms"].items())):
        pools = {"early": [], "late": []}
        for f in sorted((root / "logs" / arm).glob("*.jsonl")):
            rid = f.name[:-len(".jsonl")]
            steps = sum(1 for x in steplog.read(f) if x["kind"] == "step")
            for t in range(1, steps + 1):
                pools["early" if t <= early else "late"].append((rid, t))
        rng = np.random.default_rng([int(d["seed"]), mi])
        for part in ("early", "late"):
            pool = pools[part]
            pick = rng.choice(len(pool), size=min(n_mode // 2, len(pool)), replace=False)
            for k in sorted(pick.tolist()):
                rid, t = pool[k]
                states.append({"mode": mode, "arm": arm, "run": rid, "step": t, "part": part,
                               "frames": [max(t - c, 0) for c in CONTEXT]})
    for i, s in enumerate(states):
        s["id"] = i
    out = lay.base / "v3diag" / "states.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"runs_root": str(root), "seed": int(d["seed"]), "context": list(CONTEXT),
                               "states": states}, indent=0) + "\n")
    print(f"{len(states)} states -> {out}")


def cmd_render(args) -> None:
    from mapmad_sim.sidecar_server import limo_factory

    lay = RunLayout.load(args.config)
    doc = json.loads((lay.base / "v3diag" / "states.json").read_text())
    root = Path(doc["runs_root"])
    table = ArmTable.from_layout(lay)
    eps: Dict[str, Dict[str, Any]] = {}
    for name in lay.cfg["sets"]["practice"]["parts"]:
        e, _ = load_episodes(lay.base / lay.cfg["sets"][name]["folder"] / "episodes.json")
        eps.update({x["episode_id"]: x for x in e})
    need: Dict[str, Dict[str, Any]] = {}
    for s in doc["states"]:
        r = need.setdefault(f"{s['arm']}/{s['run']}", {"arm": s["arm"], "run": s["run"], "steps": set()})
        r["steps"].update(s["frames"])
    jobs = sorted(need.values(), key=lambda r: (eps[parse_run_id(r["run"])[0]]["home"], r["arm"], r["run"]))
    jobs = jobs[args.worker::args.workers]
    factory = limo_factory(args.gpu)
    robot, key = None, None
    out_dir = lay.base / "v3diag" / "frames"
    try:
        for j in jobs:
            dest = out_dir / j["arm"] / f"{j['run']}.npz"
            if dest.exists():
                continue
            e = eps[parse_run_id(j["run"])[0]]
            cam = table.camera_name(table.arm("M21b_w4_d_am"))  # every arm of 14b-3 used the config camera (pin025)
            camera = camera_wire(cam) if cam.endswith(".yaml") else {"name": cam, **lay.cfg["cameras"][cam]}
            k = (e["split"], e["home"], json.dumps(camera, sort_keys=True))
            if k != key:
                if robot is not None:
                    robot.close()
                robot = factory(e["split"], e["home"], float(camera["hfov_deg"]), depth=True, camera=camera)
                key = k
            log = steplog.read(root / "logs" / j["arm"] / f"{j['run']}.jsonl")
            poses = [(log[0]["start"]["position"], log[0]["start"]["yaw"])] + \
                [(x["position"], x["yaw"]) for x in log if x["kind"] == "step"]
            steps = sorted(j["steps"])
            rgb = []
            for t in steps:
                robot.move_to(np.asarray(poses[t][0], np.float64), float(poses[t][1]))
                rgb.append(robot.observe()["rgb"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp.npz")
            np.savez_compressed(tmp, steps=np.asarray(steps, np.int32), rgb=np.stack(rgb).astype(np.uint8))
            os.replace(tmp, dest)
            print(f"{j['arm']}/{j['run']}: {len(steps)} pictures", flush=True)
    finally:
        if robot is not None:
            robot.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--config", type=Path, required=True)
    r = sub.add_parser("render")
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--gpu", type=int, default=0)
    r.add_argument("--worker", type=int, default=0)
    r.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    {"sample": cmd_sample, "render": cmd_render}[args.cmd](args)


if __name__ == "__main__":
    main()
