"""Phase 15c (inside 15a), step 2 of 2: why does MapMaD v3 drive backward? Offline, no driving (kickoff §3 item 8;
p15a_rules.md §6). Inside naz_mapmad (one GPU, <= 1 GPU-h):

    python -m vint_train.mapmad.closed_loop.p15a_v3diag --config /app/visualnav-transformer/mapmad/configs/p15a_stop.yaml

States: <out_dir>/v3diag/states.json (2,000 states from v3's 14b-3 practice runs: maps shown 1,000 / hidden 1,000,
half from steps 1-40; mapmad/scripts/p15a_v3_states.py), their context pictures (v3diag/frames, rendered at the logged
poses). The network input of state (run, t) is rebuilt exactly as the run built it:
- pictures: steps t-15, t-10, t-5, t (max 0), the policy's 4-picture context;
- maps (maps shown only): near + far windows (map_v2.near_window / far_window) of the run's own map at frame t, rebuilt
  from its stop evidence: obstacle / explored = cells first seen at a frame <= t, bumped cells registered before frame
  t, frontier = map_v2.frontier_clusters (min 4 cells), target layer = the fused recogniser layer at frame t
  (stop_rules.EvidenceReplay, TargetFusion's maths), at the evidence's full-precision pose; maps hidden: both masked;
- past-move token (v3): past_moves.past_displacements over the logged poses 0..t.
For every state v3 draws its 8 diffusion paths with the token (a) as logged, (b) masked (zeros + mask bit), (c)
shuffled (another state's token of the same mode; a fixed permutation, seed 15); v2.1b (no token) on the same inputs as
the reference. The noise is the same for every condition of a state (torch generator seeded 15,000 + state id).
Reported per mode and condition: share of states whose path 0 / share of all 8 paths whose FIRST waypoint lies behind
the robot (|bearing| > 150 deg); the past-move head's error (mean squared error of its 24 numbers vs the true past
moves) for (a) and (b); the logged path 0 (the step after the state, when the network drove) as a check.
Pre-set reading: masking cuts the maps-hidden behind share (path 0) by >= 50 % (relative) -> "the token explains the
reversal"; otherwise "label share / q explains it". Writes v3diag/diag.json + diag.md.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from mapmad_bridge import steplog
from mapmad_sim.arm_table import ArmTable
from mapmad_sim.run_layout import RunLayout, write_text_atomic
from mapmad_sim.stop_evidence import load as load_evidence
from mapmad_sim.stop_rules import EvidenceReplay, StopSpec

CONDITIONS = ("logged", "masked", "shuffled", "v21b")


def behind(points: np.ndarray, deg: float) -> np.ndarray:
    """(..., 2) waypoints (x forward, y left) -> True where |bearing| > deg."""
    return np.abs(np.degrees(np.arctan2(points[..., 1], points[..., 0]))) > deg


class MapRebuild:
    """One run's map windows at increasing frames, from its stop evidence (module docstring)."""

    def __init__(self, ev: Dict[str, np.ndarray], size: int, near_m: float, far_m: float, min_cluster: int) -> None:
        self.ev, self.size, self.near_m, self.far_m, self.min_cluster = ev, size, near_m, far_m, min_cluster
        self.shape = (int(ev["shape"][0]), int(ev["shape"][1]))
        self.origin, self.res = np.asarray(ev["origin"], np.float64), float(ev["res"])
        self.rep = EvidenceReplay(ev, StopSpec())

    def windows(self, t: int) -> np.ndarray:
        from vint_train.mapmad.map_v2 import far_window, frontier_clusters, near_window

        while self.rep.t < t:
            self.rep.advance()
        ev = self.ev
        fo, fe = ev["first_obstacle"].reshape(self.shape), ev["first_explored"].reshape(self.shape)
        obstacle, explored = (fo >= 0) & (fo <= t), (fe >= 0) & (fe <= t)
        bumped = np.zeros(self.shape, bool)
        for frame, x, y in np.asarray(ev["bumps"]).reshape(-1, 3):
            if frame < t:
                i, j = int(math.floor((x - self.origin[0]) / self.res)), int(math.floor((y - self.origin[1]) / self.res))
                if 0 <= i < self.shape[0] and 0 <= j < self.shape[1]:
                    bumped[i, j] = True
        n = self.shape[0] * self.shape[1]
        value = self.rep.value(np.arange(n)).reshape(self.shape)
        lay = {"obstacle": obstacle, "explored": explored,
               "frontier": frontier_clusters(obstacle | bumped, explored, self.min_cluster) > 0, "target": value}
        pose = tuple(float(v) for v in ev["pose"][t])
        near = near_window(lay, self.origin, self.res, pose, self.size, self.near_m)
        far = far_window(lay, self.origin, self.res, pose, self.size, self.far_m)
        return np.stack([near, far]).astype(np.float32)


def pose_history(log: List[Dict[str, Any]]) -> np.ndarray:
    """(T + 1, 3) poses in NoMaD's 2D frame (X = -z, Y = -x, yaw), as the runner's pose2d."""
    st = [log[0]["start"]] + [x for x in log if x["kind"] == "step"]
    return np.array([[-float(s["position"][2]), -float(s["position"][0]), float(s["yaw"])] for s in st])


@torch.no_grad()
def sample_paths(net: Any, inputs: Dict[str, torch.Tensor], seed: int) -> Dict[str, np.ndarray]:
    """8 diffusion paths (metres) and the pooled condition of one state (MapMaDV2Inference.predict's maths)."""
    from vint_train.training.train_utils import get_action

    g = torch.Generator(device=net.device).manual_seed(int(seed))
    cond = net.model("vision_encoder", **inputs)
    c8 = cond.repeat(net.num_samples, 1)
    x = torch.randn((net.num_samples, net.cfg["len_traj_pred"], 2), generator=g, device=net.device)
    net.scheduler.set_timesteps(net.cfg["num_diffusion_iters"])
    for k in net.scheduler.timesteps[:]:
        pred = net.model("noise_pred_net", sample=x, timestep=k, global_cond=c8)
        x = net.scheduler.step(model_output=pred, timestep=k, sample=x, generator=g).prev_sample
    return {"paths_m": get_action(x).cpu().numpy() * net.step_m, "cond": cond}


def main(argv: Optional[List[str]] = None) -> None:
    from vint_train.mapmad.closed_loop.run_arms import deterministic_torch
    from vint_train.mapmad.config import load_config
    from vint_train.mapmad.inference_v2 import MapMaDV2Inference
    from vint_train.mapmad.past_moves import past_displacements

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0, help="DRY: at most this many states")
    args = p.parse_args(argv)
    lay = RunLayout.load(args.config)
    d = lay.cfg["p15a"]["v3diag"]
    deg = float(d["behind_deg"])
    doc = json.loads((lay.base / "v3diag" / "states.json").read_text())
    states = doc["states"][: args.limit or None]
    root = Path(doc["runs_root"])
    table = ArmTable.from_layout(lay)
    deterministic_torch()
    dev = torch.device("cuda")
    nets = {}
    for key in ("v3", "v21b"):
        ck = table.verify(key)
        nets[key] = MapMaDV2Inference(str(ck.path), load_config(str(ck.config)), dev, ck.sha256)
    cfg3 = nets["v3"].cfg
    pc = cfg3["map"]["past_moves"]
    if int(cfg3["context_size"]) != 3 or int(lay.cfg["policy"]["context_spacing"]) != 5 or doc["context"] != [15, 10, 5, 0]:
        raise SystemExit("context mismatch: the states were rendered for 4 pictures, spacing 5")
    m = cfg3["map"]
    size, near_m, far_m = int(m["size"]), float(m["resolution"]), float(m["far_resolution"])
    by_run: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in states:
        by_run[f"{s['arm']}/{s['run']}"].append(s)
    past: Dict[int, np.ndarray] = {}
    inputs: Dict[int, Dict[str, Any]] = {}
    logged0: Dict[int, Optional[bool]] = {}
    for key in sorted(by_run):
        arm, rid = key.split("/")
        log = steplog.read(root / "logs" / arm / f"{rid}.jsonl")
        hist = pose_history(log)
        steps = [x for x in log if x["kind"] == "step"]
        fr = np.load(lay.base / "v3diag" / "frames" / arm / f"{rid}.npz")
        pic = dict(zip(fr["steps"].tolist(), fr["rgb"]))
        rebuild = None
        for s in sorted(by_run[key], key=lambda x: x["step"]):
            t = s["step"]
            past[s["id"]] = past_displacements(hist[:t + 1, :2], hist[:t + 1, 2], t, int(pc["n"]), int(pc["spacing"]),
                                               float(pc["scale_m"]))
            maps = None
            if s["mode"] == "shown":
                if rebuild is None:
                    rebuild = MapRebuild(load_evidence(root / "evidence" / arm / f"{rid}.npz"), size, near_m, far_m, 4)
                maps = rebuild.windows(t)
            inputs[s["id"]] = {"frames": [pic[k] for k in s["frames"]], "maps": maps}
            nxt = steps[t] if t < len(steps) else None  # step line t + 1 = the action chosen at frame t
            pm = (nxt or {}).get("policy") or {}
            logged0[s["id"]] = bool(behind(np.asarray(pm["path_m"][0]), deg)) if pm.get("path_m") else None
    rng = np.random.default_rng(int(d["seed"]))
    shuffle: Dict[int, int] = {}
    for mode in ("shown", "hidden"):
        ids = [s["id"] for s in states if s["mode"] == mode]
        perm = rng.permutation(len(ids))
        shuffle.update({ids[i]: ids[int(perm[i])] for i in range(len(ids))})
    rows: Dict[int, Dict[str, Any]] = {}
    for s in states:
        i, inp = s["id"], inputs[s["id"]]
        shown = s["mode"] == "shown"
        near, far = (inp["maps"][0], inp["maps"][1]) if shown else (np.zeros((4, 64, 64), np.float32),) * 2
        r: Dict[str, Any] = {"mode": s["mode"], "part": s["part"], "logged_path0_behind": logged0[i]}
        true_past = torch.as_tensor(past[i])[None].to(dev)
        for cond in CONDITIONS:
            net = nets["v21b" if cond == "v21b" else "v3"]
            tok = None if cond == "v21b" else (past[shuffle[i]] if cond == "shuffled" else past[i])
            x = net.encoder_inputs(inp["frames"], near, far, shown, shown, None, tok)
            if cond == "masked":
                x["past_move"] = torch.zeros_like(x["past_move"])
                x["input_past_mask"] = torch.ones_like(x["input_past_mask"])
            out = sample_paths(net, x, 15000 + i)
            first = out["paths_m"][:, 0, :]
            b = behind(first, deg)
            r[cond] = {"path0": bool(b[0]), "all8": float(b.mean())}
            if cond in ("logged", "masked"):
                pred = net.model.vision_encoder.predict_past(out["cond"])
                r[cond]["past_mse"] = float(torch.mean((pred.reshape(1, -1) - true_past.reshape(1, -1)) ** 2))
        rows[i] = r
    res: Dict[str, Any] = {"states": len(rows), "behind_deg": deg, "by_mode": {}}
    for mode in ("shown", "hidden"):
        for part in ("all", "early", "late"):
            sel = [r for r in rows.values() if r["mode"] == mode and (part == "all" or r["part"] == part)]
            if not sel:
                continue
            e: Dict[str, Any] = {"n": len(sel)}
            for cond in CONDITIONS:
                e[cond] = {"path0": float(np.mean([r[cond]["path0"] for r in sel])),
                           "all8": float(np.mean([r[cond]["all8"] for r in sel]))}
                if "past_mse" in sel[0][cond]:
                    e[cond]["past_mse"] = float(np.mean([r[cond]["past_mse"] for r in sel]))
            lg = [r["logged_path0_behind"] for r in sel if r["logged_path0_behind"] is not None]
            e["logged_run_path0"] = float(np.mean(lg)) if lg else None
            e["logged_run_n"] = len(lg)
            res["by_mode"][f"{mode}/{part}"] = e
    h = res["by_mode"].get("hidden/all")
    cut = None if not h or h["logged"]["path0"] == 0 else 1.0 - h["masked"]["path0"] / h["logged"]["path0"]
    reading = ("token explains the reversal" if cut is not None and cut >= float(d["reading_cut"]) - 1e-12
               else "label share / q explains it")
    res.update(relative_cut_hidden=cut, reading=reading)
    write_text_atomic(lay.base / "v3diag" / "diag.json", json.dumps({"summary": res, "rows": rows}, indent=1) + "\n")
    L = ["# 15c · v3's backward waypoints with the past-move token shown / masked / shuffled (offline)", "",
         f"{len(rows)} states from v3's 14b-3 practice runs (seed {d['seed']}); behind = first waypoint |bearing| > "
         f"{deg:.0f} deg. Same diffusion noise for every condition of a state.", "",
         "| mode / steps | n | v3 logged token: path 0 / all 8 | v3 masked | v3 shuffled | v2.1b (no token) | past-head "
         "MSE logged / masked | logged run (path 0, net steps) |", "|---|---|---|---|---|---|---|---|"]
    for k, e in res["by_mode"].items():
        L.append(f"| {k} | {e['n']} | {e['logged']['path0']:.3f} / {e['logged']['all8']:.3f} | "
                 f"{e['masked']['path0']:.3f} / {e['masked']['all8']:.3f} | {e['shuffled']['path0']:.3f} / "
                 f"{e['shuffled']['all8']:.3f} | {e['v21b']['path0']:.3f} / {e['v21b']['all8']:.3f} | "
                 f"{e['logged']['past_mse']:.4f} / {e['masked']['past_mse']:.4f} | "
                 f"{'-' if e['logged_run_path0'] is None else format(e['logged_run_path0'], '.3f')} ({e['logged_run_n']}) |")
    L += ["", f"Relative cut of the maps-hidden path-0 behind share by masking: "
              f"{'-' if cut is None else format(cut, '.3f')} (pre-set: >= {d['reading_cut']}) -> **{reading}**."]
    write_text_atomic(lay.base / "v3diag" / "diag.md", "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
