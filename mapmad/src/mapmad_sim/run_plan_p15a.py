"""The Phase 15a run plan (kickoff .p15a_kickoff.md §3-§4; p15a_rules.md §3): which closed-loop calls a stage makes --
one place for the chain (train/scripts/mapmad_p14/p14_plan.py with a p15a_* config), the checks and the tables.

    plan = P15aPlan.load(config_file, outputs)       # configs/p15a_stop.yaml
    plan.calls("c1")                                 # [Call(label, subdir, set, recog, seeds, arms, episodes), ...]

Cells (practice set p13d + p14d, seed index 0; the 14b-2 "both" cell's arms M21b, M21bh, N + the frontier planner F):
- C0 = P*: the network arms = p14b2_recog/runs/detam (reused after the reproduction check), F = runs/c0 (new, F_d);
- C1 = P* + F1-med (`_f1`), C2 = P* + VLM check (`_vlm`, the half-A pick), C3 = both (`_f1vlm`, only if C1 and C2
  pass the keep rule).
Stages:
- `repro` (gate row 5): per GPU g, the arms M21b_w4_d_am and N_w4_d_am on the first two p13d episodes whose 14b-2 run
  of that arm ran on GPU g -> checks/repro_g<g>, compared byte for byte with the 14b-2 logs (every new switch off);
- `c0f` / `c1` / `c2` / `c3`: one call per practice part (p13d, p14d);
- `det` (gate row 8): the first p13d episode whose 14b-2 M21b run fires the stop rule, M21b_w4_d_am_vlm three times
  on one GPU: det_a, det_b (VLM cache off: the model is asked) and det_c (cache on);
- `r1drive` (kickoff fallback "no RGB frames"): half A, the network arms with V1 and V3 named explicitly.
DRY runs: P14_EPISODES (space-separated ids) keeps only those episodes. Pure Python + PyYAML.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

from mapmad_sim.run_layout import run_id
from mapmad_sim.run_plan_p14 import PARTS, Call, P14Plan
from mapmad_sim.run_plan_p14b3 import run_gpus

STAGES = ("repro", "c0f", "c1", "c2", "c3", "det", "r1drive")
NET_ARMS = ("M21b_w4_d_am", "M21bh_w4_d_am", "N_w4_d_am")  # P* (the 14b-2 "both" cell)
F_ARM = "F_d"  # the frontier planner with the FT detector (P*'s stop)
C0_ARMS = NET_ARMS + (F_ARM,)
SUFFIX = {"c0": "", "c1": "_f1", "c2": "_vlm", "c3": "_f1vlm"}
CELL_SUBDIR = {"c1": "runs/c1_f1med", "c2": "runs/c2_vlm", "c3": "runs/c3_both"}
C0_REUSE = "p14b2_recog/runs/detam"  # below <outputs>: C0's network arms (read only)
C0_F_SUBDIR = "runs/c0"  # below <out_dir>: C0's F runs (new)
REPRO_ARMS = ("M21b_w4_d_am", "N_w4_d_am")
REPRO_EPS = 2  # episodes per arm and GPU: 2 arms x 2 = 4 runs per GPU (kickoff §3 item 4)
DET_ARM = "M21b_w4_d_am_vlm"
VLM_RECOG = "picked+vlm"  # the chain: recogniser "picked" + VLM=qwen3vl (one VLM server per GPU)


def cell_arms(cell: str) -> Tuple[str, ...]:
    """The arms of a cell (C0..C3), F last."""
    return tuple(a + SUFFIX[cell] for a in C0_ARMS)


class P15aPlan(P14Plan):
    """The calls of every Phase 15a stage (module docstring)."""

    def calls(self, stage: str) -> List[Call]:
        eps = (lambda s: tuple(self.episode_ids(s)) if self.only else ())  # noqa: E731
        if stage == "repro":
            out = []
            for g in (0, 1):
                for arm in REPRO_ARMS:
                    e = self.episodes_on_gpu(C0_REUSE, "p13d", arm, g, REPRO_EPS)
                    out.append(Call(f"repro_g{g}_{arm}", f"checks/repro_g{g}", "p13d", "picked", (0,), (arm,), e))
            return out
        if stage == "c0f":
            return [Call(f"c0f_{s}", C0_F_SUBDIR, s, "picked", (0,), (F_ARM,), eps(s)) for s in PARTS]
        if stage in CELL_SUBDIR:
            recog = VLM_RECOG if "vlm" in SUFFIX[stage] else "picked"
            return [Call(f"{stage}_{s}", CELL_SUBDIR[stage], s, recog, (0,), cell_arms(stage), eps(s)) for s in PARTS]
        if stage == "det":
            e = self.first_firing_episode()
            return [Call(f"det_{x}", f"checks/det_{x}", "p13d", VLM_RECOG, (0,), (DET_ARM,), (e,) if e else ())
                    for x in ("a", "b", "c")]
        if stage == "r1drive":
            out = []
            for v in ("v1", "v3"):
                arms = tuple(f"{a}_{v}" for a in NET_ARMS)
                for s in PARTS:
                    ha = tuple(e for e in self.episode_ids(s) if self.half_of().get(e) == "A")
                    out.append(Call(f"r1d_{v}_{s}", f"runs/r1_{v}", s, VLM_RECOG, (0,), arms, ha))
            return out
        raise ValueError(f"unknown stage {stage}")

    def half_of(self) -> Dict[str, str]:
        """episode id -> practice half (A | B)."""
        f = self.base / self.cfg["sets"]["practice"]["file"]
        return dict(json.loads(f.read_text())["episode_half"])

    def all_ids(self, set_name: str) -> List[str]:
        only, self.only = self.only, set()
        try:
            return self.episode_ids(set_name)
        finally:
            self.only = only

    def episodes_on_gpu(self, subdir: str, set_name: str, arm: str, gpu: int, n: int) -> Tuple[str, ...]:
        """The first n episodes of the set (file order) whose seed-0 run of `arm` in <outputs>/<subdir> ran on GPU
        `gpu` (its progress lines)."""
        gpus = run_gpus(self.table.outputs / subdir)
        return tuple([e for e in self.all_ids(set_name) if gpus.get((arm, run_id(e, 0))) == gpu][:n])

    def first_firing_episode(self, tau: float = 0.45) -> str:
        """The first p13d episode (file order; P14_EPISODES respected) whose 14b-2 M21b run has a step with rule value
        >= tau (so the VLM check is asked); '' if none."""
        root = self.table.outputs / C0_REUSE / "logs" / NET_ARMS[0]
        for e in self.episode_ids("p13d"):
            f = root / f"{run_id(e, 0)}.jsonl"
            if not f.exists():
                continue
            for line in f.read_text().splitlines():
                d = json.loads(line)
                if d.get("kind") == "step" and (d.get("rule_value") or 0.0) >= tau - 1e-12:
                    return e
        return ""

    def runs(self, call: Call) -> int:
        n = len(call.episodes) if call.episodes else len(self.episode_ids(call.set))
        return n * len(call.arms)


def plan_for(config_file: Path) -> type:
    """P15aPlan for a Phase 15a config (p15a_*), else the earlier phases' choice."""
    if "p15a" in Path(config_file).name:
        return P15aPlan
    from mapmad_sim.run_plan_p14b3 import plan_for as older

    return older(config_file)


__all__ = ["P15aPlan", "STAGES", "NET_ARMS", "F_ARM", "C0_ARMS", "SUFFIX", "CELL_SUBDIR", "C0_REUSE", "C0_F_SUBDIR",
           "REPRO_ARMS", "DET_ARM", "VLM_RECOG", "cell_arms", "plan_for"]
