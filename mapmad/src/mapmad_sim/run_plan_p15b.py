"""The Phase 15b run plan (kickoff .p15b_kickoff.md §3-§4; p15b_rules.md): which closed-loop calls a stage makes --
one place for the chain (train/scripts/mapmad_p14/p14_plan.py with a p15b_* config), the checks and the tables.

    plan = P15bPlan.load(config_file, outputs)       # configs/p15b_care.yaml
    plan.calls("e1")                                 # [Call(label, subdir, set, recog, seeds, arms, episodes), ...]

Cells (practice set p13d + p14d, seed index 0):
- C0 = P*: network arms = p14b2_recog/runs/detam (reused after the reproduction), F = p15a_stop/runs/c0 (reference);
- E1 = P* + CARE (`_care`), the three network arms only (F drives with its own planner: CARE does not apply).
Stages:
- `repro` (gate row 5): per GPU g, M21b_w4_d_am and N_w4_d_am (CARE off) on the first two p13d episodes whose 14b-2
  run of that arm ran on GPU g -> checks/repro_g<g>, compared byte for byte with the 14b-2 logs (15a's stage, unchanged);
- `e1`: one call per practice part (p13d, p14d) -> runs/e1_care;
- `det` (gate row 8): the first p13d episode (file order; P14_EPISODES respected), M21b_w4_d_am_care twice on one GPU
  -> checks/det_a, checks/det_b.
DRY runs: P14_EPISODES (space-separated ids) keeps only those episodes. Pure Python + PyYAML.
"""

from pathlib import Path
from typing import List, Tuple

from mapmad_sim.run_plan_p14 import PARTS, Call
from mapmad_sim.run_plan_p15a import NET_ARMS, P15aPlan

STAGES = ("repro", "e1", "det")
E1_SUFFIX = "_care"
E1_ARMS: Tuple[str, ...] = tuple(a + E1_SUFFIX for a in NET_ARMS)
E1_SUBDIR = "runs/e1_care"
DET_ARM = "M21b_w4_d_am_care"


class P15bPlan(P15aPlan):
    """The calls of every Phase 15b stage (module docstring)."""

    def calls(self, stage: str) -> List[Call]:
        if stage == "repro":
            return super().calls("repro")
        if stage == "e1":
            eps = (lambda s: tuple(self.episode_ids(s)) if self.only else ())  # noqa: E731
            return [Call(f"e1_{s}", E1_SUBDIR, s, "picked", (0,), E1_ARMS, eps(s)) for s in PARTS]
        if stage == "det":
            ids = self.episode_ids("p13d")
            e = (ids[0],) if ids else ()
            return [Call(f"det_{x}", f"checks/det_{x}", "p13d", "picked", (0,), (DET_ARM,), e) for x in ("a", "b")]
        raise ValueError(f"unknown stage {stage}")


def plan_for(config_file: Path) -> type:
    """P15bPlan for a Phase 15b config (p15b_*), else the earlier phases' choice."""
    if "p15b" in Path(config_file).name:
        return P15bPlan
    from mapmad_sim.run_plan_p15a import plan_for as older

    return older(config_file)


__all__ = ["P15bPlan", "STAGES", "E1_ARMS", "E1_SUBDIR", "E1_SUFFIX", "DET_ARM", "plan_for"]
