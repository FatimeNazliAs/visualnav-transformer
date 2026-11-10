#!/usr/bin/env python3
"""Phase 15b GPU policy (kickoff §3.2): the one settings file the GPU watcher, gpu_place.py and the chain read
(mapmad/configs/p15b_gpu_policy.yaml, copied to <out_dir>/driver/gpu_policy.yaml). Host side, PyYAML only.

    gpu_policy.py show  <policy.yaml>             # sha256 + the file, for the chain's launch log
    gpu_policy.py pairs <policy.yaml> <free_mib> [--cut N]   # pairs that fit on a GPU with free_mib free now
    gpu_policy.py get   <policy.yaml> <dotted.key>           # one value (e.g. free_rule.check_s)

`load(path)` -> GpuPolicy. Without a policy (env MAPMAD_GPU_POLICY unset) the watcher and the placer keep their old
environment settings (CHECK_S, FREE_CHECKS, RECENT_S, MAPMAD_GPU_TOLERATE_USERS): earlier chains are unchanged.
"""

import hashlib
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional

import yaml

ENV = "MAPMAD_GPU_POLICY"


@dataclass(frozen=True)
class GpuPolicy:
    owner_env: str
    check_s: int
    free_checks: int
    recent_s: int
    live_check: bool
    tolerated: FrozenSet[str]
    idle_util_pct: float
    headroom_mib: int
    pairs_per_gpu: int
    pair_mib: int
    yoloe_mib: int
    own_headroom_mib: int
    koray_user: str
    koray_max_workers: int
    oom_trash: bool
    oom_rerun_once: bool
    oom_pairs_down: int
    raw: Dict[str, Any]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GpuPolicy":
        fr, ts, pl, oom = d["free_rule"], d["tolerated_services"], d["placement"], d["oom"]
        return cls(str(d["owner_env"]), int(fr["check_s"]), int(fr["free_checks"]), int(fr["recent_s"]),
                   bool(fr["live_check"]), frozenset(str(u) for u in ts["users"]), float(ts["idle_util_pct"]),
                   int(ts["headroom_mib"]), int(pl["pairs_per_gpu"]), int(pl["pair_mib"]), int(pl["yoloe_mib"]),
                   int(pl["own_headroom_mib"]), str(pl["koray"]["user"]), int(pl["koray"]["max_workers"]),
                   bool(oom["trash"]), bool(oom["rerun_once"]), int(oom["pairs_down"]), d)

    def launch_need_mib(self, pairs: int = 1) -> int:
        """Free VRAM a GPU needs before we start `pairs` pairs and a YOLOE server there."""
        return self.headroom_mib + self.own_headroom_mib + self.yoloe_mib + pairs * self.pair_mib

    def pairs_that_fit(self, free_mib: float, cut: int = 0) -> int:
        """Pairs we may start on a GPU with free_mib free now (none of ours there): the policy's pairs per GPU minus
        the OOM cuts so far (floor 1), capped by memory; 0 = the GPU cannot take even one pair."""
        want = max(1, self.pairs_per_gpu - cut * self.oom_pairs_down)
        room = free_mib - self.headroom_mib - self.own_headroom_mib - self.yoloe_mib
        return max(0, min(want, int(room // self.pair_mib)))

    def service_busy(self, util_pct: float, has_tolerated: bool, has_own: bool) -> bool:
        """A GPU holding a tolerated service (and none of our processes) is busy while the service works."""
        return has_tolerated and not has_own and util_pct > self.idle_util_pct


def load(path: Optional[str] = None) -> Optional[GpuPolicy]:
    """The policy at `path` (default: env MAPMAD_GPU_POLICY); None when neither is given."""
    path = path or os.environ.get(ENV)
    if not path:
        return None
    with open(path) as f:
        return GpuPolicy.from_dict(yaml.safe_load(f))


def file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(argv: Optional[List[str]] = None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    cmd, path = a[0], a[1]
    pol = load(path)
    if cmd == "show":
        print(f"gpu policy {path} sha256 {file_sha256(path)}")
        print(open(path).read().rstrip())
    elif cmd == "pairs":
        cut = int(a[a.index("--cut") + 1]) if "--cut" in a else 0
        print(pol.pairs_that_fit(float(a[2]), cut))
    elif cmd == "get":
        v: Any = pol.raw
        for k in a[2].split("."):
            v = v[k]
        print(" ".join(map(str, v)) if isinstance(v, list) else v)
    else:
        raise SystemExit(f"unknown command {cmd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
