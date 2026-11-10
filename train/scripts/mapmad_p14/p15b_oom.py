#!/usr/bin/env python3
"""Phase 15b OOM triage (kickoff §3.2, GPU policy `oom`): after a closed-loop call, every crash record caused by CUDA
out of memory (a shared service grew next to us) is moved -- with that run's partial files -- to
<trash>/<subdir>/<kind>/<arm>/ (never deleted) so the run runs once more; a run whose crash record is OOM again after
that re-run, or any other crash, stays as a crash (the crash-rate stop counts only those). Host side, stdlib only.

    p15b_oom.py <run_root> <trash_dir> <seen.json> <arm> [<arm> ...]
prints "moved <n> recurring <m>"; seen.json keeps the run ids already given their one re-run.
"""

import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

KINDS = ("summaries", "logs", "dets", "evidence", "vlm_timing")
OOM_TEXT = ("out of memory", "OutOfMemoryError", "CUDA error: out of memory")


def is_oom(crash: Path) -> bool:
    text = crash.read_text(errors="replace")
    return any(t in text for t in OOM_TEXT)


def triage(root: Path, trash: Path, seen_file: Path, arms: List[str]) -> Tuple[int, int]:
    seen = set(json.loads(seen_file.read_text())) if seen_file.exists() else set()
    moved = recurring = 0
    for arm in arms:
        for crash in sorted((root / "summaries" / arm).glob("*.crash.json")):
            rid = crash.name[:-len(".crash.json")]
            key = f"{root.name}/{arm}/{rid}"
            if not is_oom(crash) or key in seen:
                recurring += 1
                continue
            for kind in KINDS:
                folder = root / kind / arm
                for f in sorted(folder.glob(f"{rid}*")) if folder.exists() else []:
                    dst = trash / root.name / kind / arm / f.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(f, dst)
            seen.add(key)
            moved += 1
    seen_file.parent.mkdir(parents=True, exist_ok=True)
    seen_file.write_text(json.dumps(sorted(seen), indent=0) + "\n")
    return moved, recurring


def main() -> int:
    root, trash, seen = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    moved, recurring = triage(root, trash, seen, sys.argv[4:])
    print(f"moved {moved} recurring {recurring}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
