#!/usr/bin/env python3
"""Phase 15b budget ledger (kickoff §3.1; 15a architecture scan item 2): GPU-minutes per chain step, kept in one JSON
file on disk so that relaunches never reset the count. Host side, standard library only.

    budget_ledger.py <ledger.json> init  <step> <budget_gpu_h>        # once per step (idempotent; a changed budget refuses)
    budget_ledger.py <ledger.json> add   <step> <gpu_min> [--runs N] [--note TEXT]
    budget_ledger.py <ledger.json> check <step>                       # exit 0 within 1.5 x budget, 4 over (= the stop)
    budget_ledger.py <ledger.json> total <step>                       # prints the step's GPU-minutes so far
    budget_ledger.py <ledger.json> report                             # one line per step

The unit is GPU-time = wall time x GPUs in use (Phase 14b-3's one unit, CL_UNIT_DIV=1). The chain appends an entry
after every poll interval of a closed-loop step (the GPU-minutes of that interval and the runs that completed in it)
and after every other GPU job; every (re)launch reads the file, so the 1.5x stop compares the step's whole history
with its budget. Writes are atomic (temp file + rename) under an exclusive lock, so the chain and a second writer
never lose an entry.
"""

import argparse
import fcntl
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

STOP_FACTOR = 1.5
OVER_EXIT = 4


class LedgerError(RuntimeError):
    """A step used before `init`, or `init` with another budget."""


@contextmanager
def locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


class Ledger:
    """The ledger file (module docstring). Every method re-reads the file, so two objects on one file agree."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def _read(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {"unit": "GPU-minutes (wall x GPUs)", "stop_factor": STOP_FACTOR, "steps": {}}
        return json.loads(self.path.read_text())

    def _write(self, doc: Dict[str, Any]) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(doc, indent=1) + "\n")
        os.replace(tmp, self.path)

    def init(self, step: str, budget_h: float) -> None:
        with locked(self.path):
            doc = self._read()
            s = doc["steps"].get(step)
            if s is None:
                doc["steps"][step] = {"budget_gpu_h": float(budget_h), "entries": []}
                self._write(doc)
            elif abs(float(s["budget_gpu_h"]) - float(budget_h)) > 1e-9:
                raise LedgerError(f"step {step}: budget {s['budget_gpu_h']} GPU-h already recorded, not {budget_h}")

    def add(self, step: str, gpu_min: float, runs: int = 0, note: str = "", when: Optional[str] = None) -> float:
        """Append one entry; returns the step's new total (GPU-minutes)."""
        with locked(self.path):
            doc = self._read()
            if step not in doc["steps"]:
                raise LedgerError(f"step {step}: init it first")
            doc["steps"][step]["entries"].append({"time": when or time.strftime("%Y-%m-%d %H:%M:%S"),
                                                  "gpu_min": round(float(gpu_min), 3), "runs": int(runs), "note": note})
            self._write(doc)
        return self.total(step)

    def entries(self, step: str) -> List[Dict[str, Any]]:
        return list(self._read()["steps"].get(step, {}).get("entries", []))

    def total(self, step: str) -> float:
        return float(sum(e["gpu_min"] for e in self.entries(step)))

    def budget_min(self, step: str) -> float:
        s = self._read()["steps"].get(step)
        if s is None:
            raise LedgerError(f"step {step}: init it first")
        return 60.0 * float(s["budget_gpu_h"])

    def over(self, step: str) -> bool:
        """True when the step's ledger total is above 1.5 x its budget (the kickoff §8 budget stop)."""
        return self.total(step) > STOP_FACTOR * self.budget_min(step) + 1e-9

    def report(self) -> List[str]:
        out = []
        for step, s in self._read()["steps"].items():
            tot = sum(e["gpu_min"] for e in s["entries"])
            out.append(f"{step}: {tot / 60:.2f} of {s['budget_gpu_h']:.2f} GPU-h (stop above "
                       f"{STOP_FACTOR * s['budget_gpu_h']:.2f}); {len(s['entries'])} entries, "
                       f"{sum(e['runs'] for e in s['entries'])} runs")
        return out


def number(text: str) -> float:
    """A CLI number; a decimal comma (a tr_TR shell's awk / printf) is read as a point."""
    return float(text.replace(",", "."))


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("ledger", type=Path)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init")
    s.add_argument("step")
    s.add_argument("budget_h", type=number)
    s = sub.add_parser("add")
    s.add_argument("step")
    s.add_argument("gpu_min", type=number)
    s.add_argument("--runs", type=int, default=0)
    s.add_argument("--note", default="")
    for name in ("check", "total"):
        sub.add_parser(name).add_argument("step")
    sub.add_parser("report")
    a = p.parse_args(argv)
    led = Ledger(a.ledger)
    if a.cmd == "init":
        led.init(a.step, a.budget_h)
    elif a.cmd == "add":
        print(f"{led.add(a.step, a.gpu_min, a.runs, a.note):.1f}")
    elif a.cmd == "total":
        print(f"{led.total(a.step):.1f}")
    elif a.cmd == "check":
        tot, lim = led.total(a.step), STOP_FACTOR * led.budget_min(a.step)
        print(f"{a.step}: {tot:.1f} GPU-min of stop line {lim:.1f}")
        return OVER_EXIT if led.over(a.step) else 0
    else:
        print("\n".join(led.report()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
