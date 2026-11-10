"""Phase 15b gate checks (G15b rows 4-8; NoMaD side, numpy only; config p15b_care.yaml):

    python -m vint_train.mapmad.closed_loop.p15b_checks repro --config <cfg> --gpus 0 1   # row 5: CARE off = P*
    python -m vint_train.mapmad.closed_loop.p15b_checks det --config <cfg>                # row 8: E1 twice, same GPU
    python -m vint_train.mapmad.closed_loop.p15b_checks fairness --config <cfg>           # row 7
    python -m vint_train.mapmad.closed_loop.p15b_checks contamination --config <cfg>      # row 6
    python -m vint_train.mapmad.closed_loop.p15b_checks sha --config <cfg> --tag before   # row 7: weights sha256
    python -m vint_train.mapmad.closed_loop.p15b_checks ledger --config <cfg> --pytest-log <f>   # row 4

- repro: the 15a stage, unchanged: 4 P* runs per GPU (M21b, N; CARE off) byte-identical to the 14b-2 'both' runs
  (log + dets + evidence) on the GPU that drove them.
- det: det_a and det_b (M21b + P* + CARE, one p13d episode, one GPU): log + dets + evidence identical, and CARE acted
  (>= 1 step with obstacle points).
- fairness: every E1 run (657) present, on the frozen practice fingerprints, with the arm's checkpoint sha256, its
  switches (care) and the FT recogniser; no crash record left.
- contamination: every run log below <out_dir> (runs/, checks/) is a practice episode (p13d / p14d); no exam set
  (hm3d, examb, hssd) in the config; no HSSD exam-pool scene id in any run log, render index or H3 file below
  <out_dir> (H3 renders and smoke runs: dev-pool scenes only); the guard test result (pytest log) passed.
- sha: v2.1b, official NoMaD, FT YOLOE -> checks/sha256_<tag>.json; with --tag after, equal to "before".
- ledger: the ledger / policy unit tests passed (pytest log of tests/test_p15b_driver.py, incl. the 15a D2 replay),
  and chain.log shows the policy file (sha256 line) after every chain start.
Results go to <out_dir>/checks/checks.json + checks.md; a failing check exits 3.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from mapmad_sim.arm_table import ArmTable, file_sha256
from mapmad_sim.episodes import load_episodes
from mapmad_sim.run_layout import RunLayout, parse_run_id, run_id, write_text_atomic
from mapmad_sim.run_plan_p15a import C0_REUSE
from mapmad_sim.run_plan_p15b import P15bPlan
from mapmad_sim.run_plan_p14b3 import run_gpus
from vint_train.mapmad.closed_loop.p15a_checks import differing

STOP_EXIT = 3
SUMMARY_KEYS = ("ledger", "repro", "det", "contamination", "fairness", "sha256_before", "sha256_after")
FT_SHA = "93c66d287b1ae11c351364045c640eaf9d92c5432f15d825ccfc5b6850e04fd3"


def merge(layout: RunLayout, key: str, value: Dict[str, Any]) -> None:
    f = layout.base / "checks" / "checks.json"
    doc = json.loads(f.read_text()) if f.exists() else {}
    doc[key] = value
    write_text_atomic(f, json.dumps(doc, indent=1) + "\n")
    lines = ["# Phase 15b checks (gate rows 4-8)", ""]
    for k in SUMMARY_KEYS:
        if k in doc:
            lines.append(f"- **{k}:** {'PASS' if doc[k].get('pass') else 'FAIL'} — {doc[k].get('summary', '')}")
    write_text_atomic(layout.base / "checks" / "checks.md", "\n".join(lines) + "\n")


def finish(layout: RunLayout, key: str, value: Dict[str, Any]) -> None:
    merge(layout, key, value)
    print(f"{key}: {'PASS' if value['pass'] else 'FAIL'} — {value['summary']}", flush=True)
    if not value["pass"]:
        raise SystemExit(STOP_EXIT)


def cmd_repro(args) -> None:
    lay = RunLayout.load(args.config)
    ok_n, bad = 0, []
    for c in P15bPlan.from_cfg(lay).calls("repro"):
        g = int(c.label.split("_g")[1].split("_")[0])
        if g not in args.gpus:
            continue
        root = lay.base / c.subdir
        gpus = run_gpus(root)
        for arm in c.arms:
            for e in c.episodes:
                rid = run_id(e, 0)
                if gpus.get((arm, rid)) != g:
                    bad.append(f"{arm}/{rid}: driven on GPU {gpus.get((arm, rid))}, not {g}")
                    continue
                d = differing(root, lay.outputs / C0_REUSE, rid, arm)
                bad += [f"{arm}/{rid}: {d}"] if d else []
                ok_n += 0 if d else 1
    need = 4 * len(args.gpus)
    ok = not bad and ok_n >= need
    finish(lay, "repro", {"identical": ok_n, "needed": need, "differ": bad, "gpus": args.gpus, "pass": ok,
                          "summary": f"{ok_n}/{need} P* runs (M21b, N; CARE off) byte-identical to the 14b-2 'both' runs "
                                     f"on the GPU that drove them (GPUs {args.gpus}; log + dets + evidence)"
                                     + ("" if ok else f"; FAIL {bad[:4]}")})


def cmd_det(args) -> None:
    lay = RunLayout.load(args.config)
    calls = P15bPlan.from_cfg(lay).calls("det")
    a, b = (lay.base / c.subdir for c in calls)
    bad, care_steps, gpus = [], 0, set()
    arm, e = calls[0].arms[0], calls[0].episodes[0]
    rid = run_id(e, 0)
    for root in (a, b):
        gpus.add(run_gpus(root).get((arm, rid)))
    d = differing(a, b, rid, arm)
    if d:
        bad.append(str(d))
    log = a / "logs" / arm / f"{rid}.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            s = json.loads(line)
            care_steps += int(s.get("kind") == "step" and ((s.get("policy") or {}).get("care") or {}).get("n", 0) > 0)
    ok = not bad and care_steps > 0 and len(gpus) == 1 and None not in gpus
    finish(lay, "det", {"differ": bad, "care_steps": care_steps, "gpus": sorted(map(str, gpus)), "pass": ok,
                        "summary": f"E1 episode {e} (M21b + P* + CARE) twice on GPU {sorted(map(str, gpus))}: log + dets + "
                                   f"evidence identical; CARE saw obstacles on {care_steps} steps"
                                   + ("" if ok else f"; FAIL {bad} gpus {gpus}")})


def cmd_fairness(args) -> None:
    lay = RunLayout.load(args.config)
    plan = P15bPlan.from_cfg(lay)
    table = ArmTable.from_layout(lay)
    fps: Dict[str, str] = {}
    problems: List[str] = []
    planned = present = 0
    for c in plan.calls("e1"):
        fps.setdefault(c.set, load_episodes(plan.set_file(c.set))[1])
        root = lay.base / c.subdir
        ids = list(c.episodes) if c.episodes else plan.episode_ids(c.set)
        for arm in c.arms:
            a = table.arm(arm)
            sha = table.checkpoint(a.checkpoint).sha256
            for e in ids:
                planned += 1
                rid = run_id(e, 0)
                summ, log = root / "summaries" / arm / f"{rid}.json", root / "logs" / arm / f"{rid}.jsonl"
                if not summ.exists():
                    crashed = (root / "summaries" / arm / f"{rid}.crash.json").exists()
                    problems.append(f"{arm} {rid}: " + ("crashed" if crashed else "missing"))
                    continue
                head = json.loads(log.read_text().splitlines()[0])
                if head["episodes_fingerprint"] != fps[c.set]:
                    problems.append(f"{arm} {rid}: fingerprint {head['episodes_fingerprint'][:12]}")
                if head.get("weights_sha256") != sha:
                    problems.append(f"{arm} {rid}: weights sha256")
                if head.get("switches", {}) != a.switches or a.switches.get("care") != "care":
                    problems.append(f"{arm} {rid}: switches {head.get('switches')}")
                if head.get("recogniser") != "picked":
                    problems.append(f"{arm} {rid}: recogniser {head.get('recogniser')}")
                present += 1
    ok = not problems and planned > 0
    finish(lay, "fairness", {
        "planned": planned, "present": present, "problems": problems, "pass": ok,
        "summary": f"{present}/{planned} planned E1 runs complete on the frozen practice fingerprints ("
                   + ", ".join(f"{s} {f[:8]}…" for s, f in fps.items()) + "), checkpoint sha256, switches (care) and "
                   "the FT recogniser matched" + ("" if ok else f"; problems: {problems[:5]} (+{max(len(problems) - 5, 0)})")})


def pytest_passed(txt: str, test_file: str) -> bool:
    """A pytest -v log ran `test_file` and its final summary line ("== N passed in Xs ==") reports passes only (no
    failed / error counts). Test names are not searched for words (a test may be called ..._as_failed)."""
    summary = [ln for ln in txt.splitlines() if re.search(r"\d+ (passed|failed|errors?)\b", ln)]
    if test_file not in txt or not summary:
        return False
    last = summary[-1]
    return bool(re.search(r"\d+ passed", last)) and not re.search(r"\d+ (failed|errors?)\b", last)


def hssd_exam_hits(base: Path, exam: List[str]) -> List[str]:
    """Files below base/hssd (except the frozen exam set and the pool lists) and every run log that name an exam-pool
    scene in a rendered / driven context: H3 frame indexes, smoke-run logs, render logs."""
    pat = re.compile("|".join(re.escape(s) for s in exam)) if exam else None
    hits = []
    if pat is None:
        return hits
    roots = [base / "hssd" / "dev", base / "hssd" / "h3"]
    for r in roots:
        for f in sorted(r.rglob("*")) if r.exists() else []:
            if f.is_file() and f.suffix in (".json", ".jsonl", ".md", ".log", ".csv", ".txt"):
                if pat.search(f.read_text(errors="replace")):
                    hits.append(str(f.relative_to(base)))
    return hits


def cmd_contamination(args) -> None:
    lay = RunLayout.load(args.config)
    plan = P15bPlan.from_cfg(lay)
    prac = set(plan.all_ids("p13d")) | set(plan.all_ids("p14d"))
    sets = lay.cfg.get("sets") or {}
    defined_exam = [k for k in ("hm3d", "examb", "hssd", "hssd_exam", "video") if sets.get(k)]
    bad: List[str] = []
    n = 0
    for sub in ("runs", "checks"):
        for f in sorted((lay.base / sub).rglob("logs/*/*.jsonl")):
            n += 1
            if parse_run_id(f.name[:-len(".jsonl")])[0] not in prac:
                bad.append(str(f.relative_to(lay.base)))
    from mapmad_sim.exam_guard import guard

    hits = hssd_exam_hits(lay.base, list(guard()["exam_pool"]))
    guard_ok = None
    if args.pytest_log:
        txt = Path(args.pytest_log).read_text(errors="replace") if Path(args.pytest_log).exists() else ""
        guard_ok = pytest_passed(txt, "test_p15b_exam_guard")
    ok = not bad and not defined_exam and not hits and guard_ok is not False
    finish(lay, "contamination", {
        "checked": n, "outside_practice": bad, "exam_sets_defined": defined_exam, "hssd_exam_hits": hits,
        "guard_tests": guard_ok, "pass": ok,
        "summary": f"{n} run logs, all on practice episodes (p13d ∪ p14d); no HM3D exam, exam B or HSSD exam set in "
                   f"the config; HSSD H3 / dev files name no exam-pool scene ({len(hits)} hits); exam-guard tests "
                   f"{'passed' if guard_ok else ('not run' if guard_ok is None else 'FAILED')}"
                   + ("" if ok else f"; FAIL {bad[:4]} {defined_exam} {hits[:4]}")})


def cmd_sha(args) -> None:
    lay = RunLayout.load(args.config)
    table = ArmTable.from_layout(lay)
    got: Dict[str, Any] = {}
    for key in ("v21b", "official"):
        ck = table.checkpoint(key)
        got[key] = {"path": str(ck.path), "sha256": file_sha256(ck.path), "frozen": ck.sha256}
    ft = lay.outputs / "p14b2_recog" / "train" / "ft" / "weights" / "last.pt"
    got["yoloe_ft"] = {"path": str(ft), "sha256": file_sha256(ft), "frozen": FT_SHA}
    bad = [k for k, v in got.items() if v["sha256"] != v["frozen"]]
    if args.tag == "after":
        before = json.loads((lay.base / "checks" / "sha256_before.json").read_text())
        bad += [k for k in got if before.get(k) != got[k]]
    write_text_atomic(lay.base / "checks" / f"sha256_{args.tag}.json", json.dumps(got, indent=1) + "\n")
    finish(lay, f"sha256_{args.tag}", {"bad": bad, "pass": not bad,
                                       "summary": f"v2.1b {got['v21b']['sha256'][:8]}…, official {got['official']['sha256'][:8]}…, "
                                                  f"FT {got['yoloe_ft']['sha256'][:8]}…"
                                                  + (" (= before)" if args.tag == "after" else "")
                                                  + ("" if not bad else f"; MISMATCH {bad}")})


def cmd_ledger(args) -> None:
    lay = RunLayout.load(args.config)
    txt = Path(args.pytest_log).read_text(errors="replace") if Path(args.pytest_log).exists() else ""
    tests_ok = pytest_passed(txt, "test_p15b_driver")
    log = (lay.base / "driver" / "chain.log")
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    starts = [i for i, ln in enumerate(lines) if "chain start" in ln]
    logged = [any("gpu policy" in ln and "sha256" in ln for ln in lines[i:i + 40]) for i in starts]
    ok = tests_ok and bool(starts) and all(logged)
    finish(lay, "ledger", {"tests": tests_ok, "chain_starts": len(starts), "policy_logged": sum(logged), "pass": ok,
                           "summary": f"ledger + GPU policy unit tests {'pass' if tests_ok else 'FAIL'} (relaunch keeps the "
                                      f"count; 1.5x + 1 run stops; 15a D2 replay stops at 788 > 720 GPU-min); policy "
                                      f"file logged at {sum(logged)}/{len(starts)} chain starts"})


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("repro", "det", "fairness", "contamination", "sha", "ledger"):
        s = sub.add_parser(name)
        s.add_argument("--config", type=Path, required=True)
        if name == "repro":
            s.add_argument("--gpus", type=int, nargs="+", required=True)
        if name == "sha":
            s.add_argument("--tag", choices=("before", "after"), required=True)
        if name in ("ledger", "contamination"):
            s.add_argument("--pytest-log", default="")
    args = p.parse_args(argv)
    {"repro": cmd_repro, "det": cmd_det, "fairness": cmd_fairness, "contamination": cmd_contamination,
     "sha": cmd_sha, "ledger": cmd_ledger}[args.cmd](args)


if __name__ == "__main__":
    main()
