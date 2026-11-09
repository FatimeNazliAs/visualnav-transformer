"""Phase 15a gate checks (G15a rows 5-8; NoMaD side, numpy only; config p15a_stop.yaml):

    python -m vint_train.mapmad.closed_loop.p15a_checks repro --config <cfg> --gpus 1      # row 5: switch-off identity
    python -m vint_train.mapmad.closed_loop.p15a_checks bench --config <cfg>               # row 5: replay bench refactor
    python -m vint_train.mapmad.closed_loop.p15a_checks det --config <cfg>                 # row 8: determinism (C2)
    python -m vint_train.mapmad.closed_loop.p15a_checks fairness --config <cfg> --stages c0f c1 c2
    python -m vint_train.mapmad.closed_loop.p15a_checks contamination --config <cfg>       # row 6
    python -m vint_train.mapmad.closed_loop.p15a_checks sha --config <cfg> --tag before    # row 7: weights sha256

- repro: every run of stage `repro` on the listed GPUs (M21b_w4_d_am, N_w4_d_am; 2 p13d episodes each, the ones 14b-2
  drove on that GPU) must be byte-identical to the 14b-2 run (log + dets files, evidence arrays) and must have run on
  that GPU.
- bench: the replay bench's F1-med output (mapmad/scripts/p14b_replay.py with this commit's mark_projection.med_cells)
  on the runs in <out_dir>/checks/bench_replay must equal 14b-2's replay_yoloe_ft npz arrays byte for byte.
- det: det_a / det_b (VLM cache off) / det_c (cache on): log + dets files identical, evidence arrays equal.
- fairness: every planned run of the stages present (no crash record), on the frozen practice fingerprint, with the
  arm's checkpoint sha256 and switches in its log header; VLM arms: the check's variant = VLM_PICK.json.
- contamination: every log below <out_dir> (runs/, checks/) and every R1 replay file belongs to a practice episode
  (p13d / p14d); no exam set (hm3d, examb) and no HSSD episode is defined in the config; 15c states come only from
  14b-3's practice runs (v3diag/states.json).
- sha: sha256 of v2.1b, official NoMaD, v3, the FT detector and the Qwen3-VL weight files (sha file written by the
  chain, checks/qwen_sha256.txt) -> checks/sha256_<tag>.json; with --tag after, equal to "before".
Results go to <out_dir>/checks/checks.json + checks.md; a failing check exits 3.
"""

import argparse
import filecmp
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from mapmad_sim.arm_table import ArmTable, file_sha256
from mapmad_sim.episodes import load_episodes
from mapmad_sim.run_layout import RunLayout, parse_run_id, run_id, write_text_atomic
from mapmad_sim.run_plan_p15a import C0_REUSE, P15aPlan
from mapmad_sim.run_plan_p14b3 import run_gpus
from mapmad_sim.stop_evidence import load as load_evidence

STOP_EXIT = 3
SUMMARY_KEYS = ("repro", "bench", "det", "contamination", "fairness", "sha256_before", "sha256_after")


def merge(layout: RunLayout, key: str, value: Dict[str, Any]) -> None:
    f = layout.base / "checks" / "checks.json"
    doc = json.loads(f.read_text()) if f.exists() else {}
    doc[key] = value
    write_text_atomic(f, json.dumps(doc, indent=1) + "\n")
    lines = ["# Phase 15a checks (gate rows 5-8)", ""]
    for k in SUMMARY_KEYS:
        if k in doc:
            lines.append(f"- **{k}:** {'PASS' if doc[k].get('pass') else 'FAIL'} — {doc[k].get('summary', '')}")
    write_text_atomic(layout.base / "checks" / "checks.md", "\n".join(lines) + "\n")


def finish(layout: RunLayout, key: str, value: Dict[str, Any]) -> None:
    merge(layout, key, value)
    print(f"{key}: {'PASS' if value['pass'] else 'FAIL'} — {value['summary']}", flush=True)
    if not value["pass"]:
        raise SystemExit(STOP_EXIT)


def differing(a: Path, b: Path, rid: str, arm: str) -> List[str]:
    """What differs between two run roots for one run: log / dets files (bytes), evidence arrays (values)."""
    bad = []
    for kind in ("logs", "dets"):
        fa, fb = a / kind / arm / f"{rid}.jsonl", b / kind / arm / f"{rid}.jsonl"
        if not (fa.exists() and fb.exists() and filecmp.cmp(fa, fb, shallow=False)):
            bad.append(kind)
    ea, eb = a / "evidence" / arm / f"{rid}.npz", b / "evidence" / arm / f"{rid}.npz"
    if ea.exists() or eb.exists():
        if not (ea.exists() and eb.exists()):
            bad.append("evidence missing")
        else:
            x, y = load_evidence(ea), load_evidence(eb)
            if sorted(x) != sorted(y) or any(not np.array_equal(x[k], y[k]) for k in x):
                bad.append("evidence")
    return bad


def cmd_repro(args) -> None:
    lay = RunLayout.load(args.config)
    plan = P15aPlan.from_cfg(lay)
    ok_n, bad = 0, []
    for c in plan.calls("repro"):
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
                if d:
                    bad.append(f"{arm}/{rid}: {d}")
                else:
                    ok_n += 1
    need = 4 * len(args.gpus)
    ok = not bad and ok_n >= need
    finish(lay, "repro", {"identical": ok_n, "needed": need, "differ": bad, "gpus": args.gpus, "pass": ok,
                          "summary": f"{ok_n}/{need} P* runs (M21b, N; every new switch off) byte-identical to the 14b-2 "
                                     f"'both' runs on the GPU that drove them (GPUs {args.gpus}; log + dets + evidence)"
                                     + ("" if ok else f"; FAIL {bad[:4]}")})


def cmd_bench(args) -> None:
    lay = RunLayout.load(args.config)
    new_root = lay.base / "checks" / "bench_replay"
    ref_root = lay.outputs / "p14b2_recog" / "replay_yoloe_ft" / "baseline"
    n, bad = 0, []
    for f in sorted(new_root.rglob("*.npz")):
        rel = f.relative_to(new_root)
        ref = ref_root / rel
        n += 1
        if not ref.exists():
            bad.append(f"{rel}: no 14b-2 file")
            continue
        with np.load(f) as x, np.load(ref) as y:
            if sorted(x.files) != sorted(y.files):
                bad.append(f"{rel}: keys differ")
            elif any(not np.array_equal(x[k], y[k]) for k in x.files):
                bad.append(f"{rel}: arrays differ ({[k for k in x.files if not np.array_equal(x[k], y[k])][:4]})")
            elif rel.parts[0] != "evidence" and not any("med_d0.5" in k for k in x.files):
                bad.append(f"{rel}: no F1-med arrays")  # the projection file of a run (evidence files: arrays only)
    ok = n >= 2 and not bad
    finish(lay, "bench", {"runs": n, "differ": bad, "pass": ok,
                          "summary": f"replay bench (p14b_replay.py, FT detector) re-run with the shared med_cells on {n} "
                                     "14a runs: every array (base + F1-med 0.5 cells, true rows) equal to 14b-2's "
                                     "replay_yoloe_ft files" + ("" if ok else f"; FAIL {bad[:4]}")})


def cmd_det(args) -> None:
    lay = RunLayout.load(args.config)
    calls = P15aPlan.from_cfg(lay).calls("det")
    roots = [lay.base / c.subdir for c in calls]
    n, bad = 0, []
    for arm in calls[0].arms:
        for e in calls[0].episodes:
            rid = run_id(e, 0)
            for other in roots[1:]:
                n += 1
                d = differing(roots[0], other, rid, arm)
                if d:
                    bad.append(f"{other.name}: {d}")
    asked = 0
    for c in calls:
        for arm in c.arms:
            for e in c.episodes:
                log = (lay.base / c.subdir / "logs" / arm / f"{run_id(e, 0)}.jsonl")
                if log.exists():
                    res = json.loads(log.read_text().splitlines()[-1])
                    asked += len(res.get("vlm_asks") or [])
    ok = n == 2 and not bad and asked > 0
    finish(lay, "det", {"pairs": n, "differ": bad, "asks": asked, "pass": ok,
                        "summary": f"one p13d episode with the VLM check, 3 runs on one GPU (cache off, off, on; {asked} "
                                   "asks in all): log + dets + evidence identical" + ("" if ok else f"; FAIL {bad}")})


def cmd_fairness(args) -> None:
    lay = RunLayout.load(args.config)
    plan = P15aPlan.from_cfg(lay)
    table = ArmTable.from_layout(lay)
    pick = json.loads((lay.base / "VLM_PICK.json").read_text())["variant"] if (lay.base / "VLM_PICK.json").exists() else None
    fps: Dict[str, str] = {}
    problems: List[str] = []
    planned = present = 0
    for stage in args.stages:
        for c in plan.calls(stage):
            if c.set not in fps:
                fps[c.set] = load_episodes(plan.set_file(c.set))[1]
            root = lay.base / c.subdir
            ids = list(c.episodes) if c.episodes else plan.episode_ids(c.set)
            for arm in c.arms:
                a = table.arm(arm)
                sha = table.checkpoint(a.checkpoint).sha256 if a.checkpoint else None
                for e in ids:
                    planned += 1
                    rid = run_id(e, 0)
                    summ, log = root / "summaries" / arm / f"{rid}.json", root / "logs" / arm / f"{rid}.jsonl"
                    if not summ.exists():
                        problems.append(f"{arm} {rid}: " + ("crashed" if (root / "summaries" / arm /
                                                                          f"{rid}.crash.json").exists() else "missing"))
                        continue
                    lines = log.read_text().splitlines()
                    head, res = json.loads(lines[0]), json.loads(lines[-1])
                    if head["episodes_fingerprint"] != fps[c.set]:
                        problems.append(f"{arm} {rid}: fingerprint {head['episodes_fingerprint'][:12]}")
                    if sha is not None and head.get("weights_sha256") != sha:
                        problems.append(f"{arm} {rid}: weights sha256")
                    if head.get("switches", {}) != a.switches:
                        problems.append(f"{arm} {rid}: switches {head.get('switches')}")
                    if head.get("recogniser") != "picked":
                        problems.append(f"{arm} {rid}: recogniser {head.get('recogniser')}")
                    if a.stop_check != "none" and "vlm_stop" not in res:
                        problems.append(f"{arm} {rid}: no VLM result")
                    if a.stop_check == "vlm" and any(q.get("variant") not in (None, pick) for q in res.get("vlm_asks") or []):
                        problems.append(f"{arm} {rid}: VLM variant differs from the pick {pick}")
                    present += 1
    ok = not problems and planned > 0
    finish(lay, args.key or "fairness", {
        "planned": planned, "present": present, "problems": problems, "vlm_pick": pick, "pass": ok,
        "summary": f"{present}/{planned} planned runs ({', '.join(args.stages)}) complete on the frozen practice "
                   "fingerprints (" + ", ".join(f"{s} {f[:8]}…" for s, f in fps.items()) + "), checkpoint sha256, "
                   f"switches and recogniser matched; VLM variant {pick}"
                   + ("" if ok else f"; problems: {problems[:5]} (+{max(len(problems) - 5, 0)})")})


def cmd_contamination(args) -> None:
    lay = RunLayout.load(args.config)
    plan = P15aPlan.from_cfg(lay)
    prac = set(plan.all_ids("p13d")) | set(plan.all_ids("p14d"))
    sets = lay.cfg.get("sets") or {}
    defined_exam = [k for k in ("hm3d", "examb", "hssd", "video", "dev") if sets.get(k)]
    bad: List[str] = []
    n = 0
    for sub in ("runs", "checks"):
        for f in sorted((lay.base / sub).rglob("logs/*/*.jsonl")):
            n += 1
            e = parse_run_id(f.name[:-len(".jsonl")])[0]
            if e not in prac:
                bad.append(str(f.relative_to(lay.base)))
    for f in sorted((lay.base / "vlm" / "replay").rglob("*.json")):
        n += 1
        if parse_run_id(f.name[:-len(".json")])[0] not in prac:
            bad.append(str(f.relative_to(lay.base)))
    st = lay.base / "v3diag" / "states.json"
    v3_src = None
    if st.exists():
        doc = json.loads(st.read_text())
        v3_src = doc.get("runs_root")
        for s in doc["states"]:
            n += 1
            if parse_run_id(s["run"])[0] not in prac:
                bad.append(f"v3diag state {s['run']}")
        if not str(v3_src).endswith("p14b3_v3/runs/practice"):
            bad.append(f"v3diag source {v3_src}")
    ok = not bad and not defined_exam
    finish(lay, "contamination", {"checked": n, "outside_practice": bad, "exam_sets_defined": defined_exam,
                                  "v3diag_source": v3_src, "pass": ok,
                                  "summary": f"{n} run logs / replay files / 15c states, all on practice episodes "
                                             "(p13d ∪ p14d); no HM3D exam, exam B or HSSD set in the config"
                                             + ("" if ok else f"; FAIL {bad[:4]} {defined_exam}")})


def cmd_sha(args) -> None:
    lay = RunLayout.load(args.config)
    table = ArmTable.from_layout(lay)
    got: Dict[str, Any] = {}
    for key in ("v21b", "official", "v3"):
        ck = table.checkpoint(key)
        got[key] = {"path": str(ck.path), "sha256": file_sha256(ck.path), "frozen": ck.sha256}
    ft = lay.outputs / "p14b2_recog" / "train" / "ft" / "weights" / "last.pt"
    got["yoloe_ft"] = {"path": str(ft), "sha256": file_sha256(ft),
                       "frozen": "93c66d287b1ae11c351364045c640eaf9d92c5432f15d825ccfc5b6850e04fd3"}
    qf = lay.base / "checks" / "qwen_sha256.txt"
    got["qwen3vl"] = {"files": qf.read_text().split("\n") if qf.exists() else None}
    bad = [k for k, v in got.items() if "frozen" in v and v["sha256"] != v["frozen"]]
    if got["qwen3vl"]["files"] is None:
        bad.append("qwen3vl: no sha file")
    if args.tag == "after":
        before = json.loads((lay.base / "checks" / "sha256_before.json").read_text())
        bad += [k for k in got if before.get(k) != got[k]]
    write_text_atomic(lay.base / "checks" / f"sha256_{args.tag}.json", json.dumps(got, indent=1) + "\n")
    q = [ln for ln in (got["qwen3vl"]["files"] or []) if ln.strip()]
    finish(lay, f"sha256_{args.tag}", {"bad": bad, "pass": not bad,
                                       "summary": f"v2.1b {got['v21b']['sha256'][:8]}…, official {got['official']['sha256'][:8]}…, "
                                                  f"v3 {got['v3']['sha256'][:8]}…, FT {got['yoloe_ft']['sha256'][:8]}…, "
                                                  f"Qwen3-VL {len(q)} weight files hashed"
                                                  + (" (= before)" if args.tag == "after" else "")
                                                  + ("" if not bad else f"; MISMATCH {bad}")})


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("repro", "bench", "det", "fairness", "contamination", "sha"):
        s = sub.add_parser(name)
        s.add_argument("--config", type=Path, required=True)
        if name == "repro":
            s.add_argument("--gpus", type=int, nargs="+", required=True)
        if name == "fairness":
            s.add_argument("--stages", nargs="+", required=True)
            s.add_argument("--key")
        if name == "sha":
            s.add_argument("--tag", choices=("before", "after"), required=True)
    args = p.parse_args(argv)
    {"repro": cmd_repro, "bench": cmd_bench, "det": cmd_det, "fairness": cmd_fairness,
     "contamination": cmd_contamination, "sha": cmd_sha}[args.cmd](args)


if __name__ == "__main__":
    main()
