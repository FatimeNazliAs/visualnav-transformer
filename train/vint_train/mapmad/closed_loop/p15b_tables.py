"""Phase 15b tables (NoMaD side, numpy only; rules p15b_rules.md; config p15b_care.yaml):

    python -m vint_train.mapmad.closed_loop.p15b_tables cells --config <p15b_care.yaml>   # cells.md, symptoms.md,
                                                                                            # video_pick.json (S1 + T)
    python -m vint_train.mapmad.closed_loop.p15b_tables gate --config ...                 # draft G15b
    python -m vint_train.mapmad.closed_loop.p15b_tables hssd --config <p15b_hssd.yaml>    # H1-H3 status (+ smoke drive)

Scoring = Phase 15a's (p15a_tables.run_row: P*'s stop = today's rule at tau 0.45, key rule["0.45"]; correct stop = the
stop step in the success zone; STOP precision pooled). Cells: C0 = P* (network arms p14b2_recog/runs/detam; F =
p15a_stop/runs/c0, reference only), E1 = P* + CARE (network arms runs/e1_care; F is not run: its planner drives).
Keep rule (binding): half B, mean over M21b, M21bh, N of the correct-stop rate >= +0.02 AND pooled STOP precision over
those arms not lower (point estimate). Paired by episode, home-clustered bootstrap 10,000 draws (seed 15504), 95 % CIs;
no Holm. Pre-set readings reported with no decision attached: oracle success change and collisions per 100 steps change
(same mean over the network arms, same bootstrap). Map effect M21b - M21bh (correct stops, oracle; half B and all) per
cell. Symptoms (p15b_symptoms.py) per cell x arm on all 219 episodes.
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from mapmad_sim.run_layout import RunLayout, parse_run_id, write_text_atomic
from vint_train.mapmad.closed_loop import p14b_bench as pb
from vint_train.mapmad.closed_loop.exam_stats import paired
from vint_train.mapmad.closed_loop.p14_stopbench import practice, practice_episodes
from vint_train.mapmad.closed_loop.p15a_tables import (by_ep, counts, fmt, map_effect, per_category, pooled_precision,
                                                       run_row, sg, summary)
from vint_train.mapmad.closed_loop.p15b_symptoms import aggregate, run_symptoms

NET = ("M21b_w4_d_am", "M21bh_w4_d_am", "N_w4_d_am")
F = "F_d"
ARMS = NET + (F,)
SHORT = {"M21b_w4_d_am": "M21b", "M21bh_w4_d_am": "M21bh", "N_w4_d_am": "N", "F_d": "F"}
CELL_NAME = {"c0": "C0 = P*", "e1": "E1 = P* + CARE"}
C0_NET = "p14b2_recog/runs/detam"
E1_SUBDIR = "runs/e1_care"


def boot(cfg: Dict[str, Any]) -> Tuple[int, int]:
    b = cfg["p15b"]["bootstrap"]
    return int(b["draws"]), int(b["seed"])


def sources(lay: RunLayout, cell: str) -> Dict[str, Tuple[Path, str]]:
    """base arm -> (run root, arm folder); E1 has no F (C0's F is the reference)."""
    if cell == "c0":
        out = {a: (lay.outputs / C0_NET, a) for a in NET}
        out[F] = (lay.outputs / lay.cfg["p15b"]["c0_f"], F)
        return out
    return {a: (lay.base / E1_SUBDIR, a + "_care") for a in NET}


def _job(job) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    arm, log_file, insts = job
    from mapmad_bridge import steplog

    return arm, run_row(Path(log_file), insts), run_symptoms(steplog.read(Path(log_file)), insts)


def load_cell(lay: RunLayout, cell: str, eps: Dict[str, Dict[str, Any]], workers: int):
    """(base arm -> score rows, base arm -> symptom rows) of a cell (seed index 0, practice episodes only)."""
    jobs = []
    for a, (root, folder) in sources(lay, cell).items():
        for f in sorted((root / "logs" / folder).glob("*.jsonl")):
            e, k = parse_run_id(f.name[:-len(".jsonl")])
            if e in eps and k == 0:
                jobs.append((a, str(f), eps[e]["target"]["instances"]))
    rows: Dict[str, List[Dict[str, Any]]] = {a: [] for a in sources(lay, cell)}
    sym: Dict[str, List[Dict[str, Any]]] = {a: [] for a in sources(lay, cell)}
    for a, row, s in pb.imap_safe(_job, jobs, workers):
        row["coll_per_100"] = s["coll_per_100"]
        rows[a].append(row)
        sym[a].append(s)
    return rows, sym


def net_mean(cell: Dict[str, List[Dict[str, Any]]], metric: str, keep) -> Dict[str, float]:
    per = [by_ep(cell[a], metric, keep) for a in NET]
    ids = set.intersection(*[set(p) for p in per])
    return {e: float(np.mean([p[e] for p in per])) for e in ids}


def compare(new, old, home_of, keep, draws, seed, gain) -> Dict[str, Any]:
    """E1 vs C0: the keep rule (correct stops + precision) and the pre-set readings (oracle, collisions / 100 steps)."""
    out: Dict[str, Any] = {}
    both = set(net_mean(new, "success", keep)) & set(net_mean(old, "success", keep))
    kb = (lambda r: keep(r) and r["episode_id"] in both)  # noqa: E731
    for m in ("success", "oracle", "coll_per_100"):
        a, b = net_mean(new, m, kb), net_mean(old, m, kb)
        d = paired(a, b, home_of, draws, seed)
        out[m] = {"new": float(np.mean(list(a.values()))) if a else None,
                  "old": float(np.mean(list(b.values()))) if b else None,
                  "diff": d.get("diff"), "ci": d.get("home_ci"), "n": d.get("n"), "homes": d.get("homes")}
    p_new = pooled_precision([new[x] for x in NET], kb)
    p_old = pooled_precision([old[x] for x in NET], kb)
    pd_, pci = pb.precision_diff_ci(counts([new[x] for x in NET], kb), counts([old[x] for x in NET], kb), home_of, draws,
                                    seed)
    out["precision"] = {"new": p_new, "old": p_old, "diff": pd_, "ci": pci}
    s = out["success"]
    out["keep"] = bool(s["diff"] is not None and s["diff"] >= gain - 1e-12 and p_new is not None and p_old is not None
                       and p_new >= p_old - 1e-12)
    per = {}
    for arm in NET:
        ids = set(by_ep(new[arm], "success", keep)) & set(by_ep(old[arm], "success", keep))
        ka = (lambda r, ids=ids: keep(r) and r["episode_id"] in ids)  # noqa: E731
        row = {}
        for m in ("success", "oracle", "coll_per_100"):
            d = paired(by_ep(new[arm], m, ka), by_ep(old[arm], m, ka), home_of, draws, seed)
            row[m] = {"diff": d.get("diff"), "ci": d.get("home_ci")}
        pr = pb.precision_diff_ci(counts([new[arm]], ka), counts([old[arm]], ka), home_of, draws, seed)
        row["precision"] = {"new": pooled_precision([new[arm]], ka), "old": pooled_precision([old[arm]], ka),
                            "diff": pr[0], "ci": pr[1]}
        per[arm] = row
    out["per_arm"] = per
    return out


def setup(args):
    lay = RunLayout.load(args.config)
    eps = practice_episodes(lay)
    half = practice(lay)["episode_half"]
    home_of = {e: x["home"] for e, x in eps.items()}
    halves = {"B": lambda r: half.get(r["episode_id"]) == "B", "A": lambda r: half.get(r["episode_id"]) == "A",
              "all": lambda r: True}
    return lay, eps, home_of, halves


def cmd_cells(args) -> None:
    lay, eps, home_of, halves = setup(args)
    draws, seed = boot(lay.cfg)
    gain = float(lay.cfg["p15b"]["keep_gain"])
    data = {c: load_cell(lay, c, eps, args.workers) for c in ("c0", "e1")}
    rows = {c: d[0] for c, d in data.items()}
    res: Dict[str, Any] = {"cells": {}, "map_effect": {}, "category": {}}
    for c, d in rows.items():
        res["cells"][c] = {h: {a: summary(d[a], k) for a in d} for h, k in halves.items()}
        for h in res["cells"][c]:
            for a in d:
                res["cells"][c][h][a]["coll_per_100"] = float(np.mean([r["coll_per_100"] for r in d[a] if halves[h](r)]
                                                                      or [np.nan]))
        res["map_effect"][c] = {h: map_effect(d, home_of, halves[h], draws, seed) for h in ("B", "all")}
        res["category"][c] = per_category({a: d[a] for a in NET})
    res["compare"] = {h: compare(rows["e1"], rows["c0"], home_of, halves[h], draws, seed, gain) for h in ("B", "all")}
    res["keep"] = res["compare"]["B"]["keep"]
    sym = {c: {a: aggregate(d[1][a]) for a in d[1]} for c, d in data.items()}
    write_text_atomic(lay.base / "tables" / "cells.json", json.dumps(res, indent=1, default=str) + "\n")
    write_text_atomic(lay.base / "tables" / "cells.md", "\n".join(cells_md(res)) + "\n")
    write_symptoms(lay, sym, data)
    pick_videos(lay, rows, data)
    print("\n".join(cells_md(res)[:30]))


def cells_md(res: Dict[str, Any]) -> List[str]:
    b = res["compare"]["B"]
    L = ["# Phase 15b cells (practice set, seed 0; report only)", "",
         "Correct stops = P*'s stop (today's rule, tau 0.45) inside the success zone. Keep rule: half B, mean over M21b, "
         "M21bh, N, correct stops >= +0.02 AND pooled STOP precision not lower. 95 % CIs: paired by episode, "
         "home-clustered bootstrap (10,000 draws, seed 15504). Oracle and collisions / 100 steps: pre-set readings, no "
         "decision. F (frontier planner) is not run with CARE (its own planner drives): C0's F is the reference.", "",
         "## E1 = P* + CARE vs C0 = P* (mean over M21b, M21bh, N)", "",
         "| half | correct stops E1 / C0 | diff [CI] | precision E1 / C0 | diff [CI] | oracle diff [CI] | collisions / 100 "
         "steps E1 / C0 | diff [CI] | keep |", "|---|---|---|---|---|---|---|---|---|"]
    for h, d in res["compare"].items():
        s, p, o, c = d["success"], d["precision"], d["oracle"], d["coll_per_100"]
        L.append(f"| {h} | {fmt(s['new'])} / {fmt(s['old'])} | {sg(s['diff'], s['ci'])} | {fmt(p['new'])} / {fmt(p['old'])} | "
                 f"{sg(p['diff'], p['ci'])} | {sg(o['diff'], o['ci'])} | {fmt(c['new'], 2)} / {fmt(c['old'], 2)} | "
                 f"{sg(c['diff'], c['ci'])} | {('**pass**' if d['keep'] else 'no') if h == 'B' else '(B only)'} |")
    L += ["", f"Keep decision (half B): **{'E1 passes -> P* + CARE' if b['keep'] else 'E1 does not pass -> P* stays'}**.", "",
          "### Per arm (half B)", "",
          "| arm | correct stops diff [CI] | precision E1 / C0 [diff CI] | oracle diff [CI] | collisions / 100 diff [CI] |",
          "|---|---|---|---|---|"]
    for arm, r in b["per_arm"].items():
        L.append(f"| {SHORT[arm]} | {sg(r['success']['diff'], r['success']['ci'])} | {fmt(r['precision']['new'])} / "
                 f"{fmt(r['precision']['old'])} [{sg(r['precision']['diff'], r['precision']['ci'])}] | "
                 f"{sg(r['oracle']['diff'], r['oracle']['ci'])} | {sg(r['coll_per_100']['diff'], r['coll_per_100']['ci'])} |")
    L += ["", "## Map effect M21b - M21bh", "", "| cell | half | correct stops [CI] | oracle [CI] |", "|---|---|---|---|"]
    for c, d in res["map_effect"].items():
        for h, m in d.items():
            L.append(f"| {CELL_NAME[c]} | {h} | {sg(m['success']['diff'], m['success']['ci'])} | "
                     f"{sg(m['oracle']['diff'], m['oracle']['ci'])} |")
    for h in ("B", "all"):
        L += ["", f"## Arms per cell (half {h})", "",
              "| cell | arm | runs | oracle | correct stops | SPL (stop) | stops / run | STOP precision | wrong-object share "
              "| false-stop rate | collisions / 100 steps |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c, d in res["cells"].items():
            for arm, s in d[h].items():
                L.append(f"| {CELL_NAME[c]} | {SHORT[arm]}{' (reference)' if arm == F else ''} | {s.get('runs', 0)} | "
                         f"{fmt(s.get('oracle'))} | {fmt(s.get('success'))} | {fmt(s.get('rule_spl'))} | "
                         f"{fmt(s.get('stopped'), 2)} | {fmt(s.get('precision'))} | {fmt(s.get('wrong_share'))} | "
                         f"{fmt(s.get('false_stop'))} | {fmt(s.get('coll_per_100'), 2)} |")
    L += ["", "## Correct stops per category (all 219 episodes, network arms)", ""]
    for c, d in res["category"].items():
        L.append(f"- {CELL_NAME[c]}: " + "; ".join(f"{cat} ({v.get('episodes', 0)} eps): "
                                                  + ", ".join(f"{SHORT[a]} {v.get(SHORT[a], 0)}" for a in NET)
                                                  for cat, v in sorted(d.items())))
    return L


def write_symptoms(lay: RunLayout, sym: Dict[str, Dict[str, Dict[str, Any]]], data) -> None:
    per_cat: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(dict)
    for c, d in data.items():
        for a, rows in d[1].items():
            cats = defaultdict(list)
            for r in rows:
                cats[r["category"]].append(r["coll_per_100"])
            for cat, v in cats.items():
                per_cat[cat][f"{c}/{SHORT[a]}"] = float(np.mean(v))
    doc = {"cells": sym, "collisions_per_category": per_cat}
    write_text_atomic(lay.base / "tables" / "symptoms.json", json.dumps(doc, indent=1, default=str) + "\n")
    L = ["# Phase 15b symptoms (all 219 practice episodes, seed 0; definitions p15b_rules.md §5)", "",
         "Collisions: steps whose move came > 1 cm short (Habitat slides along walls, so contact is undercounted: read "
         "next to success). First collision: metres driven before it (median over runs with one). Stuck: W4 get-unstuck "
         "events. Flips: Phase 12's left/right direction changes per 100 turning steps. Revisit: share of steps in a "
         "0.25 m cell first visited >= 30 steps earlier. Efficiency: start walking distance / metres driven to the "
         "success zone (oracle-successful runs). After first sight (in view and <= 3 m): share reaching the zone, median "
         "steps to it, share of steps driving away (walking distance up > 0.02 m).", "",
         "| cell | arm | runs | coll / 100 steps | runs with a collision | first collision (m, median) | W4 / run | "
         "stuck runs | flips / 100 | revisit | efficiency (n) | sighted runs | reach after sight | steps to zone | "
         "away share |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, d in sym.items():
        for a, s in d.items():
            L.append(f"| {CELL_NAME[c]} | {SHORT[a]} | {s['runs']} | {fmt(s['coll_per_100'], 2)} | "
                     f"{fmt(s['runs_with_collision'])} | {fmt(s['first_coll_median_m'], 2)} | {fmt(s['w4_per_run'], 2)} | "
                     f"{fmt(s['stuck_share'])} | {fmt(s['flips'], 1)} | {fmt(s['revisit'])} | {fmt(s['efficiency'])} "
                     f"({s['efficiency_n']}) | {s['sight_runs']} | {fmt(s['sight_reached'])} | "
                     f"{fmt(s['sight_steps_median'], 0)} | {fmt(s['away_share'])} |")
    L += ["", "## CARE activity (E1, network steps)", "", "| arm | Safe-FOV in-place share | rotated share | mean |rotation| "
          "(deg) | obstacle points / step |", "|---|---|---|---|---|"]
    for a, s in sym.get("e1", {}).items():
        cr = s.get("care") or {}
        L.append(f"| {SHORT[a]} | {fmt(cr.get('fov_share'))} | {fmt(cr.get('rot_share'))} | {fmt(cr.get('rot_mean_deg'), 1)} | "
                 f"{fmt(cr.get('points_mean'), 1)} |")
    L += ["", "## Collisions / 100 steps per category", "", "| category | " + " | ".join(sorted(next(iter(per_cat.values()), {})))
          + " |", "|---|" + "---|" * len(next(iter(per_cat.values()), {}))]
    for cat, v in sorted(per_cat.items()):
        L.append(f"| {cat} | " + " | ".join(fmt(v[k], 2) for k in sorted(v)) + " |")
    write_text_atomic(lay.base / "tables" / "symptoms.md", "\n".join(L) + "\n")


def pick_videos(lay: RunLayout, rows, data) -> None:
    """3 episodes with the largest collision change and 3 with the largest correct-stop change (E1 - C0, mean over the
    network arms; |change|, ties broken by a draw with video_seed), distinct episodes, collision ones first."""
    rng = np.random.default_rng(int(lay.cfg["p15b"]["video_seed"]))
    keep_all = (lambda r: True)  # noqa: E731
    out: List[Dict[str, Any]] = []
    for m, n in (("coll_per_100", 3), ("success", 3)):
        a, b = net_mean(rows["e1"], m, keep_all), net_mean(rows["c0"], m, keep_all)
        ids = sorted(set(a) & set(b))
        tie = rng.random(len(ids))
        order = sorted(range(len(ids)), key=lambda i: (-abs(a[ids[i]] - b[ids[i]]), tie[i]))
        for i in order:
            if len([x for x in out if x["why"] == m]) >= n:
                break
            if ids[i] in {x["episode_id"] for x in out}:
                continue
            out.append({"episode_id": ids[i], "why": m, "e1": a[ids[i]], "c0": b[ids[i]], "change": a[ids[i]] - b[ids[i]]})
    write_text_atomic(lay.base / "tables" / "video_pick.json", json.dumps(out, indent=1) + "\n")


def cmd_gate(args) -> None:
    lay, _, _, _ = setup(args)
    base = lay.base
    res = json.loads((base / "tables" / "cells.json").read_text())
    chk = json.loads((base / "checks" / "checks.json").read_text())
    hs = base / "hssd" / "status.json"
    hssd = json.loads(hs.read_text()) if hs.exists() else {"summary": "HSSD steps not finished"}
    b = res["compare"]["B"]
    s, p, o, c = b["success"], b["precision"], b["oracle"], b["coll_per_100"]
    me = "; ".join(f"{CELL_NAME[k]}: correct stops {sg(m['B']['success']['diff'], m['B']['success']['ci'])} (B), "
                   f"{sg(m['all']['success']['diff'], m['all']['success']['ci'])} (all)" for k, m in res["map_effect"].items())
    must = {k: chk.get(k, {}) for k in ("ledger", "repro", "contamination", "fairness", "sha256_before", "sha256_after", "det")}

    def verdict(*keys: str) -> str:
        ok = all(must[k].get("pass") for k in keys)
        return "**PASS**" if ok else "**FAIL** (" + ", ".join(k for k in keys if not must[k].get("pass")) + ")"
    L = ["# G15b (draft from the chain's tables and checks)", "",
         "| # | Check | Pass rule | Verdict |", "|---|---|---|---|",
         f"| 1 | E1 vs C0 (half B, mean M21b, M21bh, N) | reported | correct stops {fmt(s['new'])} vs {fmt(s['old'])}: "
         f"{sg(s['diff'], s['ci'])}; precision {fmt(p['new'])} vs {fmt(p['old'])}: {sg(p['diff'], p['ci'])}; keep "
         f"**{'pass' if b['keep'] else 'no'}**; oracle {sg(o['diff'], o['ci'])}; collisions / 100 steps {fmt(c['new'], 2)} vs "
         f"{fmt(c['old'], 2)}: {sg(c['diff'], c['ci'])} |",
         f"| 2 | Symptoms C0 vs E1; map effect; per arm / category | reported | tables/symptoms.md, tables/cells.md; map "
         f"effect {me} |",
         f"| 3 | HSSD | reported | {hssd.get('summary')} |",
         f"| 4 | Ledger + GPU policy | must pass | {verdict('ledger')} — {must['ledger'].get('summary', '')} |",
         f"| 5 | Switch-off identity (CARE off = P*) | must pass | {verdict('repro')} — {must['repro'].get('summary', '')} |",
         f"| 6 | No contamination | must pass | {verdict('contamination')} — {must['contamination'].get('summary', '')} |",
         f"| 7 | Fairness + weights sha256 | must pass | {verdict('fairness', 'sha256_before', 'sha256_after')} — "
         f"{must['fairness'].get('summary', '')}; {must['sha256_after'].get('summary', '')} |",
         f"| 8 | Determinism (E1 episode twice, same GPU) | must pass | {verdict('det')} — {must['det'].get('summary', '')} |"]
    passed = all(v.get("pass") for v in must.values())
    L += ["", f"Rows 4-8: {'ALL PASS -> self-close' if passed else 'NOT all pass'}. Keep: "
          f"{'P* + CARE' if b['keep'] else 'P* stays'}."]
    write_text_atomic(base / "G15b_table_draft.md", "\n".join(L) + "\n")
    write_text_atomic(base / "tables" / "gate.json", json.dumps({"must_pass": passed, "keep": b["keep"]}, indent=1) + "\n")
    print("\n".join(L))


def cmd_hssd(args) -> None:
    """HSSD status (gate row 3): access / download, pools, frozen exam + dev sets, domain shift, the 20-episode smoke
    drive of M21b + P* on the dev set (correct stops, oracle, crashes) -> hssd/status.json + hssd/smoke.md."""
    from mapmad_sim.episodes import load_episodes
    from mapmad_sim.exam_guard import guard

    lay = RunLayout.load(args.config)
    hs = lay.base / "hssd"
    out: Dict[str, Any] = {"pools": {"exam": len(guard()["exam_pool"]), "dev": len(guard()["dev_pool"])}}
    for pool in ("exam", "dev"):
        f = hs / pool / "episodes.json"
        if f.exists():
            doc = json.loads(f.read_text())
            out[pool] = {"episodes": len(doc["episodes"]), "fingerprint": doc["fingerprint"], "report": doc["report"],
                         "read_only": not os.access(f, os.W_OK)}
    ds = hs / "domain_shift.json"
    if ds.exists():
        d = json.loads(ds.read_text())
        out["domain_shift"] = {"frames": d["frames"], "all": d["by_category"].get("all")}
    smoke = hs / "h3" / "smoke"
    arm = lay.cfg["hssd"]["h3"]["smoke_arm"]
    if (smoke / "logs" / arm).exists() and (hs / "dev" / "episodes.json").exists():
        eps = {e["episode_id"]: e for e in load_episodes(hs / "dev" / "episodes.json")[0]}
        rows = [run_row(f, eps[parse_run_id(f.name[:-6])[0]]["target"]["instances"])
                for f in sorted((smoke / "logs" / arm).glob("*.jsonl"))]
        crashes = len(list((smoke / "summaries" / arm).glob("*.crash.json")))
        out["smoke"] = {"runs": len(rows), "crashes": crashes, "correct_stops": float(np.mean([r["success"] for r in rows])) if rows else None,
                        "oracle": float(np.mean([r["oracle"] for r in rows])) if rows else None,
                        "precision": pooled_precision([rows], lambda r: True)}
    ex, dv, sm = out.get("exam"), out.get("dev"), out.get("smoke")
    a = (out.get("domain_shift") or {}).get("all") or {}
    out["summary"] = ("HSSD public (gated: false), downloaded anonymously @ 4369cb98; pools exam = val "
                      f"{out['pools']['exam']} scenes, dev = train {out['pools']['dev']}; "
                      + (f"exam set frozen {ex['episodes']} eps (fp {ex['fingerprint'][:12]}…, read-only {ex['read_only']}); "
                         if ex else "exam set NOT frozen; ")
                      + (f"dev set {dv['episodes']} eps; " if dv else "dev set missing; ")
                      + (f"domain shift FT AP50 {fmt(a.get('ap50'))} / precision {fmt(a.get('precision'))} / recall "
                         f"{fmt(a.get('recall'))} / FA per free {fmt(a.get('fa_per_free'))} (14b-2: 0.735 / 0.489 / 0.774 / 0.154); "
                         if a else "domain shift not measured; ")
                      + (f"smoke drive M21b + P* {sm['runs']} runs, {sm['crashes']} crashes, correct stops "
                         f"{fmt(sm['correct_stops'])}, oracle {fmt(sm['oracle'])}" if sm else "smoke drive not run"))
    write_text_atomic(hs / "status.json", json.dumps(out, indent=1, default=str) + "\n")
    print(out["summary"])


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("cells", "gate", "hssd"):
        s = sub.add_parser(name)
        s.add_argument("--config", type=Path, required=True)
        s.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    {"cells": cmd_cells, "gate": cmd_gate, "hssd": cmd_hssd}[args.cmd](args)


if __name__ == "__main__":
    main()
