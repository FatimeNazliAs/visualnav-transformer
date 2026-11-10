"""Phase 15a tables (NoMaD side, numpy only; rules p15a_rules.md; config p15a_stop.yaml):

    python -m vint_train.mapmad.closed_loop.p15a_tables frames --config <p15a_stop.yaml>   # 15-0: frames at the stops
    python -m vint_train.mapmad.closed_loop.p15a_tables pick --config ...                  # R1: V1 / V3 on half A
    python -m vint_train.mapmad.closed_loop.p15a_tables cells --config ... --cells c1 c2   # keep rule, map effect, ...
    python -m vint_train.mapmad.closed_loop.p15a_tables gate --config ...                  # draft G15a

Scoring (p12_score.score_log, the P* key): a run's stop = today's rule at tau 0.45 (`rule["0.45"]`), or, for a run with
the VLM check, the check's stop (`vlm`, judged the same way). Correct stop = the stop step lies in the success zone
(walking distance <= 0.2 m to a usable view point). STOP precision = correct stops / stops, pooled over the runs.
Cells: C0 = P* (network arms p14b2_recog/runs/detam, F runs/c0), C1 = + F1-med, C2 = + VLM check, C3 = both.
Keep rule (each of C1, C2 vs C0; C3 vs the better of C1 / C2): half B, mean over M21b, M21bh, N of the correct-stop
rate >= +0.02 AND pooled STOP precision over those arms not lower (point estimate). Paired by episode, home-clustered
bootstrap (10,000 draws, seed 15401), 95 % CIs; no Holm (practice set, report only).
Also per cell: per arm and F; map effect M21b - M21bh (correct stops, oracle; half B and all); oracle, SPL (rule),
wrong-object stops, false-stop rate (share of runs whose stop is not a correct stop), VLM: calls / run, latency, how
the stops came about (yes / unasked), accuracy vs truth when asked (14a Decision 10: map and picture), false rejects
(a "no" while the robot stood in the success zone = a correct stop thrown away; and a "no" on a cell whose truth says
the target is there), approach timeouts; per category.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mapmad_sim.run_layout import RunLayout, parse_run_id, write_text_atomic
from vint_train.mapmad.closed_loop import p14b_bench as pb
from vint_train.mapmad.closed_loop.exam_stats import paired
from vint_train.mapmad.closed_loop.p14_stopbench import practice, practice_episodes

TAU = 0.45
NET = ("M21b_w4_d_am", "M21bh_w4_d_am", "N_w4_d_am")
F = "F_d"
BASE_ARMS = NET + (F,)
SUFFIX = {"c0": "", "c1": "_f1", "c2": "_vlm", "c3": "_f1vlm"}
CELL_NAME = {"c0": "C0 = P*", "c1": "C1 = P* + F1-med", "c2": "C2 = P* + VLM check", "c3": "C3 = P* + F1-med + VLM"}
SHORT = {"M21b_w4_d_am": "M21b", "M21bh_w4_d_am": "M21bh", "N_w4_d_am": "N", "F_d": "F"}
C0_NET = "p14b2_recog/runs/detam"  # below <outputs>
CELL_SUBDIR = {"c0": "runs/c0", "c1": "runs/c1_f1med", "c2": "runs/c2_vlm", "c3": "runs/c3_both"}
METRICS = ("oracle", "success", "spl", "rule_spl", "stopped", "wrong", "false_stop", "collisions", "vlm_calls",
           "vlm_steps", "amark_trigger")


def fmt(x: Optional[float], p: int = 3) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{p}f}"


def sg(x: Optional[float], ci: Optional[Sequence[float]] = None) -> str:
    if x is None:
        return "-"
    return f"{x:+.3f}" + (f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "")


def boot(cfg: Dict[str, Any]) -> Tuple[int, int]:
    b = cfg["p15a"]["bootstrap"]
    return int(b["draws"]), int(b["seed"])


# --- one run ----------------------------------------------------------------------------------------------------------
def stop_of(score: Dict[str, Any]) -> Dict[str, Any]:
    """The run's stop: the VLM check's when the run has one, else today's rule at tau 0.45 (P*)."""
    return score["vlm"] if "vlm" in score else score["rule"][f"{TAU:.2f}"]


def run_row(log_file: Path, instances: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """One run's metrics (module docstring)."""
    from mapmad_bridge import steplog
    from vint_train.mapmad.closed_loop.p12_score import score_log

    log = steplog.read(log_file)
    s = score_log([dict(log[0], instances=instances)] + log[1:], taus=(TAU,))
    r = stop_of(s)
    res = log[-1]
    ev = res.get("amark_events") or {}
    asks = [dict(a) for a in res.get("vlm_asks") or []]
    tf = log_file.parents[2] / "vlm_timing" / log_file.parent.name / f"{log_file.name[:-len('.jsonl')]}.json"
    if tf.exists():  # latency and cache use of each ask (kept out of the log)
        for a, tm in zip(asks, json.loads(tf.read_text())):
            a.update({k: tm.get(k) for k in ("ms", "model_ms", "cached")})
    steps = steplog.steps(log)
    vp = [log[0]["start_vp_geodesic_m"]] + [x["vp_geodesic_m"] for x in steps]
    inzone = [v is not None and v <= float(log[0].get("success_m", 0.2)) for v in vp]
    rejects_in_zone = sum(1 for a in asks if (a["answer"] == "no" or (a["answer"] == "unsure" and a.get("ask", 1) >= 2))
                          and 0 <= a["step"] < len(inzone) and inzone[a["step"]])
    stopped = bool(r["stopped"])
    return {"episode_id": log[0]["episode_id"], "home": str(log[0]["home"]), "category": str(log[0]["category"]),
            "oracle": float(s["oracle_success"]), "spl": float(s["oracle_spl"]), "success": float(r["success"]),
            "rule_spl": float(r["spl"]), "stopped": float(stopped), "wrong": float(bool(r.get("wrong_object"))),
            "false_stop": float(stopped and not r["success"]), "collisions": float(s["collisions"]),
            "amark_trigger": float(ev.get("trigger", 0)), "amark_timeout": float(ev.get("timeout", 0)),
            "how": r.get("how"), "vlm": "vlm" in s, "vlm_calls": float(sum(1 for a in asks if a.get("called")
                                                                            and not a.get("cached"))),
            "vlm_asks": float(len(asks)), "vlm_steps": float(res.get("vlm_steps", 0) or 0),
            "asks": [{k: a.get(k) for k in ("step", "why", "answer", "truth", "ms", "model_ms", "called", "cached",
                                            "ask")} for a in asks],
            "rejects_in_zone": float(rejects_in_zone), "counts": res.get("vlm_counts") or {}}


def _job(job) -> Tuple[str, Dict[str, Any]]:
    key, log_file, insts = job
    return key, run_row(Path(log_file), insts)


def cell_sources(lay: RunLayout, cell: str) -> Dict[str, Tuple[Path, str]]:
    """base arm -> (run root, arm folder) of a cell."""
    out = {}
    for a in BASE_ARMS:
        if cell == "c0":
            out[a] = (lay.outputs / C0_NET, a) if a in NET else (lay.base / CELL_SUBDIR["c0"], a)
        else:
            out[a] = (lay.base / CELL_SUBDIR[cell], a + SUFFIX[cell])
    return out


def load_cell(lay: RunLayout, cell: str, eps: Dict[str, Dict[str, Any]], workers: int) -> Dict[str, List[Dict[str, Any]]]:
    """base arm -> run rows of the cell (seed index 0, practice episodes only)."""
    jobs = []
    for a, (root, folder) in cell_sources(lay, cell).items():
        for f in sorted((root / "logs" / folder).glob("*.jsonl")):
            e, k = parse_run_id(f.name[:-len(".jsonl")])
            if e in eps and k == 0:
                jobs.append((a, str(f), eps[e]["target"]["instances"]))
    out: Dict[str, List[Dict[str, Any]]] = {a: [] for a in BASE_ARMS}
    for a, row in pb.imap_safe(_job, jobs, workers):
        out[a].append(row)
    return out


# --- summaries and comparisons -----------------------------------------------------------------------------------------
def by_ep(rows: Sequence[Dict[str, Any]], metric: str, keep=lambda r: True) -> Dict[str, float]:
    return {r["episode_id"]: float(r[metric]) for r in rows if keep(r)}


def net_mean(cell: Dict[str, List[Dict[str, Any]]], metric: str, keep=lambda r: True) -> Dict[str, float]:
    """Per episode: mean over the network arms M21b, M21bh, N (episodes all three ran)."""
    per = [by_ep(cell[a], metric, keep) for a in NET]
    ids = set.intersection(*[set(p) for p in per]) if per else set()
    return {e: float(np.mean([p[e] for p in per])) for e in ids}


def counts(rows_list: Sequence[Sequence[Dict[str, Any]]], keep=lambda r: True) -> Dict[str, List[float]]:
    acc: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
    for rows in rows_list:
        for r in rows:
            if keep(r):
                acc[r["episode_id"]][0] += r["success"]
                acc[r["episode_id"]][1] += r["stopped"]
    return dict(acc)


def pooled_precision(rows_list: Sequence[Sequence[Dict[str, Any]]], keep=lambda r: True) -> Optional[float]:
    c = counts(rows_list, keep)
    s, n = sum(v[0] for v in c.values()), sum(v[1] for v in c.values())
    return s / n if n else None


def summary(rows: Sequence[Dict[str, Any]], keep=lambda r: True) -> Dict[str, Any]:
    sel = [r for r in rows if keep(r)]
    if not sel:
        return {"runs": 0}
    out: Dict[str, Any] = {"runs": len(sel)}
    for m in METRICS:
        out[m] = float(np.mean([r[m] for r in sel]))
    st = sum(r["stopped"] for r in sel)
    out["precision"] = sum(r["success"] for r in sel) / st if st else None
    out["wrong_share"] = sum(r["wrong"] for r in sel) / st if st else None
    hows = Counter(r["how"] for r in sel if r["stopped"] and r["vlm"])
    out["stops_how"] = dict(hows)
    out["unasked_share"] = hows.get("unasked", 0) / st if (st and any(r["vlm"] for r in sel)) else None
    return out


def compare_cells(new: Dict[str, List[Dict[str, Any]]], old: Dict[str, List[Dict[str, Any]]], home_of: Dict[str, str],
                  keep, draws: int, seed: int, gain: float) -> Dict[str, Any]:
    """The keep-rule comparison of two cells (module docstring) + per-arm differences."""
    a, b = net_mean(new, "success", keep), net_mean(old, "success", keep)
    both = set(a) & set(b)  # every number below on the episodes both cells ran (all of them in a complete cell)
    a, b = {e: a[e] for e in both}, {e: b[e] for e in both}
    keep_b = (lambda r: keep(r) and r["episode_id"] in both)  # noqa: E731
    d = paired(a, b, home_of, draws, seed)
    p_new = pooled_precision([new[x] for x in NET], keep_b)
    p_old = pooled_precision([old[x] for x in NET], keep_b)
    p_diff, p_ci = pb.precision_diff_ci(counts([new[x] for x in NET], keep_b), counts([old[x] for x in NET], keep_b),
                                        home_of, draws, seed)
    out = {"correct_new": float(np.mean(list(a.values()))) if a else None,
           "correct_old": float(np.mean(list(b.values()))) if b else None,
           "diff": d.get("diff"), "ci": d.get("home_ci"), "n": d.get("n"), "homes": d.get("homes"),
           "precision_new": p_new, "precision_old": p_old, "precision_diff": p_diff, "precision_ci": p_ci}
    out["keep"] = bool(d.get("diff") is not None and d["diff"] >= gain - 1e-12 and p_new is not None
                       and p_old is not None and p_new >= p_old - 1e-12)
    per = {}
    for arm in BASE_ARMS:
        ids = set(by_ep(new[arm], "success", keep)) & set(by_ep(old[arm], "success", keep))
        ka = (lambda r, ids=ids: keep(r) and r["episode_id"] in ids)  # noqa: E731
        pa = paired(by_ep(new[arm], "success", ka), by_ep(old[arm], "success", ka), home_of, draws, seed)
        pr = pb.precision_diff_ci(counts([new[arm]], ka), counts([old[arm]], ka), home_of, draws, seed)
        per[arm] = {"diff": pa.get("diff"), "ci": pa.get("home_ci"), "n": pa.get("n"),
                    "precision_new": pooled_precision([new[arm]], ka), "precision_old": pooled_precision([old[arm]], ka),
                    "precision_diff": pr[0], "precision_ci": pr[1]}
    out["per_arm"] = per
    return out


def map_effect(cell: Dict[str, List[Dict[str, Any]]], home_of: Dict[str, str], keep, draws: int, seed: int) -> Dict[str, Any]:
    out = {}
    for m in ("success", "oracle"):
        d = paired(by_ep(cell["M21b_w4_d_am"], m, keep), by_ep(cell["M21bh_w4_d_am"], m, keep), home_of, draws, seed)
        out[m] = {"diff": d.get("diff"), "ci": d.get("home_ci"), "n": d.get("n")}
    return out


def vlm_audit(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Answers vs truth (map / picture), false rejects, latency, how stops came about (VLM arms only)."""
    asks = [a for r in rows for a in r["asks"]]
    if not asks:
        return {"asks": 0}
    out: Dict[str, Any] = {"asks": len(asks), "answers": dict(Counter(a["answer"] for a in asks)),
                           "why": dict(Counter(a["why"] for a in asks))}
    for kind in ("map", "picture"):
        yn = [a for a in asks if a["answer"] in ("yes", "no") and (a.get("truth") or {}).get(kind) is not None]
        tbl = Counter((a["answer"], bool(a["truth"][kind])) for a in yn)
        n = len(yn)
        right = tbl[("yes", True)] + tbl[("no", False)]
        out[kind] = {"n": n, "accuracy": right / n if n else None,
                     "yes_right": tbl[("yes", True)] / max(1, tbl[("yes", True)] + tbl[("yes", False)]),
                     "targets_kept": tbl[("yes", True)] / max(1, tbl[("yes", True)] + tbl[("no", True)]),
                     "wrong_rejected": tbl[("no", False)] / max(1, tbl[("no", False)] + tbl[("yes", False)]),
                     "table": {f"{a}|{'target' if t else 'none'}": v for (a, t), v in sorted(tbl.items())},
                     "unsure_target": sum(1 for a in asks if a["answer"] == "unsure"
                                          and (a.get("truth") or {}).get(kind)),
                     "unsure_none": sum(1 for a in asks if a["answer"] == "unsure"
                                        and (a.get("truth") or {}).get(kind) is False)}
    out["false_rejects_in_zone"] = int(sum(r["rejects_in_zone"] for r in rows))
    out["false_rejects_target_there"] = sum(1 for a in asks if a["answer"] == "no" and (a.get("truth") or {}).get("map"))
    ms = [a["ms"] for a in asks if a.get("called") and not a.get("cached") and a.get("ms")]
    mms = [a["model_ms"] for a in asks if a.get("called") and not a.get("cached") and a.get("model_ms")]
    out["latency_ms"] = {"calls": len(ms), "mean": float(np.mean(ms)) if ms else None,
                         "p95": float(np.percentile(ms, 95)) if ms else None,
                         "model_mean": float(np.mean(mms)) if mms else None}
    out["calls_per_run"] = len([a for a in asks if a.get("called")]) / max(1, len(rows))
    out["approach_timeouts"] = sum(1 for a in asks if a["why"] == "timeout")
    return out


def per_category(cell: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = defaultdict(dict)
    for arm, rows in cell.items():
        c = Counter(r["category"] for r in rows if r["success"])
        n = Counter(r["category"] for r in rows)
        for cat in n:
            out[cat][SHORT[arm]] = int(c.get(cat, 0))
            out[cat]["episodes"] = int(n[cat])
    return dict(out)


# --- commands ---------------------------------------------------------------------------------------------------------
def cmd_frames(args) -> None:
    """15-0: logs hold no pictures but full poses (re-renderable). Per P* run's first rule fire (today's rule, tau
    0.45, from its stop evidence): frames that see the fired cell in the V3 buffer (the 40 frames up to the fire) and
    within the 20-step turn window after it."""
    from mapmad_sim.stop_evidence import load as load_ev
    from mapmad_sim.stop_rules import EvidenceReplay, StopSpec

    lay = RunLayout.load(args.config)
    roots = {f"14b-2 detam {a}": (lay.outputs / C0_NET, a) for a in NET}
    roots.update({f"14b-3 practice {a}": (lay.outputs / "p14b3_v3/runs/practice", a) for a in ("M3_P", "M3h_P")})
    out: Dict[str, Any] = {}
    for name, (root, arm) in roots.items():
        files = sorted((root / "evidence" / arm).glob("*.npz"))
        logs = sorted((root / "logs" / arm).glob("*.jsonl"))
        fires = buf1 = buf3 = win = 0
        for f in files:
            ev = load_ev(f)
            rep = EvidenceReplay(ev, StopSpec())
            rep.advance()
            hit = None
            for t in range(1, rep.frames):
                rep.advance()
                if not rep.ever.any():
                    continue
                fr = rep.today(TAU)
                if fr.cells.size:
                    hit = (t, int(fr.cells[0]))
                    break
            if hit is None:
                continue
            t, c = hit
            fires += 1

            def sees(k: int) -> bool:
                return bool(np.any(ev["view"][ev["view_ptr"][k]:ev["view_ptr"][k + 1]] == c))
            n_buf = sum(sees(k) for k in range(max(0, t - 39), t + 1))
            buf1 += n_buf >= 1
            buf3 += n_buf >= 3
            win += any(sees(k) for k in range(t, min(rep.frames, t + 21)))
        out[name] = {"runs": len(logs), "evidence": len(files), "fires": fires,
                     "share_ge1_frames": buf1 / fires if fires else None,
                     "share_ge3_frames": buf3 / fires if fires else None,
                     "share_seen_within_turn_window": win / fires if fires else None}
    lines = ["# 15-0 frames at the stop moments (report only)", "",
             "Step logs hold no pictures (only poses, rule values, policy outputs); the stop evidence holds full-"
             "precision poses, view cells and recogniser boxes per frame, so every frame can be **re-rendered** at its "
             "logged pose with the arm's camera (14a's Qwen check and 14b-1's replay did exactly that; the 14b-1 replay "
             "check matched the logged detections). A frame 'sees' the fired cell when the cell is in that frame's view "
             "cells.", "",
             "| runs | logs | evidence files | first rule fires | >= 1 frame sees the cell (40-frame buffer) | >= 3 frames | "
             "seen within 20 steps after the fire |", "|---|---|---|---|---|---|---|"]
    for name, d in out.items():
        lines.append(f"| {name} | {d['runs']} | {d['evidence']} | {d['fires']} | {fmt(d['share_ge1_frames'])} | "
                     f"{fmt(d['share_ge3_frames'])} | {fmt(d['share_seen_within_turn_window'])} |")
    dest = lay.base / "checks"
    write_text_atomic(dest / "frames.json", json.dumps(out, indent=1) + "\n")
    write_text_atomic(dest / "frames.md", "\n".join(lines) + "\n")
    print("\n".join(lines))


def replay_stops(lay: RunLayout, eps: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """variant -> arm -> episode -> {"success", "stopped", "how"} from vlm/replay (R1)."""
    from mapmad_bridge import steplog

    out: Dict[str, Dict[str, Dict[str, Any]]] = {"v1": defaultdict(dict), "v3": defaultdict(dict)}
    for arm in NET:
        for f in sorted((lay.base / "vlm" / "replay" / arm).glob("*.json")):
            rid = f.name[:-len(".json")]
            e = parse_run_id(rid)[0]
            d = json.loads(f.read_text())
            log = steplog.read(lay.outputs / C0_NET / "logs" / arm / f"{rid}.jsonl")
            vp = [log[0]["start_vp_geodesic_m"]] + [x["vp_geodesic_m"] for x in steplog.steps(log)]
            for v in ("v1", "v3"):
                st = d[v]["stop"]
                ok = st is not None and vp[st["step"]] is not None and vp[st["step"]] <= 0.2
                out[v][arm][e] = {"success": float(ok), "stopped": float(st is not None),
                                  "how": None if st is None else st["how"], "asks": d[v]["asks"]}
    return out


def cmd_pick(args) -> None:
    """R1: the variant with the higher half-A correct stops (mean over M21b, M21bh, N); < tie apart -> higher pooled
    precision; still tied -> V1 (cheaper). Also P*'s own half-A numbers on the same runs."""
    lay = RunLayout.load(args.config)
    eps = practice_episodes(lay)
    half = practice(lay)["episode_half"]
    rs = replay_stops(lay, eps)
    p0 = load_cell(lay, "c0", {e: x for e, x in eps.items() if half.get(e) == "A"}, args.workers)
    res: Dict[str, Any] = {}
    for v in ("v1", "v3"):
        per = {a: rs[v][a] for a in NET}
        ids = set.intersection(*[set(p) for p in per.values()]) if per else set()
        corr = float(np.mean([np.mean([per[a][e]["success"] for a in NET]) for e in ids])) if ids else None
        st = sum(per[a][e]["stopped"] for a in NET for e in ids)
        prec = sum(per[a][e]["success"] for a in NET for e in ids) / st if st else None
        asks = [k for a in NET for e in ids for k in per[a][e]["asks"]]
        res[v] = {"episodes": len(ids), "runs": len(ids) * len(NET), "correct": corr, "precision": prec, "stops": st,
                  "asks": len(asks), "answers": dict(Counter(k["answer"] for k in asks)),
                  "how": dict(Counter(per[a][e]["how"] for a in NET for e in ids if per[a][e]["stopped"]))}
    tie = float(lay.cfg["p15a"]["tie_correct"])
    v1, v3 = res["v1"], res["v3"]
    if v3["correct"] is not None and v1["correct"] is not None and v3["correct"] - v1["correct"] >= tie - 1e-12:
        pick, why = "v3", "higher half-A correct stops"
    elif v1["correct"] is not None and v3["correct"] is not None and v1["correct"] - v3["correct"] >= tie - 1e-12:
        pick, why = "v1", "higher half-A correct stops"
    elif (v3["precision"] or 0.0) > (v1["precision"] or 0.0) + 1e-12:
        pick, why = "v3", "correct stops tied (< 0.01 apart) -> higher precision"
    else:
        pick, why = "v1", "tied -> V1 (cheaper)"
    c0 = {"correct": float(np.mean(list(net_mean(p0, "success").values()))) if p0[NET[0]] else None,
          "precision": pooled_precision([p0[a] for a in NET])}
    out = {"variant": pick, "why": why, "replay": res, "p_star_half_a": c0, "tie": tie,
           "method": "replay of the 14b-2 'both' runs on half A (frames re-rendered at the logged poses)"}
    if not args.dry:
        write_text_atomic(lay.base / "VLM_PICK.json", json.dumps({"variant": pick, "why": why}, indent=1) + "\n")
    write_text_atomic(lay.base / "vlm" / "pick.json", json.dumps(out, indent=1) + "\n")
    lines = ["# R1 · VLM input variant, picked on half A by replay", "",
             f"Pick: **{pick.upper()}** ({why}).", "",
             "| variant | runs | correct stops (mean M21b, M21bh, N) | STOP precision (pooled) | stops | asks | answers | how stops came about |",
             "|---|---|---|---|---|---|---|---|",
             f"| P* (no check, same runs) | {3 * len(p0[NET[0]])} | {fmt(c0['correct'])} | {fmt(c0['precision'])} | | | | |"]
    for v in ("v1", "v3"):
        r = res[v]
        lines.append(f"| {v.upper()} | {r['runs']} | {fmt(r['correct'])} | {fmt(r['precision'])} | {r['stops']:.0f} | "
                     f"{r['asks']} | {r['answers']} | {r['how']} |")
    write_text_atomic(lay.base / "vlm" / "pick.md", "\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_cells(args) -> None:
    lay = RunLayout.load(args.config)
    eps = practice_episodes(lay)
    half = practice(lay)["episode_half"]
    home_of = {e: x["home"] for e, x in eps.items()}
    draws, seed = boot(lay.cfg)
    gain = float(lay.cfg["p15a"]["keep_gain"])
    cells = {c: load_cell(lay, c, eps, args.workers) for c in ["c0"] + list(args.cells)}
    halves = {"B": lambda r: half.get(r["episode_id"]) == "B", "A": lambda r: half.get(r["episode_id"]) == "A",
              "all": lambda r: True}
    res: Dict[str, Any] = {"cells": {}, "compare": {}, "map_effect": {}, "vlm": {}, "category": {}}
    for c, data in cells.items():
        res["cells"][c] = {h: {a: summary(data[a], k) for a in BASE_ARMS} for h, k in halves.items()}
        res["map_effect"][c] = {h: map_effect(data, home_of, halves[h], draws, seed) for h in ("B", "all")}
        res["category"][c] = per_category(data)
        if any(r["vlm"] for a in BASE_ARMS for r in data[a]):
            res["vlm"][c] = {a: vlm_audit(data[a]) for a in BASE_ARMS}
            res["vlm"][c]["all"] = vlm_audit([r for a in BASE_ARMS for r in data[a]])
    for c in args.cells:
        if c in ("c1", "c2"):
            res["compare"][f"{c}_vs_c0"] = compare_cells(cells[c], cells["c0"], home_of, halves["B"], draws, seed, gain)
    if "c3" in cells:
        better = args.better or "c1"
        res["compare"][f"c3_vs_{better}"] = compare_cells(cells["c3"], cells[better], home_of, halves["B"], draws, seed,
                                                          gain)
    write_text_atomic(lay.base / "tables" / "cells.json", json.dumps(res, indent=1, default=str) + "\n")
    write_text_atomic(lay.base / "tables" / "cells.md", "\n".join(cells_md(res)) + "\n")
    print("\n".join(cells_md(res)[:40]))


def cells_md(res: Dict[str, Any]) -> List[str]:
    L = ["# Phase 15a cells (practice set, seed 0; report only)", "",
         "Correct stops = the run's stop (P*: today's rule at tau 0.45; with the VLM check: the check's stop) lies in "
         "the success zone. Keep rule: half B, mean over M21b, M21bh, N, correct stops >= +0.02 AND pooled STOP "
         "precision not lower. 95 % CIs: paired by episode, home-clustered bootstrap (10,000 draws, seed 15401).", "",
         "## Keep rule (half B)", "",
         "| comparison | correct stops new / old | difference [CI] | STOP precision new / old | difference [CI] | keep |",
         "|---|---|---|---|---|---|"]
    for name, d in res["compare"].items():
        L.append(f"| {name.replace('_', ' ')} | {fmt(d['correct_new'])} / {fmt(d['correct_old'])} | {sg(d['diff'], d['ci'])} | "
                 f"{fmt(d['precision_new'])} / {fmt(d['precision_old'])} | {sg(d['precision_diff'], d['precision_ci'])} | "
                 f"{'**pass**' if d['keep'] else 'no'} |")
    L += ["", "### Per arm (half B; F is reported, not in the keep rule)", "",
          "| comparison | arm | correct stops difference [CI] | precision new / old | precision difference [CI] |",
          "|---|---|---|---|---|"]
    for name, d in res["compare"].items():
        for arm, p in d["per_arm"].items():
            L.append(f"| {name.replace('_', ' ')} | {SHORT[arm]} | {sg(p['diff'], p['ci'])} | {fmt(p['precision_new'])} / "
                     f"{fmt(p['precision_old'])} | {sg(p['precision_diff'], p['precision_ci'])} |")
    L += ["", "## Map effect M21b - M21bh per cell", "", "| cell | half | correct stops [CI] | oracle [CI] |",
          "|---|---|---|---|"]
    for c, d in res["map_effect"].items():
        for h, m in d.items():
            L.append(f"| {CELL_NAME[c]} | {h} | {sg(m['success']['diff'], m['success']['ci'])} | "
                     f"{sg(m['oracle']['diff'], m['oracle']['ci'])} |")
    for h in ("B", "all"):
        L += ["", f"## Arms per cell (half {h})", "",
              "| cell | arm | runs | oracle | correct stops | SPL (stop) | stops / run | STOP precision | wrong-object share "
              "| false-stop rate | VLM calls / run | VLM-steered steps / run | unasked share of stops |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c, d in res["cells"].items():
            for arm, s in d[h].items():
                if not s.get("runs"):
                    L.append(f"| {CELL_NAME[c]} | {SHORT[arm]} | 0 | not run | | | | | | | | | |")
                    continue
                L.append(f"| {CELL_NAME[c]} | {SHORT[arm]} | {s['runs']} | {fmt(s['oracle'])} | {fmt(s['success'])} | "
                         f"{fmt(s['rule_spl'])} | {fmt(s['stopped'], 2)} | {fmt(s['precision'])} | {fmt(s['wrong_share'])} | "
                         f"{fmt(s['false_stop'])} | {fmt(s['vlm_calls'], 2)} | {fmt(s['vlm_steps'], 1)} | "
                         f"{fmt(s['unasked_share'])} |")
    if res["vlm"]:
        L += ["", "## VLM check: answers vs truth (all 219 episodes; 14a Decision 10)", "",
              "| cell | arm | asks | answers | map: accuracy / yes right / targets kept / wrong rejected | picture: accuracy "
              "| false rejects in the zone | 'no' with the target there | approach timeouts | latency mean / p95 ms |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for c, d in res["vlm"].items():
            for arm, a in d.items():
                if not a.get("asks"):
                    continue
                m, p = a["map"], a["picture"]
                L.append(f"| {CELL_NAME[c]} | {SHORT.get(arm, arm)} | {a['asks']} | {a['answers']} | {fmt(m['accuracy'])} / "
                         f"{fmt(m['yes_right'])} / {fmt(m['targets_kept'])} / {fmt(m['wrong_rejected'])} | "
                         f"{fmt(p['accuracy'])} | {a['false_rejects_in_zone']} | {a['false_rejects_target_there']} | "
                         f"{a['approach_timeouts']} | {fmt(a['latency_ms']['mean'], 0)} / {fmt(a['latency_ms']['p95'], 0)} |")
    L += ["", "## Correct stops per category (all 219 episodes)", ""]
    for c, d in res["category"].items():
        L.append(f"- {CELL_NAME[c]}: " + "; ".join(f"{cat} ({v.get('episodes', 0)} eps): "
                                                  + ", ".join(f"{SHORT[a]} {v.get(SHORT[a], 0)}" for a in BASE_ARMS)
                                                  for cat, v in sorted(d.items())))
    return L


def baseline_name(cmp: Dict[str, Any], ran_c3: bool) -> Tuple[str, str]:
    """The new baseline (kickoff §3 item 4): C3 if run and it passes vs the better single cell; else the single cell
    that passes (both pass and C3 fails -> the better one); none passes -> P*."""
    k1, k2 = cmp["c1_vs_c0"]["keep"], cmp["c2_vs_c0"]["keep"]
    c3 = next((v for k, v in cmp.items() if k.startswith("c3_vs_")), None)
    if ran_c3 and c3 is not None and c3["keep"]:
        return "c3", "P* + F1-med + VLM check (C3 passes the keep rule vs the better single cell)"
    if k1 and k2:
        a, b = cmp["c1_vs_c0"], cmp["c2_vs_c0"]
        better = "c2" if (b["correct_new"], b["precision_new"] or 0) > (a["correct_new"], a["precision_new"] or 0) else "c1"
        return better, f"{CELL_NAME[better]} (both pass; C3 does not beat the better one)"
    if k1:
        return "c1", "P* + F1-med (only C1 passes the keep rule)"
    if k2:
        return "c2", "P* + VLM check (only C2 passes the keep rule)"
    return "c0", "P* stays (neither C1 nor C2 passes the keep rule)"


def cmd_gate(args) -> None:
    lay = RunLayout.load(args.config)
    base = lay.base
    res = json.loads((base / "tables" / "cells.json").read_text())
    chk = json.loads((base / "checks" / "checks.json").read_text())
    diag = json.loads((base / "v3diag" / "diag.json").read_text())["summary"] if (base / "v3diag" / "diag.json").exists() else None
    cmp = res["compare"]
    ran_c3 = "c3" in res["cells"]
    new_base, why = baseline_name(cmp, ran_c3)

    def row(name: str) -> str:
        d = cmp.get(name)
        if d is None:
            return "not run"
        return (f"correct stops {fmt(d['correct_new'])} vs {fmt(d['correct_old'])}: {sg(d['diff'], d['ci'])}; precision "
                f"{fmt(d['precision_new'])} vs {fmt(d['precision_old'])}: {sg(d['precision_diff'], d['precision_ci'])}; "
                f"keep **{'pass' if d['keep'] else 'no'}**")
    v2 = (res.get("vlm") or {}).get("c2", {}).get("all", {})
    c2_all = {a: res["cells"]["c2"]["all"][a] for a in BASE_ARMS} if "c2" in res["cells"] else {}
    unasked = [s.get("unasked_share") for s in c2_all.values() if s.get("unasked_share") is not None]
    vlm_txt = (f"VLM map accuracy {fmt((v2.get('map') or {}).get('accuracy'))}, picture {fmt((v2.get('picture') or {}).get('accuracy'))}; "
               f"false rejects in the zone {v2.get('false_rejects_in_zone')}; unasked share of stops (mean over arms) "
               f"{fmt(float(np.mean(unasked)) if unasked else None)}; latency mean {fmt((v2.get('latency_ms') or {}).get('mean'), 0)} ms, "
               f"{fmt(v2.get('calls_per_run'), 2)} calls / run") if v2.get("asks") else "no asks"
    me = "; ".join(f"{c}: {sg(m['B']['success']['diff'], m['B']['success']['ci'])} (B), oracle "
                   f"{sg(m['B']['oracle']['diff'], m['B']['oracle']['ci'])}" for c, m in res["map_effect"].items())
    d15 = (f"15c: maps hidden path-0 behind share logged {fmt(diag['by_mode']['hidden/all']['logged']['path0'])} -> masked "
           f"{fmt(diag['by_mode']['hidden/all']['masked']['path0'])} (cut {fmt(diag['relative_cut_hidden'])}) -> "
           f"**{diag['reading']}**") if diag else "15c not run"
    must = {k: chk.get(k, {}) for k in ("repro", "bench", "contamination", "fairness", "sha256_before", "sha256_after", "det")}

    def verdict(*keys: str) -> str:
        ok = all(must[k].get("pass") for k in keys)
        return "**PASS**" if ok else "**FAIL** (" + ", ".join(k for k in keys if not must[k].get("pass")) + ")"
    L = ["# G15a (draft from the chain's tables and checks)", "",
         "| # | Check | Pass rule | Verdict |", "|---|---|---|---|",
         f"| 1 | C1 vs C0 (half B, mean M21b, M21bh, N) | reported | {row('c1_vs_c0')} |",
         f"| 2 | C2 vs C0 + VLM numbers | reported | {row('c2_vs_c0')}; {vlm_txt} |",
         f"| 3 | C3 vs better single cell + new baseline | reported | "
         + (row(next(k for k in cmp if k.startswith('c3_vs_'))) if ran_c3 else "C3 not run (C1 and C2 do not both pass)")
         + f"; **new baseline: {why}** |",
         f"| 4 | Map effect per cell; 15-0; 15c | reported | map effect M21b - M21bh, correct stops: {me}; 15-0: "
         f"checks/p15_0.md, frames.md; {d15} |",
         f"| 5 | Switch-off identity + replay bench unchanged | must pass | {verdict('repro', 'bench')} — "
         f"{must['repro'].get('summary', '')}; {must['bench'].get('summary', '')} |",
         f"| 6 | No contamination | must pass | {verdict('contamination')} — {must['contamination'].get('summary', '')} |",
         f"| 7 | Fairness + weights sha256 | must pass | {verdict('fairness', 'sha256_before', 'sha256_after')} — "
         f"{must['fairness'].get('summary', '')}; {must['sha256_after'].get('summary', '')} |",
         f"| 8 | Determinism (C2, cache off / off / on) | must pass | {verdict('det')} — {must['det'].get('summary', '')} |"]
    passed = all(v.get("pass") for v in must.values())
    L += ["", f"Rows 5-8: {'ALL PASS -> self-close' if passed else 'NOT all pass'}. New baseline: `{new_base}`."]
    write_text_atomic(base / "G15a_table_draft.md", "\n".join(L) + "\n")
    write_text_atomic(base / "tables" / "gate.json", json.dumps({"must_pass": passed, "new_baseline": new_base,
                                                                 "why": why}, indent=1) + "\n")
    print("\n".join(L))


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("frames", "pick", "cells", "gate"):
        s = sub.add_parser(name)
        s.add_argument("--config", type=Path, required=True)
        s.add_argument("--workers", type=int, default=8)
        if name == "pick":
            s.add_argument("--dry", action="store_true", help="DRY: do not write VLM_PICK.json")
        if name == "cells":
            s.add_argument("--cells", nargs="+", default=["c1", "c2"])
            s.add_argument("--better", choices=("c1", "c2"), help="C3's reference (the better of C1 / C2)")
    args = p.parse_args(argv)
    {"frames": cmd_frames, "pick": cmd_pick, "cells": cmd_cells, "gate": cmd_gate}[args.cmd](args)


if __name__ == "__main__":
    main()
