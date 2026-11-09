# Phase 15a rules (v1, 2026-11-09) — stopping without training: F1-med live + VLM check at the stop (+ 15c)

Frozen before any judged result (sha256 in `p15a_rules.sha256`; copy in `mapmad/configs/p15a_rules.md`). Kickoff:
`~/projects/nomad-mapmad/.p15a_kickoff.md` v1.0. Config `mapmad/configs/p15a_stop.yaml` (extends `p14b2_recog.yaml`).
Outputs `/outputs/mapmad/p15a_stop/`. A rule may be replaced only before its result is judged (new version + sha256).

## 1. Scope
- **No exam, no training.** The HM3D exam, MP3D exam B and any HSSD episode are never rendered or driven; the config
  defines no exam set. 15c uses only states from v3's 14b-3 **practice** runs.
- Driving: the 14a MP3D practice set (219 episodes = p13d 120 + p14d 99, fingerprint `8d7b623e739c…`, halves A 108 /
  B 111), seed index 0, Phase 13 / 14a noise seeds.
- Model: v2.1b `ema_9` (sha256 `9ab0dbfb…`), official NoMaD (`70f79b82…`), FT YOLOE (`93c66d28…`, threshold 0.05,
  p99 0.97068); Qwen3-VL-8B-Instruct revision `0c351dd0…` (14a's model; weight files hashed before and after).

## 2. P* (unchanged, every cell)
FT detector + A-mark (trigger mark ≥ 0.45 seen ≥ 2, in view, ≤ 3 m; goal = nearest free point ≤ 0.9 m; confirm if the
rule value ≥ 0.45 on arrival; remembered 0.5 m; give up after 120 steps) + W4 (priority over A-mark) + stop = today's
rule (cells ≤ 1.0 m ahead, ±30°, seen in ≥ 2 views, value ≥ 0.45; key `rule["0.45"]`), path 0. Every run drives 1,000
steps; the stop is scored offline from the log (`p12_score.score_log`).

## 3. Cells and arms
- Arms: M21b (v2.1b maps shown), M21bh (maps hidden), N (official NoMaD) — the 14b-2 "both" cell — and F (frontier
  planner, FT detector, P*'s stop). VF is not run (not part of P*). The keep rule uses M21b, M21bh, N; F is reported.
- **C0 = P\***: network arms = `p14b2_recog/runs/detam` (read only), reused after the reproduction check (§7 row 5);
  F = new runs `runs/c0` (F_d).
- **C1 = P\* + F1-med** (`*_f1`), **C2 = P\* + VLM check** (`*_vlm`, the half-A variant), **C3 = P\* + F1-med + VLM**
  (`*_f1vlm`) only if C1 and C2 both pass the keep rule; one passes → that cell is the new baseline; none → P\* stays.

## 4. Switches
- **F1-med (`stop_marks: f1med`):** every FT mask's pixels within 0.5 m of the mask's median depth (pixels with
  depth > 0) → its storey cells (`mark_projection.med_cells`, the 14b-1 / 14b-2 replay bench's own function). These
  marks feed a separate fusion read by the **stop module only** (rule value, A-mark trigger / confirm, VLM check); the
  network's target layer stays P*'s. Off → byte-identical to P*.
- **VLM check (`stop_check: vlm`, mapmad_sim/stop_check.py):** when the rule fires (its strongest cell; cells within
  0.5 m of a rejected spot excluded):
  - cell in this frame's view → ask; else turn in place toward it (≤ 20 steps, W4 priority); facing it but not in
    view, or 20 steps used → **unasked**: the stop is the firing step (as P*).
  - question (14a): "Is there a {word} inside the marked box? Answer yes, no, or unsure."; pictures = the full
    frame(s) with the box drawn; box = the frame's recogniser box covering the cell with the largest map value, else
    the cell's projection; Qwen3-VL greedy, ≤ 8 new tokens; answer = first word (yes / no; anything else unsure).
  - yes → stop at that step; no → reject the spot (0.5 m; A-mark's memory too), search on; first unsure → approach
    once (A-mark goal, arm F's planner, ≤ 60 steps), then ask again; second unsure → reject.
  - after a stop the run drives on unchecked to 1,000 steps (oracle success as in P*).
  - answers cached by (model, variant, question, episode, step, sha256 of the pictures); one VLM server per GPU
    (`--clients`); a server holding another model fails the run (model guard).
  - every arm, F included. Off → byte-identical to P*.

## 5. R1 · VLM input variant (half A only)
- V1 = the newest frame that sees the cell; V3 = up to the 3 newest frames that see it (40-frame buffer).
- 15-0 found the frames re-renderable (poses logged; ≥ 93 % of first fires seen) → pick by **replay** of the C0
  network runs on half A (`p15a_vlm_replay.py`; robot path as logged; the turn → the first frame within 20 steps that
  sees the cell; the approach → the next such frame within 60 steps).
- Pick = higher half-A correct stops (mean M21b, M21bh, N); < 0.01 apart → higher pooled precision; still tied → V1.
  Written to `VLM_PICK.json` before any C2 run. Half B is never used to pick.

## 6. 15c · v3 diagnosis (offline, ≤ 1 GPU-h)
- 2,000 states (seed 15) from v3's 14b-3 practice runs: maps shown 1,000 (M3_P) / hidden 1,000 (M3h_P), half from
  steps 1–40. Inputs rebuilt from the logs + stop evidence (pictures re-rendered at the logged poses).
- Per state v3's 8 paths with the past-move token (a) as logged, (b) masked (zeros + mask bit), (c) shuffled within
  the mode (seed 15); v2.1b as reference; same noise per state. Report the share of path 0 / all 8 with the first
  waypoint behind (|bearing| > 150°), per mode and condition; the past-move head's MSE.
- Pre-set reading: masking cuts the maps-hidden path-0 behind share by ≥ 50 % (relative) → "token explains the
  reversal" → v4 sketch with the token handled (head blind to the token, 50 % dropout + noise, recovery share capped,
  turn-only labels as fallback, steady-reverse guard, q back to Phase 13); else "label share / q explains it" → v4
  sketch without the token. No training in 15a.

## 7. Metrics, keep rule, statistics
- Correct stop = the run's stop step (P*: rule; VLM: the check's stop) is in the success zone (≤ 0.2 m walking
  distance to a usable view point). STOP precision = correct stops / stops (pooled).
- **Keep rule** (C1 vs C0, C2 vs C0, C3 vs the better of C1 / C2): half B, mean over M21b, M21bh, N: correct stops
  ≥ +0.02 **and** pooled STOP precision not lower (point estimates). Better of C1 / C2 = higher half-B correct stops
  (tie → higher precision).
- Paired by episode, home-clustered bootstrap, 10,000 draws, seed 15401, 95 % CIs; report only (no Holm).
- Also per cell: per arm + F; map effect M21b − M21bh (correct stops, oracle; half B and all); oracle, SPL, wrong-object
  stops, false-stop rate (share of runs whose stop is not correct), VLM accuracy vs truth when asked (14a Decision 10:
  map = cell within 1.0 m of a usable instance's box; picture = a true box covers ≥ 25 % of the asked box), false
  rejects (a "no" / second unsure while in the success zone; a "no" on a cell with the target there), unasked share,
  approach timeouts, latency, VLM calls per run, per category.

## 8. Budgets (GPU-h = wall time × GPUs in use) and stops
- P0 ≤ 0.5 · D0 (reproduction) ≤ 0.5 · R1 ≤ 2 (replay) · C0's F runs ≤ 1.5 (own line: F is new in C0) · D1 (C1)
  ≤ 6 · D2 ≤ 8 · D3 ≤ 8 · X1 ≤ 1.
- Pairs per GPU: 4 (P*, C1); 3 in the VLM cells (DRY: 4 pairs + Qwen3-VL peaked at 23.3 of 24.5 GB). VLM latency and
  cache use go to `vlm_timing/` (never into a step log: logs hold no times).
  A step stops only above 1.5× its budget (after the fallbacks: VLM too slow → V1 only, network arms first).
- Automatic stops: checkpoint sha256 mismatch, duplicate ids, crash rate > 1 %, same-GPU determinism mismatch, a
  pool worker dying twice, second failure of a step after the 30-min watchdog restart, any exam / HSSD render.
- GPUs: kickoff §5 (owner table before each launch; Koray active → his GPU untouched, ≤ 8 workers; one GPU only →
  everything sequential, 15c after D3).

## 9. Gate G15a
| # | Check | Pass |
|---|---|---|
| 1 | C1 vs C0: correct stops, precision, keep decision (half B) | reported |
| 2 | C2 vs C0: same + VLM accuracy, false rejects, unasked share, latency | reported |
| 3 | C3 vs better single cell (if run) + new baseline named | reported |
| 4 | Map effect per cell; oracle, SPL, per category; 15-0 checks; 15c table + reading | reported |
| 5 | Switch-off identity: C0 reproduction (4 runs per GPU used) byte-identical; replay bench F1-med output unchanged | must pass |
| 6 | No contamination: no exam / HSSD render; every log on a practice episode; 15c states from practice runs | must pass |
| 7 | Fairness: every planned arm × episode present on the frozen fingerprint; sha256 of checkpoints, FT, Qwen matched | must pass |
| 8 | Determinism: one episode 3× on one GPU in C2 (VLM cache off, off, on) identical | must pass |

Self-close (kickoff): rows 5–8 pass → `/commit`, ff-merge into `mapmad`, `STATUS.md` → `CLOSED <hash>`; never push.
