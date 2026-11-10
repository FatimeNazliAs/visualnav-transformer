# Phase 15b rules (frozen before any E1 run and before any HSSD episode; kickoff .p15b_kickoff.md v1.0)

Version 2 (2026-11-10, before any real E1 run and any HSSD episode; v1 in `_trash/rules_v1/`). v1 -> v2, §8 only:
(a) HSSD semantic truth = instances (each object's semantic id = object id + 1) instead of HSSD's class lexicon, which
is inconsistent (a chair can be `seat` or `arcade_game`); (b) the view-point test adds a camera test, calibrated on dev
renders (`hssd/vpcheck.md`). sha256 in `p15b_rules.sha256` (copy in `mapmad/configs/`). Config `mapmad/configs/p15b_care.yaml`
(DRY `p15b_dry.yaml`), GPU policy `mapmad/configs/p15b_gpu_policy.yaml`, HSSD pools `mapmad/configs/hssd_exam_guard.json`.

## 1. What is compared
- Practice set only: 219 MP3D episodes (p13d 120 + p14d 99, 12 homes), halves A 108 / B 111, seed index 0.
- **C0 = P\*** (unchanged): v2.1b + FT YOLOE (0.05) + A-mark + W4 + today's rule at τ 0.45 (`rule["0.45"]`), path 0;
  F1-med and the VLM check off. Network arms reused from `p14b2_recog/runs/detam` after a byte-identical reproduction
  (4 runs per usable GPU: M21b, N × 2 p13d episodes, CARE off); F = `p15a_stop/runs/c0` (reference, no new F runs).
- **E1 = P\* + CARE** on M21b, M21bh, N (`*_care`, `runs/e1_care`). One cell; no combination with F1-med or the VLM check.
- No training. No render or run on the HM3D exam or MP3D exam B. No sensor render and no model run in any HSSD
  exam-pool scene.

## 2. CARE (`drive.care` = arm switch `care: care`)
Source: Kim et al., CoRL 2025, arXiv 2506.03834; code github.com/airlab-sogang/CARE @ `fc916451651353b13e03ded213c40819ff32d953`
(2025-08-18), `deployment/src/navigate_care.py`, `deployment/src/pd_controller.py`. No tuning, no pick.

| step | rule | constant (source) |
|---|---|---|
| depth | the simulator's metric depth camera (the one our map uses), current frame only | paper: UniDepthV2 on RGB (**deviation**) |
| range | pixels with 0 < planar depth ≤ τ_z | τ_z = 1.2 m (kickoff; = CARE's TurtleBot4 profile) |
| obstacle points | height above the real floor in [0.05, 0.55] m | our map's obstacle band; CARE's `Y ≥ −0.05` (camera frame) keeps the floor of a rendered depth picture (**deviation**); our map layers are NOT used → identical for maps shown / hidden |
| frame | forward f (horizontal, along the camera heading), left l, from the camera | CARE: x_local = Z, y_local = −X |
| depth offset | f' = max(f − 0.2, 0.001) | `safety_margin` 0.2 m (CARE's τ_z = 1.2 m profile) |
| top view | \|l\| ≤ τ_z / 2, 0 < f' ≤ τ_z; one obstacle per 0.05 m lateral column = the point with the smallest f' | kickoff cell 0.05 m (CARE: a 1-px column every 5 px) |
| repulsion | F(p) = Σ_o (1/\|p−o\|³)·(p−o)/\|p−o\| over obstacles with 1e-6 ≤ \|p−o\| ≤ 1.0 m | paper Eq. 1 with the code's sign; `influence_range` 1.0 m (code) |
| rotation | per sampled path: k* = argmax_k \|F(p_k)\| (first on ties; all zero → no turn); θ = clip(atan2(F_y, F_x), ±π/4); the whole path rotated by θ (positions in metres) | paper Eq. 2, Table 6; code |
| executed path | P\*'s path 0 and its usual waypoint (M21b/M21bh: waypoint 1 × 0.25 m; N: waypoint 2 × MAX_V/RATE) | paper App. B.5 (fixed first path); the code's "closest angle to the last waypoint" choice is **not ported** |
| Safe-FOV | after NoMaD's pd_controller: \|arctan(dy/dx)\| > π/6 → v = 0 (turn in place, w unchanged); every network step | paper Table 6, code `--control care` |
| limits | LIMO's 0.2 m/s, 0.4 rad/s (CARE: 0.8 rad/s, **not ported**) | robot_limo.yaml |

- **Order:** W4 (get-unstuck) drives first; then A-mark; then the network. A-mark detours are driven by the planner
  (`AMarkSteer`, not network waypoints), so **CARE never acts on W4 or A-mark steps** (read in `amark.py` /
  `search_runner.py`). F drives with its own planner: CARE does not apply (F reported from C0).
- **Switch off** (no `care` key) → nothing is computed, no reply and no step line changes → byte-identical to P\*.
- **Oscillation report (DRY):** Safe-FOV in-place turns > 30 % of network steps → reported; kept as specified.

## 3. Keep rule and readings (binding)
- **Keep E1** iff on **half B**, mean over M21b, M21bh, N: correct stops E1 − C0 ≥ **+0.02** AND pooled STOP precision
  E1 ≥ C0 (point estimates). Otherwise P\* stays.
- Correct stop = P\*'s stop (today's rule τ 0.45) inside the success zone (walking distance ≤ 0.2 m to a usable view
  point); STOP precision = correct stops / stops, pooled over the three arms (Phase 15a scoring, `p15a_tables.run_row`).
- CIs: paired by episode, home-clustered bootstrap, 10,000 draws, seed 15504, 95 %; per arm reported; no Holm.
- **Pre-set readings (no decision attached):** oracle success change; collisions per 100 steps change (same mean and
  bootstrap). Collisions are reported next to success (VLN-Safe: Habitat's sliding hides contact).
- **Map effect** M21b − M21bh (correct stops, oracle; half B and all 219) for C0 and E1.

## 4. Videos (Part 3)
6 practice episodes: the 3 with the largest |E1 − C0| collisions per 100 steps and the 3 (other) with the largest
|E1 − C0| correct stops (mean over the network arms), ties broken by a draw with seed 15601; zoom panel + CARE overlay
(obstacle points, the force at k*, the rotation, Safe-FOV turns).

## 5. Symptom metrics (`tables/symptoms.md`; C0 and E1, per arm, all 219; `closed_loop/p15b_symptoms.py`)
- **collisions per 100 steps**: steps whose move came > 1 cm short (`collided`) × 100 / steps;
- **distance to the first collision**: metres driven before the first collided step (median over runs with one; share
  of runs with ≥ 1 collision reported);
- **stuck runs**: W4 events per run (`unstuck_events`) and the share of runs with ≥ 1;
- **heading flips**: Phase 12's left/right direction flips per 100 turning steps (`p12_score.heading_change_deg`,
  |Δyaw| > 0.5°);
- **revisit rate**: share of steps whose 0.25 m floor cell was first visited ≥ 30 steps earlier;
- **path efficiency** (oracle-successful runs only): start walking distance to the nearest usable view point / metres
  driven until the first entry into the success zone;
- **after first sight**: sight step = first step with the simulator-truth "in view" (≥ 200 px at ≤ 4 m) AND horizontal
  distance ≤ 3 m to the nearest target-instance box; reported: share of sighted runs that reach the success zone at or
  after it, median steps to it, and "away" steps (walking distance to the nearest view point up by > 0.02 m between
  the sight step and the zone entry / run end; share and mean count);
- **CARE activity** (E1): share of network steps turned in place by Safe-FOV, share rotated, mean |rotation|, obstacle
  points per step.

## 6. Budgets (GPU-h = wall time × GPUs in use) and the ledger
| step | budget | stop (ledger total) |
|---|---|---|
| D0 C0 reproduction | 0.5 | > 0.75 |
| E1 (incl. the two row-8 determinism runs) | 6 | > 9 |
| H3 domain-shift frames + smoke drive | 2 | > 3 |
- `driver/budget.json` (`train/scripts/mapmad_p10/budget_ledger.py`): one entry per poll interval of a closed-loop step
  (its GPU-minutes and the runs completed in it) and per other GPU job; read at every (re)launch; the 1.5× stop
  compares the step's **ledger total over all launches** with its budget. Phase 15a's D2 replayed from its chain log
  (888 GPU-min vs a 720 stop line) must stop in the test.
- H1–H2 are CPU only (0 GPU-h, ≤ 3 h wall). Phase expected ≈ 8 GPU-h, cap 13.

## 7. GPU policy (`driver/gpu_policy.yaml`, one file; logged at every chain start)
- Free = 4 checks × 5 min with no other user's process + a live check right before starting; busy while another
  user had a compute process there in the last 60 min.
- Tolerated idle services (users: `ollama`): never touched, not "busy" while idle; a GPU holding one (and none of ours)
  is busy at a check while its utilisation is > 10 % (the 4 × 5 min streak restarts, the 60-min window does not apply
  to it); every GPU we start on keeps ≥ 5 GB free VRAM next to it + our 2 GB headroom: pairs per GPU = min(4, what fits).
- OOM crash records → `_trash/oom_<date>/`, that run once more, pairs per GPU − 1; an OOM crash on the re-run (or any
  other crash) counts for the crash-rate stop (> 1 %).
- Koray active → his GPU untouched, ≤ 8 workers; any other user's active job → that GPU untouched; none free → wait.

## 8. HSSD preparation (H1–H3)
- **Access:** `hssd/hssd-hab` is public (`gated: false`; Naz 11-10: no licence click or token) → anonymous download of
  revision `4369cb9876214c7fbebcf552eb532380e4d287e4` to `/mnt/shared_disk/nazli/datasets/hssd-hab/` (+ `_meta/sha256.txt`).
  Licence CC BY-NC 4.0 (attribution in the thesis).
- **Pools (fixed 2026-11-10, never changed; `configs/hssd_exam_guard.json`):** exam pool = official **val** (43 scenes;
  this revision's `scene_splits.yaml` has **no test list**, **deviation**: val only); dev pool = official **train**
  (125 scenes). scene_splits.yaml sha256 `24568612f36c…`.
- **Guard:** `mapmad_sim/exam_guard.py`: `config.sim_settings("hssd", <exam-pool scene>)` raises (every sensor-equipped
  simulator is built through it); `run_search` refuses a set whose fingerprint is listed or any episode in an exam-pool
  scene. The exam fingerprint is added to the guard file when the exam set is frozen.
- **Categories** (`metadata/hssd_obj_semantics_condensed.csv`, primary category; unambiguous names only):
  chair ← chair, office_chair, rocking_chair; sofa ← couch, l-shaped_sofa; bed ← bed, bed_small, children_bed;
  toilet ← toilet; tv_monitor ← tv, led_tv, wall_tv; plant ← plant, potted_plant, decorative_plant, bonsai_tree.
  **Dropped (ambiguous):** sofa_chair, semi_chair, soft_chair, set_of_armchairs, desk_and_chairs, chair_stand,
  sofa_set, dog_bed, massage_bed, sunbed, flowerbed, bedframe, monitor, screen, plant/art (and every non-target name).
- **H2 generator (geometry only: no sensor, no renderer, no model):** each scene opened in habitat-sim without sensors
  and without a renderer; LIMO floor map = robot_limo.yaml navmesh settings with `include_static_objects: true` (HSSD
  furniture are separate static objects; the same settings LimoSim uses for split `hssd`); instances = scene object
  instances of the mapped categories, box = world axis-aligned box of the object.
  - **view points** (Phase 13 MP3D test-home recipe, geometric part): grid 0.1 m points within 1.0 m (horizontal) of
    the box, snapped onto the floor map ≤ 0.05 m, not above the box centre and ≤ 2.0 m below its bottom; the pixel
    visibility test (≥ 1 px) needs a render → **replaced** by geometry (v2): (1) a floor-level line test: the straight
    segment from the view point toward the box centre stays on the floor map until ≤ 0.6 m from the box (navmesh
    `try_step_no_sliding`); AND (2) a camera test: ≥ 0.05 m of the box's height lies inside the pin025 camera's
    vertical view (eye 0.25 m above the view point, pitch −2°, vertical FOV 52.4° from hfov 66.5° at 320 × 240) at the
    box-centre distance, and above the sight line over the near edge of the object the box stands on (support = an
    object whose top is 0.10 m below … 0.05 m above the box bottom and whose footprint holds the box centre) when that
    support is higher than the eye. Dev-render calibration (8 dev scenes, 1,452 floor-line view points, seen = ≥ 1 px
    at any of 12 headings): of the view points the rule keeps, 0.899 are seen (floor line test alone: 0.734); bed
    0.947, chair 0.985, sofa 0.950, toilet 0.763, plant 0.795; wall TVs (bottom ≈ 1.45 m) get no view point (all 100
    unseen in the render too) → tv_monitor episodes only where a TV is low enough;
  - **starts**: per scene 60 (exam pool) / 30 (dev pool) seeded candidates (seed + scene index; random floor-map
    point, uniform heading, category round-robin over the scene's categories with a view point); rules in order,
    the first failing counted: `no_reachable_instance` / `other_storey` (a view point on the start storey,
    |Δy| ≤ 0.5 m, finite walking distance), `instance_visible` proxy (**deviation**: any instance of the category with
    a view point ≤ 4 m whose straight segment from the start is floor-clear), `distance` (3–15 m walking distance to
    the nearest view point); Phase 8's `not_seeable` render rule is dropped (≥ 1 view point within 1.0 m holds by
    construction);
  - **draw**: exam ≈ 300 (seed 15501, ≤ 10 per scene), dev 120 (seed 15502, ≤ 2 per scene); distance bins 3–6 / 6–10 /
    10–15 m with equal quotas; category quotas = exam B's shares (toilet 77, chair 74, bed 43, sofa 42, plant 39,
    tv 16 of 291), filled as far as the object counts allow (shortfall → the categories with the largest remaining
    deficit, then any); ids `p15he-<scene>-<cat>-g<nnn>` (exam), `p15hd-…` (dev);
  - **freeze**: `hssd/exam/episodes.json` + sha256 + fingerprint, files made read-only; `hssd/dev/episodes.json`;
    duplicate ids refuse the set (automatic stop).
  - **Episodes with the target already in view at step 0** (the render check cannot be done before the exam): kept;
    the exam reports their share from `first_in_view_step == 0`.
- **H3 (dev pool only, report only, nothing changed from it):** 2,000 frames (seed 15503) at random floor-map poses of
  dev-pool scenes with semantic truth (per instance: semantic id = object id + 1, `robot.hssd_instance_semantics`;
  an episode's `category_ids` = the ids of every instance of its category in the scene, as HM3D's): FT YOLOE (threshold 0.05) AP50 / precision / recall / false alarms per
  target-free picture per category, next to the 14b-2 photo test (FT: AP50 0.735, precision 0.489, recall 0.774,
  0.154 false alarms per target-free picture); plus a 20-episode smoke drive of M21b + P\* on the dev set (correct
  stops, oracle, crash-free).

## 9. Gate G15b
Rows 1–3 reported (E1 vs C0; symptoms + map effect; HSSD). Must pass: 4 ledger + policy (unit tests incl. the 15a D2
replay; policy logged at every chain start); 5 switch-off identity (4 runs per GPU byte-identical); 6 no contamination
(practice episodes only; no HSSD exam-pool scene in any render / run file; guard tests pass); 7 fairness (657/657 E1
runs on frozen fingerprints, sha256 matched); 8 determinism (one E1 episode twice on one GPU identical).
