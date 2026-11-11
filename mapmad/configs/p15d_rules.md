# Phase 15d rules · HSSD truth audit (is FT YOLOE's AP50 0.078 on HSSD real or a labelling artefact?)

Version 2 (2026-11-11, before any real thumbnail, frame sheet or re-score exists; v1 in `_trash/rules_v1/`). v1 -> v2,
§2 only: a decomposed part's name. The DRY showed 9,738 of 37,723 dev objects are decomposed parts (`<hash>_part_N`)
and HSSD names most parts themselves (548 chairs inside "table" / "dinner_table" / "desk_and_chairs"; books and
shelves inside "plant"); 15b gave every part its parent's name. Kickoff `.p15d_kickoff.md` v1.0.
sha256 in `p15d_rules.sha256` (copy in `mapmad/configs/`). Config `mapmad/configs/p15d_audit.yaml`. Code
`mapmad/scripts/p15d_audit.py`, `mapmad_sim/hssd_audit.py`; chain `train/scripts/mapmad_p14/run_p15d_chain.sh`.

## 1. Scope and safety
- **Dev pool only** (hssd-hab official train, 125 scenes; `configs/hssd_exam_guard.json`). No driving, no training, no
  HM3D exam, no MP3D exam B. Nothing in `p15b_care/` is changed (read only).
- Every sensor-equipped simulator of this phase is built by `p15d_audit.open_dev_sim`, which refuses any scene that
  is not in the dev pool (on top of 15b's exam guard in `config.sim_settings`) and appends the scene id to
  `audit/render_guard.jsonl` **before** the simulator exists (gate row 4 reads that log).
- **HSSD exam set (300 eps, fingerprint `ebd2f8e2…`) is never rendered.** A5 reads its episode file and opens exam-pool
  scenes only as 15b's H2 did: `hssd_set.GeometryScene` (no sensor, no renderer, `create_renderer=False`). The exam
  files' sha256 is recorded before and after (row 4).
- Weights: FT YOLOE `p14b2_recog/train/ft/weights/last.pt` sha256 `93c66d28…` before = after (row 6).

## 2. A1 · name list (CPU)
- Every rigid object of every dev-pool scene (geometry scene, no sensor): object id, handle, template hash, world box.
- **Name** = the field 15b's mapping used: `metadata/hssd_obj_semantics_condensed.csv`, column "primary semantic
  category", **looked up per object**: a decomposed part (`<hash>_part_N`) takes its own row when it has a primary
  name, else its parent template's (v2; 15b always took the parent's, and truth v1 keeps that exactly). Fallback
  (kickoff): empty primary → `meta:<main_category>` from `fpmodels-with-decomposed.csv` (own, then parent); neither →
  `unnamed`. Also listed: condensed category, WordNet synset, main / super category, and the 15b (parent) names of the
  objects behind each name.
- `audit/names.csv`: name, instances in dev, scenes, 15b category (v1), other fields (most common value), audited
  (instances ≥ 3). Names with < 3 instances: listed, not audited (their v1 mapping stays in v2).

## 3. A2 · name audit (GPU render, dev scenes only)
- Per audited name, 3 instances (seed 15701; one shuffle per name in sorted name order; distinct scenes first). The
  renderer-abort scene `108736611_177263226` (15b decision 15) is never drawn.
- **View point** ("nearest free view point at 1.5 m"): floor-map points on a ring at horizontal box distance
  1.5 ± 0.1 m (0.1 m grid, snapped ≤ 0.05 m, floor height between box bottom − 2.0 m and box bottom + 0.3 m); 16 of
  them evenly spread by angle are rendered; the robot camera (pin025 height 0.25 m above the real floor, hfov 66.5°)
  turned toward the box centre (yaw) and **tilted toward it** (pitch clipped to [−30°, +60°]; the robot's −2° would
  cut off wall TVs and objects on furniture: **deviation**, thumbnails only), 640 × 480. The view point with the most
  pixels of the instance wins; it is "free" if it shows ≥ 300 px of the instance. None free → ring 2.0 m; none free →
  the instance is skipped. A name with < 2 viewable instances is "not audited" (v1 stays).
- **Thumbnail**: crop around the instance (box + 25 % margin, ≥ 160 × 120, 4:3), 256 × 192, instance outlined in
  magenta. Sheets `audit/thumbs/sheet_NN.png`: 2 names per row (3 thumbnails each), 8 rows, ≤ 1,600 px wide; names in
  descending instance count.
- **Labels** (the auditor = Claude, by looking; one label per thumbnail, the outlined object as a whole):
  - **chair**: a seat for one person with a backrest (dining, office, rocking, arm-chair / club chair). MP3D's mpcat40
    `chair` includes armchairs, so a single-seat upholstered armchair is a chair;
  - **sofa**: an upholstered seat for ≥ 2 people (couch, loveseat, L-shaped sofa, sofa bed folded);
  - **bed**: a full bed for sleeping (frame + mattress, bunk bed). Crib, cot, day-bed, dog bed, massage table → other
    (14b-2 near-synonyms: ignored there, never positives);
  - **toilet**: a toilet bowl (urinal, bidet → other);
  - **tv**: a television or a computer monitor screen (category tv_monitor). Laptop, tablet, projector screen → other;
  - **plant**: living-looking foliage (real or artificial) that makes up most of the outlined object: potted plant,
    indoor tree, flowers or leaves in a vase / planter. An empty pot or vase → other;
  - **look-alike** (14b-2 negatives): stool, bar stool, bench, ottoman, footstool, pouf / pouffe;
  - **other**: anything else, a composite of several objects (desk + chairs, sofa set as one object), or not
    recognisable at thumbnail size. **unsure**: no vote (counts as not viewable for that thumbnail).
- **Pre-set rule** (kickoff): ≥ 2 of 3 thumbnails clearly one category → the name joins it; ≥ 2 look-alikes → the name
  is a look-alike (negative); else other. With 2 viewable thumbnails, both must agree.
- `audit/thumb_labels.csv` (name, k, file, label, note) → `audit/mapping_v2.json` + `mapping_v2.md` (every change vs
  15b with the thumbnail sheet behind it).

## 4. A3 · frame audit (140 frames)
- From the 15b H3 frame set (re-rendered in A4 run a; identical records are a precondition), seed 15702: per category
  (chair, sofa, bed, toilet, tv_monitor, plant) 20 frames, 10 where 15b's truth says present (status positive) and 10
  where only the detector does (≥ 1 detection at ≥ 0.05, truth not positive), a shortfall filled from the other half;
  + 20 frames with no pixel of any category under 15b's truth. A frame is used once.
- One sheet row per frame (4 rows per sheet image, 1,280 px wide): RGB | truth v1 (counted components filled, ignored
  ones hatched-outline) | truth v2 (same, + look-alikes in grey) | FT detections ≥ 0.05 (keys `<letter><n>`, score).
  Focus = the frame's category; free frames show every category.
- `audit/frames.csv` per frame: per category judged `n_<cat>` = real instances by eye that 15b would count
  (≥ ~200 px, ≤ ~4 m; '' = not judged; `unsure` allowed), present yes / no / unsure, truth v1 correct (yes / no /
  partial), truth v2 correct, each detection `ok` (box on a real instance of the asked category, IoU ≥ ~0.5, first box
  on it) / `dup` (another box on an instance already found) / `fp` / `unsure`, note. Unsure cases are reported, not
  forced. On focus frames only the focus category is judged; on free frames all six.

## 5. A4 · re-score
- 15b's per-frame detector boxes were not saved (records hold score + TP/FP/IGN only) → **fallback**: re-render the
  2,000-frame plan (seed 15503, same code path: pose from the frame's own seed, pin025 camera, FT YOLOE 0.05, one
  call per category with PROMPTS) and save per frame: pose, the connected components of **every** visible object
  (box, pixels, median depth, counted), every detection (score, box), RGB (JPEG) and the semantic picture (PNG16, run a
  only), and per scene the object table (object id → handle).
- Scored with 15b H3's protocol unchanged (`hssd_audit.score_frames` = `p15b_hssd_h3.cmd_score`, verified bit for bit
  on 15b's own records in Part 1): AP50 (VOC all-point), precision and recall at 0.05, false alarms per target-free
  picture; counted = ≥ 200 px at median depth ≤ 4 m, smaller components ignored (IGN). Truths:
  - **(i) truth v1** = 15b's instance lists (H2 geometry files) → must equal 15b's numbers (row 3: every category and
    "all", AP50 / precision / recall / FA per free picture at 3 decimals; full precision and per-frame identity
    reported);
  - **(ii) truth v2** = mapping v2 over every object of the scene (object table + name table);
  - **(iii) audited** = the 140 frames with the auditor's labels (`hssd_audit.score_audited`: ok = TP, fp / dup = FP,
    unsure = ignored; npos = counted by eye), next to v1 and v2 on the same 140 frames.
  - Extra column under v2: false alarms on look-alike objects.
- **Determinism (row 5)**: the frame pass runs twice on the same GPU (run a, run b; run b without pictures); both
  records scored with v1 and v2 → identical numbers (and identical detections per frame); the score step runs twice
  on run a → identical files.

## 6. Pre-set reading (binding, written before A4)
On "all" (6 categories pooled), AP50:
- truth-v2 AP50 ≥ 0.40 **or** ≥ 3 × the v1 value → **"mostly a labelling artefact"**: HSSD stays usable as the final
  exam with truth v2;
- truth-v2 AP50 < 0.20 **and** the audited-frame AP50 < 0.25 → **"real domain shift"**: options for Naz listed
  (HSSD-dev fine-tune, HSSD as out-of-domain only, another exam source), nothing done;
- otherwise → **"mixed"**: both causes, with shares: labelling share = (AP50_v2 − AP50_v1) / (AP50_audited − AP50_v1)
  when the audited value is above v1 (else reported as not defined), the rest = detector.

## 7. A5 · exam check (metadata + geometry only, no render)
- For the 300 frozen exam episodes: v1 goal instances = the episode's `category_ids`; v2 = semantic ids of the scene's
  objects whose name maps to the episode's category under mapping v2 (object table from a geometry scene, no sensor).
- Per episode: instances added, removed; **invalid** (no v2 instance left); **closer goal**: the walking distance from
  the start to the nearest view point of a v2-added instance (15b's geometric view-point rules v2, same storey
  |Δy| ≤ 0.5 m) is shorter than the episode's `start_geodesic_m`; **category balance**: per-category episode counts
  if invalid episodes were dropped, and episodes whose goal set changes by ≥ 50 % of its instances.
- `audit/exam_truth_v2.md` (+ .json) = a **proposal**; the frozen files and their sha256 stay unchanged; the decision is
  Naz's, in the final-exam kickoff.

## 8. Budgets (GPU-h = wall × GPUs, ledger `driver/budget.json`; stop above 1.5 ×)
| step | what | budget | stop |
|---|---|---|---|
| P0 | DRY (2 names + 2 frames) + Part 1 probes | 0.2 | > 0.3 |
| A2 | thumbnails | 0.5 | > 0.75 |
| A3 | frame sheets (built on the CPU from A4's saved pictures: 0 expected) | 0.2 | > 0.3 |
| A4 | frame pass run a + run b (detector + renders) | 0.5 | > 0.75 |
A1, A5, scoring: CPU. GPU policy = 15b's `gpu_policy.yaml` (copied to `driver/`), watcher `p15d_gpuwatch`; owner
table + one decision line in `phase15d_log.md` before every launch; one YOLOE server; `CUDA_VISIBLE_DEVICES` per run.

## 9. Gate G15d
Rows 1–2 reported (mapping v2, frame audit, re-score v1 / v2 / audited per category, reading; exam proposal).
Must pass: 3 truth-v1 re-score = 15b's numbers; 4 no contamination (render guard log ⊂ dev pool, no exam-pool scene;
exam files sha256 unchanged); 5 determinism (run a = run b; score twice identical); 6 weights sha256 before = after.
Single annotator (Claude): the 10 most influential sheets are listed for Naz to spot-check.
