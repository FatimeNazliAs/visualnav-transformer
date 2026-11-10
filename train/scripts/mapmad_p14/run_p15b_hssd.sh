#!/bin/bash
# Phase 15b HSSD chain (kickoff §3.8, steps H1-H3; rules p15b_rules.md §8). Host side, in screen p15b_hssd (start with
# launch_p15b.sh hssd). Runs next to the E1 chain: H1-H2 on the CPU, H3 on a GPU only after E1 is done.
#   H1: wait for the two downloader screens (p15b_h1, p15b_h1r), then one forward pass of p15b_hssd_download.py
#       (verifies every file, writes _meta/sha256.txt) -> hssd/access.md;
#   H2: geometry of every exam-pool and dev-pool scene (CPU workers, NO sensor), freeze exam (read-only) + dev sets;
#   H3: after runs/E1_DONE: one GPU, ledger step H3 (2 GPU-h, stop > 3): 2,000 dev-pool frames scored with the FT
#       detector + a 20-episode smoke drive (M21b + P*) on the dev set -> hssd/domain_shift.md, hssd/status.json.
# Every step resumes. A failed HSSD step is reported (gate row 3 is a result), except the automatic stops (duplicate
# ids, ledger over 1.5x, exam guard).
set -uo pipefail

main() {
    REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
    OUT_MOUNT="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/outputs"}}{{.Source}}{{end}}{{end}}' naz_mapmad)"
    P14="${P14_DIR:-$OUT_MOUNT/mapmad/p15b_care}"
    C="${P14/$OUT_MOUNT//outputs}"
    WHO=chain
    LOG="$P14/driver/hssd.log"
    mkdir -p "$P14/driver" "$P14/hssd"
    exec 2>> "$LOG"
    export P14_LOGNAME=phase15b_log.md P14_PHASE=15b
    export P14_CFG=/app/visualnav-transformer/mapmad/configs/p15b_hssd.yaml
    # shellcheck source=p14_lib.sh
    source "$REPO/train/scripts/mapmad_p14/p14_lib.sh"
    WHO=chain
    export P14_OUTPUTS="$OUT_MOUNT/mapmad" CL_UNIT_DIV=1
    export RECOG_CONFIG=/outputs/mapmad/p14b2_recog/models.yaml
    export LEDGER_FILE="$P14/driver/budget.json"
    export MAPMAD_GPU_POLICY="$P14/driver/gpu_policy.yaml"
    local HSSD_HOST=/mnt/shared_disk/nazli/datasets/hssd-hab REV=4369cb9876214c7fbebcf552eb532380e4d287e4
    local H2_WORKERS="${P15B_H2_WORKERS:-6}"
    FINISHED=0
    BG_PID=""
    hstop() {  # an automatic stop of the HSSD chain (the E1 chain is not touched)
        { echo "time: $(date '+%F %T')"; echo "step: HSSD ${STEP:-?}"; echo "reason: $1"
          echo "last log line: $(tail -n 1 "$LOG" 2>/dev/null)"; } > "$P14/driver/STOP_hssd.txt"
        say "HSSD AUTOMATIC STOP: $1"
        FINISHED=1
        exit 10
    }
    report() { say "HSSD (reported, not a stop): $1"; echo "$1" >> "$P14/hssd/issues.txt"; }
    trap 'kill_inside "p15b_hssd_episodes.py"; kill_inside "p15b_hssd_h3.py"; [[ $FINISHED -eq 1 ]] || say "HSSD chain exit (see driver/hssd.log)"' EXIT
    trap 'exit 143' TERM INT
    dh_() { docker exec -e MAPMAD_P13_OWNER="$WHO" -w /app/visualnav-transformer naz_mapmad_habitat "$@"; }

    # --- H1: download complete + verified --------------------------------------------------------------------------
    STEP="H1 download"
    if [[ ! -f "$HSSD_HOST/_meta/sha256.txt" ]]; then
        say "H1: waiting for the downloader screens p15b_h1 / p15b_h1r"
        while screen -ls | grep -q '[.]p15b_h1r\?[[:space:]]'; do pause 120; done
        local k
        for k in 1 2 3; do
            python3 "$REPO/mapmad/scripts/p15b_hssd_download.py" --out "$HSSD_HOST" --revision "$REV" --workers 8 \
                >> "$P14/hssd/h1_download.log" 2>&1 && break
            say "H1: verify pass $k left files missing; again"
        done
        [[ -f "$HSSD_HOST/_meta/sha256.txt" ]] || { report "H1 download incomplete after 3 passes (hssd/h1_download.log)"; FINISHED=1; exit 0; }
    fi
    python3 - "$HSSD_HOST" "$P14/hssd/access.md" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1] + "/_meta/download.json"))
open(sys.argv[2], "w").write(
    "# HSSD access (H1)\n\n"
    f"- dataset `{m['repo']}` revision `{m['revision']}`: public (`gated: false`), licence CC BY-NC 4.0 (attribution in "
    "the thesis); Naz 11-10: no licence click / token needed -> downloaded anonymously (token check skipped).\n"
    f"- {m['files']} files, {m['bytes'] / 1e9:.2f} GB, every file verified (LFS sha256 / git blob sha1); failed: "
    f"{m['failed'] or 'none'}; finished {m['finished']}.\n"
    f"- location `{sys.argv[1]}` (read-only mount /hssd in naz_mapmad_habitat); sha256 list `_meta/sha256.txt`.\n")
EOF
    say "H1 done: $(head -c 300 "$P14/hssd/access.md" | tail -c 150 | tr '\n' ' ')"

    # --- H2: geometry + frozen sets (CPU only, no sensor) --------------------------------------------------------------
    STEP="H2 episodes"
    local pool w pids rc
    for pool in exam dev; do
        if [[ ! -f "$P14/hssd/$pool/episodes.json" ]]; then
            pids=()
            for (( w = 0; w < H2_WORKERS; w++ )); do
                dh_ python mapmad/scripts/p15b_hssd_episodes.py scenes --config "$P14_CFG" --pool "$pool" \
                    --worker "$w" --workers "$H2_WORKERS" >> "$P14/hssd/h2_${pool}_w$w.log" 2>&1 &
                pids+=($!)
            done
            rc=0
            for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
            (( rc == 0 )) || report "H2 $pool: a geometry worker failed (hssd/h2_${pool}_w*.log)"
            dh_ python mapmad/scripts/p15b_hssd_episodes.py freeze --config "$P14_CFG" --pool "$pool" \
                >> "$P14/hssd/h2_freeze.log" 2>&1
            rc=$?
            (( rc == 3 )) && hstop "H2 $pool: duplicate episode ids"
            (( rc == 0 )) || report "H2 $pool: freeze failed (hssd/h2_freeze.log)"
        fi
        say "H2 $pool: $(grep -h '^- episodes' "$P14/hssd/$pool/build_report.md" 2>/dev/null)"
    done
    python3 - "$P14/hssd" "$REPO/mapmad/configs/hssd_exam_guard.json" <<'EOF'
import json, sys
g = json.load(open(sys.argv[2]))
L = ["# HSSD pools (fixed 2026-11-10, never changed; p15b_rules.md §8)", "",
     f"- source: hssd-hab `scene_splits.yaml` @ {g['revision'][:8]} (sha256 `{g['scene_splits_sha256']}`): train / val; "
     "no test list in this revision -> exam pool = val only.",
     f"- **exam pool** ({len(g['exam_pool'])} val scenes; never rendered or driven before the final exam): " + ", ".join(g["exam_pool"]),
     f"- **dev pool** ({len(g['dev_pool'])} train scenes): " + ", ".join(g["dev_pool"])]
open(sys.argv[1] + "/pools.md", "w").write("\n".join(L) + "\n")
EOF

    # --- H3: after E1, one GPU ---------------------------------------------------------------------------------------
    STEP="H3 domain shift"
    if [[ ! -f "$P14/hssd/H3_DONE" && -f "$P14/hssd/dev/episodes.json" ]]; then
        say "H3: waiting for E1 (runs/E1_DONE) before taking a GPU"
        until [[ -f "$P14/runs/E1_DONE" ]]; do pause 300; done
        python3 "$LEDGER_PY" "$LEDGER_FILE" init H3 2.0 >> "$LOG" 2>&1 || hstop "ledger: H3 budget differs"
        local g t0 key
        g="$(wait_gpu 1)"
        say "GPU event: GPU $g taken by H3 (frames + smoke drive)"
        t0=$SECONDS
        key="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
        docker exec -d -e MAPMAD_SIDECAR_KEY="$key" -e CUDA_VISIBLE_DEVICES="$g" -e HOME=/model_cache/home \
            -e MAPMAD_P13_OWNER="$WHO" naz_mapmad_recog bash -c \
            "exec python -m mapmad_recog.server --model yoloe_ft --port $(( 5890 + g )) --config $RECOG_CONFIG --clients 4 >> $C/hssd/h3_recog_g$g.log 2>&1"
        pids=()
        for (( w = 0; w < 4; w++ )); do
            docker exec -e MAPMAD_SIDECAR_KEY="$key" -e MAPMAD_P13_OWNER="$WHO" -w /app/visualnav-transformer \
                naz_mapmad_habitat python mapmad/scripts/p15b_hssd_h3.py frames --config "$P14_CFG" --gpu "$g" \
                --recog-port $(( 5890 + g )) --worker "$w" --workers 4 >> "$P14/hssd/h3_frames_w$w.log" 2>&1 &
            pids+=($!)
        done
        local alive=1
        while (( alive )); do
            alive=0
            for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
            pause 60
            if (( (SECONDS - t0) > 3 * 3600 )); then kill_inside "p15b_hssd_h3.py"; hstop "budget: H3 frames > 1.5 x 2 GPU-h"; fi
        done
        rc=0
        for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
        kill_inside "mapmad_recog.server --model yoloe_ft --port $(( 5890 + g ))"
        (( rc == 0 )) || report "H3 frames: a worker failed (hssd/h3_frames_w*.log)"
        dh_ python mapmad/scripts/p15b_hssd_h3.py score --config "$P14_CFG" >> "$P14/hssd/h3_score.log" 2>&1 \
            || report "H3 score failed (hssd/h3_score.log)"
        python3 "$LEDGER_PY" "$LEDGER_FILE" add H3 "$(awk "BEGIN{print ($SECONDS - $t0) / 60}")" --note "frames GPU $g" >> "$LOG" 2>&1
        python3 "$LEDGER_PY" "$LEDGER_FILE" check H3 >> "$LOG" 2>&1 || hstop "budget: H3 ledger > 1.5 x 2 GPU-h"
        t0=$SECONDS
        local eps
        eps="$(python3 -c "import json,sys; print(' '.join(e['episode_id'] for e in json.load(open(sys.argv[1]))['episodes'][:20]))" "$P14/hssd/dev/episodes.json")"
        GPU="$g" TOKEN="h3smoke_$(date +%m%d_%H%M%S)" OWNER="$WHO" PORT0=5570 RPORT0=5710 RECOG=yoloe_ft PAIRS_PER_GPU=2 \
            run_limit 5400 "run_search .*--subdir hssd/h3/smoke " bash "$REPO/mapmad/scripts/run_p13_pairs.sh" --config "$P14_CFG" \
            --subdir hssd/h3/smoke --set hssd_dev --arms M21b_w4_d_am --seeds 0 --episodes $eps >> "$P14/hssd/h3_smoke.log" 2>&1 \
            || report "H3 smoke drive ended with an error (hssd/h3_smoke.log)"
        python3 "$LEDGER_PY" "$LEDGER_FILE" add H3 "$(awk "BEGIN{print ($SECONDS - $t0) / 60}")" --runs 20 --note "smoke GPU $g" >> "$LOG" 2>&1
        python3 "$LEDGER_PY" "$LEDGER_FILE" check H3 >> "$LOG" 2>&1 || hstop "budget: H3 ledger > 1.5 x 2 GPU-h"
        touch "$P14/hssd/H3_DONE"
    fi
    dx "" "export P14_OUTPUTS=/outputs/mapmad; python -m vint_train.mapmad.closed_loop.p15b_tables hssd --config $P14_CFG" \
        >> "$LOG" 2>&1 || report "HSSD status table failed"
    say "HSSD chain done: $(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['summary'])" "$P14/hssd/status.json" 2>/dev/null)"
    date '+%F %T' > "$P14/driver/HSSD_DONE.txt"
    FINISHED=1
}

main "$@"
