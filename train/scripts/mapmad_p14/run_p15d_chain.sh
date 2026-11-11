#!/bin/bash
# Phase 15d chained driver (kickoff .p15d_kickoff.md v1.0; rules p15d_rules.md). Host side, in screen p15d_chain (start
# with launch_p15d.sh). DEV POOL ONLY: every picture comes from p15d_audit.open_dev_sim (dev scenes, logged first).
#   0. pre-flight: committed code, rules sha256, GPU policy (copied once to driver/, logged), ledger steps, pytest
#      (p15d + 15b guard), weights sha256 before, exam files sha256 before (guardcheck);
#   1. A1 names (CPU workers, geometry only) + names table;
#   2. GPU part, both GPUs when free (policy): A2 thumbnails on one GPU || A4 frame pass run a then run b on the other
#      (one YOLOE server per frame run); one GPU only -> one after the other. Budgets (ledger, GPU-h): A2 0.5, A4 0.5;
#      a step is killed and the chain stops above 1.5x;
#   3. thumbnail sheets, compare (run a vs 15b, a vs b), re-score v1 twice, guardcheck, weights sha256 after.
# The labelling (thumbnails, frames), mapping v2, frame sheets, v2 / audited re-score and A5 are Part 3 (agent).
# Automatic stops -> STOP_reason.txt. The chain never writes STATUS.md (the agent's file); its state: driver/chain_status.md.
# DRY: P14_DIR=<host p15d_dry>, P14_CFG=<dry config>, P14_ALLOW_DIRTY=1, P15D_DRY="names|frames" (e.g.
# "sofa_chair,toilet|0,4"), LEDGER_STEP_OVERRIDE=P0.
set -uo pipefail

main() {
    REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
    OUT_MOUNT="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/outputs"}}{{.Source}}{{end}}{{end}}' naz_mapmad)"
    P14="${P14_DIR:-$OUT_MOUNT/mapmad/p15d_audit}"
    C="${P14/$OUT_MOUNT//outputs}"
    WHO=chain
    LOG="$P14/driver/chain.log"
    mkdir -p "$P14/driver" "$P14/checks" "$P14/tables" "$P14/_trash" "$P14/audit"
    exec 2>> "$LOG"
    export P14_LOGNAME=phase15d_log.md P14_PHASE=15d
    export P14_CFG="${P14_CFG:-/app/visualnav-transformer/mapmad/configs/p15d_audit.yaml}"
    # shellcheck source=p14_lib.sh
    source "$REPO/train/scripts/mapmad_p14/p14_lib.sh"
    WHO=chain
    export RECOG_CONFIG=/outputs/mapmad/p14b2_recog/models.yaml
    export LEDGER_FILE="$P14/driver/budget.json"
    export MAPMAD_GPU_POLICY="$P14/driver/gpu_policy.yaml"
    [[ -f "$MAPMAD_GPU_POLICY" ]] || cp "$REPO/mapmad/configs/p15b_gpu_policy.yaml" "$MAPMAD_GPU_POLICY"
    local DRY="${P15D_DRY:-}" DRY_NAMES="" DRY_FRAMES=""
    [[ -n "$DRY" ]] && { DRY_NAMES="${DRY%%|*}"; DRY_FRAMES="${DRY##*|}"; }
    local S_A2="${LEDGER_STEP_OVERRIDE:-A2}" S_A4="${LEDGER_STEP_OVERRIDE:-A4}"
    local WEIGHTS="$OUT_MOUNT/mapmad/p14b2_recog/train/ft/weights/last.pt"
    local WANT_W=93c66d287b1ae11c351364045c640eaf9d92c5432f15d825ccfc5b6850e04fd3
    FINISHED=0
    BG_PID=""
    [[ -f "$P14/STOP_reason.txt" ]] && mv "$P14/STOP_reason.txt" "$P14/driver/STOP_reason_$(date +%m%d_%H%M%S).txt"

    cstate() { { echo "# Phase 15d chain state"; echo; echo "- $(date '+%F %T'): $*"; } > "$P14/driver/chain_status.md"; }
    stop() {
        { echo "time: $(date '+%F %T')"; echo "step: ${STEP:-?}"; echo "reason: $1"
          echo "last log line: $(tail -n 1 "$LOG" 2>/dev/null)"; } > "$P14/STOP_reason.txt"
        cstate "STOPPED at ${STEP:-?}: $1"
        say "AUTOMATIC STOP: $1"
        FINISHED=1
        exit 10
    }
    on_exit() {
        local code=$?
        [[ -n "${BG_PID:-}" ]] && kill "$BG_PID" 2>/dev/null
        for pat in "p15d_audit.py" "mapmad_recog.server --model yoloe_ft --port 58[89]"; do kill_inside "$pat"; done
        if [[ $FINISHED -ne 1 ]]; then
            { echo "time: $(date '+%F %T')"; echo "step: ${STEP:-?}"; echo "exit code: $code"
              echo "last log line: $(tail -n 1 "$LOG" 2>/dev/null)"; } > "$P14/STOP_reason.txt"
            cstate "STOPPED (exit $code) at ${STEP:-?}"
            say "STOP (exit $code): see STOP_reason.txt"
        fi
    }
    trap on_exit EXIT
    trap 'exit 143' TERM INT

    ledger() { python3 "$LEDGER_PY" "$LEDGER_FILE" "$@"; }
    dh_() { docker exec -e MAPMAD_P13_OWNER="$WHO" -w /app/visualnav-transformer naz_mapmad_habitat "$@"; }
    audit() { dh_ python mapmad/scripts/p15d_audit.py "$1" --config "$P14_CFG" "${@:2}"; }
    owners() {  # owner table + one decision line (kickoff §5) before a launch
        { echo "### $(date '+%m-%d %H:%M') owner check before: $1"; nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader
          nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid --format=csv,noheader
          for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user=,pid=,etime=,comm= -p "$pid"; done
          free -h | sed -n 2p; uptime; docker ps --format '{{.Names}}'; } >> "$P14/driver/owners.log" 2>&1
        local others mode
        others="$(for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user= -p "$pid"; done | grep -v -x nazli | sort -u | tr '\n' ' ')"
        if [[ -z "$others" ]]; then mode="alone"
        elif [[ "$others" == "ollama " ]]; then mode="tolerated service only (ollama): used while idle with >= 5 GB headroom (policy)"
        else mode="other user(s) active: $others (their GPU untouched)"; fi
        say "owner check before $1: GPU users [${others:-none}] -> $mode; GPUs from the watcher + live policy check"
    }
    limit_s() {  # step -> seconds left before 1.5x of its budget (ledger total so far)
        python3 - "$LEDGER_FILE" "$1" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))["steps"][sys.argv[2]]
used = sum(e["gpu_min"] for e in d["entries"]) / 60.0
print(max(60, int((1.5 * d["budget_gpu_h"] - used) * 3600)))
EOF
    }
    gpu_job() {  # step gpu label t0 -> ledger entry + 1.5x check (writes driver/OVER_<step> on failure)
        local mins
        mins="$(awk "BEGIN{print ($SECONDS - $4) / 60}")"
        ledger add "$1" "$mins" --note "$3 GPU $2" >> "$LOG" 2>&1
        ledger check "$1" >> "$LOG" 2>&1 || touch "$P14/driver/OVER_$1"
    }

    # --- 0. pre-flight ----------------------------------------------------------------------------------------------
    STEP="0 pre-flight"
    cstate "running: $STEP"
    say "chain start (P14=$P14, CFG=$P14_CFG, dry '${DRY}')"
    python3 "$REPO/train/scripts/mapmad_p10/gpu_policy.py" show "$MAPMAD_GPU_POLICY" >> "$LOG" 2>&1
    say "gpu policy $MAPMAD_GPU_POLICY sha256 $(sha256sum "$MAPMAD_GPU_POLICY" | cut -c1-16)... (full file in chain.log)"
    if [[ -z "${P14_ALLOW_DIRTY:-}" ]] && [[ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]]; then
        stop "uncommitted changes in tracked files (launcher commit first)"
    fi
    say "code at $(git -C "$REPO" rev-parse HEAD)"
    local RULES_DIR="$OUT_MOUNT/mapmad/p15d_audit" want
    want="$(cut -d' ' -f1 "$RULES_DIR/p15d_rules.sha256")"
    [[ "$(sha256sum "$RULES_DIR/p15d_rules.md" | cut -d' ' -f1)" == "$want" ]] || stop "p15d_rules.md sha256 mismatch"
    [[ "$(sha256sum "$REPO/mapmad/configs/p15d_rules.md" | cut -d' ' -f1)" == "$want" ]] || stop "repo copy of p15d_rules.md differs"
    local k b
    for k in P0 A2 A3 A4; do
        b="$(python3 -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['p15d']['budgets_gpu_h'][sys.argv[2]])" "$REPO/mapmad/configs/p15d_audit.yaml" "$k")"
        ledger init "$k" "$b" >> "$LOG" 2>&1 || stop "ledger: step $k budget differs from the recorded one"
    done
    say "ledger: $(ledger report | tr '\n' ';')"
    docker exec -w /app/visualnav-transformer/mapmad naz_mapmad_habitat python -m pytest -q -p no:cacheprovider \
        tests/test_p15d_audit.py tests/test_p15b_exam_guard.py tests/test_p15b_h3.py -v > "$P14/checks/pytest.log" 2>&1 \
        || stop "pytest fails (checks/pytest.log)"
    [[ "$(sha256sum "$WEIGHTS" | cut -d' ' -f1)" == "$WANT_W" ]] || stop "FT weights sha256 before differs (row 6)"
    [[ -f "$P14/checks/weights_sha256_before.txt" ]] || sha256sum "$WEIGHTS" > "$P14/checks/weights_sha256_before.txt"
    audit guardcheck >> "$LOG" 2>&1 || stop "guardcheck before: a non-dev render or exam files changed (checks/guardcheck.json)"
    say "pre-flight done: pytest $(tail -n 1 "$P14/checks/pytest.log"); weights $(cut -c1-12 "$P14/checks/weights_sha256_before.txt")…; exam sha256 recorded"

    # --- 1. A1 names (CPU, geometry only) ---------------------------------------------------------------------------
    STEP="1 A1 names"
    cstate "running: $STEP"
    if [[ ! -f "$P14/audit/names.csv" ]]; then
        local pids=() w
        for (( w = 0; w < 6; w++ )); do
            audit names --worker "$w" --workers 6 >> "$P14/audit/a1_w$w.log" 2>&1 &
            pids+=($!)
        done
        local rc=0
        for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
        (( rc == 0 )) || stop "A1: a geometry worker failed (audit/a1_w*.log)"
        audit names-table >> "$LOG" 2>&1 || stop "A1 names table failed"
    fi
    say "A1 done: $(tail -n 1 "$LOG")"

    # --- 2. GPU part ------------------------------------------------------------------------------------------------
    STEP="2 GPU (A2 thumbnails, A4 frame runs)"
    cstate "waiting for GPUs: $STEP"
    local need_a2=1 need_a4=1
    [[ -f "$P14/audit/thumbs/A2_DONE" ]] && need_a2=0
    [[ -f "$P14/frames/A4_DONE" ]] && need_a4=0
    thumbs_job() {  # gpu
        local g="$1" t0=$SECONDS lim
        lim="$(limit_s "$S_A2")"
        owners "A2 thumbnails on GPU $g"
        say "GPU event: GPU $g taken by A2 thumbnails (limit ${lim} s = 1.5x budget left)"
        local extra=()
        [[ -n "$DRY_NAMES" ]] && extra=(--names "$DRY_NAMES")
        run_limit "$lim" "p15d_audit.py thumbs" docker exec -e MAPMAD_P13_OWNER="$WHO" -w /app/visualnav-transformer \
            naz_mapmad_habitat python mapmad/scripts/p15d_audit.py thumbs --config "$P14_CFG" --gpu "$g" "${extra[@]}" \
            >> "$P14/audit/a2_thumbs.log" 2>&1
        local rc=$?
        gpu_job "$S_A2" "$g" "thumbs" "$t0"
        (( rc == 0 )) && touch "$P14/audit/thumbs/A2_DONE"
        say "GPU event: GPU $g released by A2 thumbnails (exit $rc)"
        return $rc
    }
    frames_job() {  # gpu run
        local g="$1" run="$2" t0=$SECONDS lim key port=$(( 5880 + $1 ))
        lim="$(limit_s "$S_A4")"
        owners "A4 frame run $run on GPU $g"
        say "GPU event: GPU $g taken by A4 frame run $run (YOLOE server port $port; limit ${lim} s)"
        key="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
        docker exec -d -e MAPMAD_SIDECAR_KEY="$key" -e CUDA_VISIBLE_DEVICES="$g" -e HOME=/model_cache/home \
            -e MAPMAD_P13_OWNER="$WHO" naz_mapmad_recog bash -c \
            "exec python -m mapmad_recog.server --model yoloe_ft --port $port --config $RECOG_CONFIG --clients 4 >> $C/frames/recog_${run}_g$g.log 2>&1"
        local pids=() w extra=()
        [[ -n "$DRY_FRAMES" ]] && extra=(--frames "$DRY_FRAMES")
        for (( w = 0; w < 4; w++ )); do
            docker exec -e MAPMAD_SIDECAR_KEY="$key" -e MAPMAD_P13_OWNER="$WHO" -w /app/visualnav-transformer \
                naz_mapmad_habitat python mapmad/scripts/p15d_audit.py frames --config "$P14_CFG" --gpu "$g" \
                --recog-port "$port" --run "$run" --worker "$w" --workers 4 "${extra[@]}" >> "$P14/frames/run_${run}_w$w.log" 2>&1 &
            pids+=($!)
        done
        local alive=1 over=0
        while (( alive )); do
            alive=0
            for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
            (( alive )) && pause 30
            if (( SECONDS - t0 > lim )); then kill_inside "p15d_audit.py frames"; over=1; fi
        done
        local rc=0
        for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
        kill_inside "mapmad_recog.server --model yoloe_ft --port $port"
        gpu_job "$S_A4" "$g" "frames run $run" "$t0"
        (( over )) && touch "$P14/driver/OVER_$S_A4"
        say "GPU event: GPU $g released by A4 frame run $run (exit $rc)"
        return $rc
    }
    a4_both() { frames_job "$1" a || return 1; frames_job "$1" b || return 1; touch "$P14/frames/A4_DONE"; }
    mkdir -p "$P14/frames" "$P14/audit/thumbs"
    if (( need_a2 || need_a4 )); then
        local gs g1 g2 p2="" p4="" r2=0 r4=0
        until gs="$(usable_now)"; [[ -n "$gs" ]]; do pause "$CHECK_S"; done
        read -r g1 g2 <<< "$gs"
        say "GPU decision: usable now [$gs] -> A4 on GPU $g1${g2:+, A2 on GPU $g2 in parallel}"
        if (( need_a4 )); then a4_both "$g1" & p4=$!; fi
        if (( need_a2 )); then
            if [[ -n "${g2:-}" ]]; then thumbs_job "$g2" & p2=$!
            else [[ -n "$p4" ]] && { wait "$p4"; r4=$?; p4=""; }; thumbs_job "$g1" & p2=$!; fi
        fi
        [[ -n "$p4" ]] && { wait "$p4"; r4=$?; }
        [[ -n "$p2" ]] && { wait "$p2"; r2=$?; }
        [[ -f "$P14/driver/OVER_$S_A2" ]] && stop "budget: $S_A2 ledger > 1.5x"
        [[ -f "$P14/driver/OVER_$S_A4" ]] && stop "budget: $S_A4 ledger > 1.5x"
        (( r2 == 0 )) || stop "A2 thumbnails failed (audit/a2_thumbs.log)"
        (( r4 == 0 )) || stop "A4 frame runs failed (frames/run_*_w*.log)"
    fi
    say "GPU part done: $(ledger report | tr '\n' ';')"

    # --- 3. CPU checks ----------------------------------------------------------------------------------------------
    STEP="3 checks"
    cstate "running: $STEP"
    audit thumb-sheets >> "$LOG" 2>&1 || stop "thumbnail sheets failed"
    audit compare >> "$LOG" 2>&1 || stop "compare failed"
    if [[ -z "$DRY" ]]; then
        audit rescore >> "$LOG" 2>&1 || stop "re-score v1 failed"
        audit rescore --check >> "$LOG" 2>&1 || stop "determinism: re-score twice differs (row 5)"
        audit rescore --run b >> "$LOG" 2>&1 || stop "re-score of run b failed"
    fi
    audit guardcheck >> "$LOG" 2>&1 || stop "contamination: a non-dev render or exam files changed (row 4)"
    sha256sum "$WEIGHTS" > "$P14/checks/weights_sha256_after.txt"
    [[ "$(cut -d' ' -f1 "$P14/checks/weights_sha256_after.txt")" == "$WANT_W" ]] || stop "FT weights sha256 after differs (row 6)"
    say "checks done: compare $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: v.get('n_differing') for k, v in d.items()})" "$P14/checks/compare.json"); guard $(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['pass'])" "$P14/checks/guardcheck.json")"
    date '+%F %T' > "$P14/driver/CHAIN_DONE.txt"
    cstate "DONE (Part 2); Part 3 = labelling, mapping v2, frame sheets, v2 / audited re-score, A5"
    say "chain done"
    FINISHED=1
}

main "$@"
