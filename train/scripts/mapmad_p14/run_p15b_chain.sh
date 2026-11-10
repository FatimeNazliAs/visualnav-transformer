#!/bin/bash
# Phase 15b chained driver, E1 part (kickoff .p15b_kickoff.md v1.0; rules p15b_rules.md). Host side, in screen
# p15b_chain (start with launch_p15b.sh). Steps (every one resumes; budgets in GPU-hours = wall x GPUs, counted in
# the ledger driver/budget.json that survives relaunches; stop above 1.5x a step's budget):
#   0. pre-flight: committed code, rules sha256, the GPU policy file (copied once to driver/gpu_policy.yaml, logged at
#      every start), ledger steps, pytest of the ledger / policy / guard tests (records), weights sha256, contamination;
#   1. D0: C0 reproduction (M21b, N x 2 p13d episodes, CARE off) on every usable GPU not yet reproduced -> row 5;
#   2. determinism (row 8): one E1 episode twice on one GPU;
#   3. E1: P* + CARE, 219 eps x 3 network arms, on the reproduced GPUs; OOM crash records -> _trash + one re-run +
#      one pair less (GPU policy `oom`); crash rate counts only crashes that stay;
#   4. S1 + T: fairness, contamination, sha256 after, ledger check, tables (cells, symptoms, video pick), G15b draft.
# The HSSD steps (H1-H3) run in their own screen p15b_hssd (run_p15b_hssd.sh), CPU first, H3 after E1 on the GPUs.
# Automatic stops -> STOP_reason.txt, STATUS.md STOPPED. Progress watchdog: closed_loop's SILENT_S (30 min).
# DRY (never results): P14_DIR=<host p15b_dry/chain>, P14_CFG=<dry config>, P14_ALLOW_DIRTY=1, P14_GPUS="<g>",
# P14_EPISODES="<ids>", P15B_DRY=1, CL_CHECK_S=30, SILENT_S=600.
set -uo pipefail

main() {
    REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
    OUT_MOUNT="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/outputs"}}{{.Source}}{{end}}{{end}}' naz_mapmad)"
    P14="${P14_DIR:-$OUT_MOUNT/mapmad/p15b_care}"
    C="${P14/$OUT_MOUNT//outputs}"
    WHO=chain
    LOG="$P14/driver/chain.log"
    mkdir -p "$P14/driver" "$P14/checks" "$P14/tables" "$P14/_trash"
    exec 2>> "$LOG"
    export P14_LOGNAME=phase15b_log.md P14_PHASE=15b
    export P14_PASTE="continue Phase 15b: read STATUS.md and the chain log, then finish the tables, the G15b table and the summary, and close the gate if the must-pass rows pass"
    export P14_CFG="${P14_CFG:-/app/visualnav-transformer/mapmad/configs/p15b_care.yaml}"
    # shellcheck source=p14_lib.sh
    source "$REPO/train/scripts/mapmad_p14/p14_lib.sh"
    export P14_OUTPUTS="$OUT_MOUNT/mapmad" P14_EPISODES="${P14_EPISODES:-}" CL_UNIT_DIV=1  # budgets: wall x GPUs
    export RECOG_CONFIG=/outputs/mapmad/p14b2_recog/models.yaml  # the FT detector's sidecar entry (sha256 checked)
    local DRY="${P15B_DRY:-}"
    export LEDGER_FILE="$P14/driver/budget.json"
    export MAPMAD_GPU_POLICY="$P14/driver/gpu_policy.yaml"
    [[ -f "$MAPMAD_GPU_POLICY" ]] || cp "$REPO/mapmad/configs/p15b_gpu_policy.yaml" "$MAPMAD_GPU_POLICY"
    PAIRS_PER_GPU="$(python3 "$REPO/train/scripts/mapmad_p10/gpu_policy.py" get "$MAPMAD_GPU_POLICY" placement.pairs_per_gpu)"
    export PAIRS_PER_GPU="${P15B_PAIRS:-$PAIRS_PER_GPU}"
    FINISHED=0
    BG_PID=""
    [[ -f "$P14/STOP_reason.txt" ]] && mv "$P14/STOP_reason.txt" "$P14/driver/STOP_reason_$(date +%m%d_%H%M%S).txt"

    stop() {  # reason [question] -> automatic stop
        { echo "time: $(date '+%F %T')"; echo "step: ${STEP:-?}"; echo "reason: $1"
          echo "question: ${2:-how to go on? (recommended: read the log, fix, relaunch: every step resumes)}"
          echo "last log line: $(tail -n 1 "$LOG" 2>/dev/null)"; } > "$P14/STOP_reason.txt"
        status step="${STEP:-?}" reason="$1" error="$1" --state STOPPED
        say "AUTOMATIC STOP: $1"
        FINISHED=1
        exit 10
    }
    on_exit() {
        local code=$?
        [[ -n "${BG_PID:-}" ]] && kill "$BG_PID" 2>/dev/null
        for pat in "run_search" "sidecar_server" "mapmad_recog.server" "p15b_tables" "p15b_checks"; do
            kill_inside "$pat"; done  # our own processes only (patterns of this chain)
        if [[ $FINISHED -ne 1 ]]; then
            { echo "time: $(date '+%F %T')"; echo "step: ${STEP:-?}"; echo "exit code: $code"
              echo "question: relaunch launch_p15b.sh after reading driver/chain.log? (recommended: yes, it resumes)"
              echo "last log line: $(tail -n 1 "$LOG" 2>/dev/null)"; } > "$P14/STOP_reason.txt"
            status reason="driver exit $code" error="driver exit $code" --state STOPPED
            say "STOP (exit $code): see STOP_reason.txt"
        fi
    }
    trap on_exit EXIT
    trap 'exit 143' TERM INT

    plan() { python3 "$SCRIPTS/p14_plan.py" "$HCFG" "$@"; }
    ledger() { python3 "$LEDGER_PY" "$LEDGER_FILE" "$@"; }
    dxe() { dx "$1" "export P14_EPISODES='$P14_EPISODES' P14_OUTPUTS=/outputs/mapmad; ${*:2}"; }
    owners() {  # owner table + one decision line (kickoff §5) before a launch
        { echo "### $(date '+%m-%d %H:%M') owner check before: $1"; nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader
          nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid --format=csv,noheader
          for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user=,pid=,etime=,comm= -p "$pid"; done
          free -h | sed -n 2p; uptime; docker ps --format '{{.Names}}'; ps -eo user --no-headers | sort | uniq -c | tr '\n' ' '; echo; } \
          >> "$P14/driver/owners.log" 2>&1
        local others mode
        others="$(for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user= -p "$pid"; done | grep -v -x nazli | sort -u | tr '\n' ' ')"
        if [[ -z "$others" ]]; then mode="Alone (both GPUs, <= 26 CPU threads)"
        elif [[ "$others" == "ollama " ]]; then mode="tolerated service only (ollama): used while idle with >= 5 GB headroom (policy)"
        elif [[ "$others" == *koray* ]]; then mode="Koray active (his GPU untouched, <= 8 workers)"
        else mode="other user(s) active: $others (their GPU untouched)"; fi
        say "owner check before $1: GPU users [${others:-none}] -> $mode; free GPUs by the watcher + policy; <= $PAIRS_PER_GPU pairs per GPU"
    }
    triage() {  # subdir arms... -> OOM crash records to _trash (one re-run each); prints "moved N recurring M"
        python3 "$SCRIPTS/p15b_oom.py" "$P14/$1" "$P14/_trash/oom_$(date +%m%d)" "$P14/driver/oom_seen.json" "${@:2}"
    }

    # --- 0. pre-flight ----------------------------------------------------------------------------------------------
    STEP="0 pre-flight"
    status --reset step="$STEP" started="$(date '+%a %d %b %H:%M')" mode="see owner checks" --state RUNNING
    say "chain start (P14=$P14, CFG=$CFG, pairs/GPU <= $PAIRS_PER_GPU, episodes '${P14_EPISODES}')"
    python3 "$REPO/train/scripts/mapmad_p10/gpu_policy.py" show "$MAPMAD_GPU_POLICY" >> "$LOG" 2>&1
    say "gpu policy $MAPMAD_GPU_POLICY sha256 $(sha256sum "$MAPMAD_GPU_POLICY" | cut -c1-16)... (full file in chain.log)"
    if [[ -z "${P14_ALLOW_DIRTY:-}" ]] && [[ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]]; then
        stop "uncommitted changes in tracked files (launcher commit first)"
    fi
    say "code at $(git -C "$REPO" rev-parse HEAD)"
    local want
    want="$(cut -d' ' -f1 "$OUT_MOUNT/mapmad/p15b_care/p15b_rules.sha256")"
    [[ "$(sha256sum "$OUT_MOUNT/mapmad/p15b_care/p15b_rules.md" | cut -d' ' -f1)" == "$want" ]] || stop "p15b_rules.md sha256 mismatch"
    [[ "$(sha256sum "$REPO/mapmad/configs/p15b_rules.md" | cut -d' ' -f1)" == "$want" ]] || stop "repo copy of p15b_rules.md differs"
    [[ -f "$P14/P12_DEV_CHOICES.json" ]] || cp -p "$OUT_MOUNT/mapmad/p14a_finish/P12_DEV_CHOICES.json" "$P14/"
    local k b
    for k in D0 E1; do
        b="$(python3 -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['p15b']['budgets_gpu_h'][sys.argv[2]])" "$REPO/mapmad/configs/p15b_care.yaml" "$k")"
        ledger init "$k" "$b" >> "$LOG" 2>&1 || stop "ledger: step $k budget differs from the recorded one"
    done
    say "ledger: $(ledger report | tr '\n' ';')"
    run_bg dx "" "python -m pytest -q -p no:cacheprovider vint_train/mapmad/tests/test_p15b_driver.py vint_train/mapmad/tests/test_p10_driver.py -v" \
        > "$P14/checks/pytest_driver.log" 2>&1 || stop "ledger / GPU policy unit tests fail (checks/pytest_driver.log; gate row 4)"
    docker exec -w /app/visualnav-transformer/mapmad naz_mapmad_habitat python -m pytest -q -p no:cacheprovider \
        tests/test_p15b_exam_guard.py -v > "$P14/checks/pytest_guard.log" 2>&1 || stop "exam guard tests fail (checks/pytest_guard.log; gate row 6)"
    [[ -f "$P14/checks/sha256_before.json" ]] || run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15b_checks sha --config $CFG --tag before" \
        >> "$P14/driver/checks.log" 2>&1 || stop "checkpoint / detector sha256 mismatch (checks/checks.json)"
    run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15b_checks contamination --config $CFG --pytest-log $C/checks/pytest_guard.log" \
        >> "$P14/driver/checks.log" 2>&1 || stop "contamination: a run outside the practice set, an exam set in the config or an HSSD exam scene"
    say "pre-flight done: $(tail -n 2 "$P14/driver/checks.log" | tr '\n' ' ')"

    # --- 1. D0: C0 reproduction on every usable GPU not yet reproduced -------------------------------------------------
    local label subdir set recog seeds arms_s n eps g gs t0 done_g=""
    STEP="1 D0 C0 reproduction"
    status step="$STEP" --state WAITING
    for g in 0 1; do [[ -f "$P14/checks/repro_ok_g$g" ]] && done_g="$done_g $g"; done
    if [[ -z "$done_g" ]]; then
        owners "D0"
        until gs="$(usable_now)"; [[ -n "$gs" ]]; do pause "$CHECK_S"; done
        status gpus="$gs" --state RUNNING
        for g in $gs; do
            t0=$SECONDS
            if [[ -z "$DRY" ]]; then
                while IFS='|' read -r label subdir set recog seeds arms_s n eps; do
                    [[ "$label" == repro_g${g}_* ]] || continue
                    [[ -n "$eps" ]] || stop "$label: no 14b-2 run on GPU $g to reproduce"
                    say "GPU event: GPU $g for $label ($eps)"
                    GPU="$g" TOKEN="${label}_$(date +%m%d_%H%M%S)" OWNER="$WHO" PORT0=5560 RPORT0=5700 RECOG=yoloe_ft PAIRS_PER_GPU=1 \
                        run_limit 3600 "run_search .*--subdir $subdir " bash "$REPO/mapmad/scripts/run_p13_pairs.sh" --config "$CFG" \
                        --subdir "$subdir" --set "$set" --arms $arms_s --seeds 0 --episodes $eps >> "$P14/driver/${label}.log" 2>&1 \
                        || stop "reproduction runs $label failed (driver/${label}.log)"
                done < <(plan calls repro)
                run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15b_checks repro --config $CFG --gpus $g" >> "$P14/driver/checks.log" 2>&1 \
                    || stop "C0 reproduction on GPU $g NOT byte-identical (gate row 5; checks/checks.json)" "investigate the CARE plumbing with the switch off? (recommended: yes)"
            else
                say "DRY: reproduction skipped on GPU $g (the real chain reproduces)"
            fi
            ledger add D0 "$(awk "BEGIN{print ($SECONDS - $t0) / 60}")" --runs 4 --note "repro GPU $g" >> "$LOG" 2>&1
            ledger check D0 >> "$LOG" 2>&1 || stop "budget: D0 ledger > 1.5 x 0.5 GPU-h"
            touch "$P14/checks/repro_ok_g$g"
            done_g="$done_g $g"
            say "D0: GPU $g reproduced ($(( (SECONDS - t0) / 60 )) min); ledger D0 $(ledger total D0) GPU-min"
        done
    fi
    done_g="$(echo $done_g)"

    # --- 2. determinism (row 8) -----------------------------------------------------------------------------------------
    if [[ ! -f "$P14/checks/det_ok" ]]; then
        STEP="2 determinism (row 8, E1)"
        status step="$STEP" --state WAITING
        owners "determinism"
        g="$(wait_gpu $done_g)"
        status gpus="$g" --state RUNNING
        local x
        for x in a b; do
            while IFS='|' read -r label subdir set recog seeds arms_s n eps; do
                [[ "$label" == "det_$x" ]] || continue
                t0=$SECONDS
                GPU="$g" TOKEN="${label}_$(date +%m%d_%H%M%S)" OWNER="$WHO" PORT0=5560 RPORT0=5700 RECOG=yoloe_ft PAIRS_PER_GPU=1 \
                    run_limit 3600 "run_search .*--subdir $subdir " bash "$REPO/mapmad/scripts/run_p13_pairs.sh" --config "$CFG" \
                    --subdir "$subdir" --set "$set" --arms $arms_s --seeds 0 --episodes $eps >> "$P14/driver/${label}.log" 2>&1 \
                    || stop "determinism run $label failed (driver/${label}.log)"
                ledger add E1 "$(awk "BEGIN{print ($SECONDS - $t0) / 60}")" --runs 1 --note "det_$x GPU $g" >> "$LOG" 2>&1
            done < <(plan calls det)
        done
        run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15b_checks det --config $CFG" >> "$P14/driver/checks.log" 2>&1 \
            || stop "determinism mismatch on the same GPU with CARE (gate row 8; checks/checks.json)"
        touch "$P14/checks/det_ok"
    fi

    # --- 3. E1: P* + CARE -----------------------------------------------------------------------------------------------
    if [[ ! -f "$P14/runs/E1_DONE" ]]; then
        STEP="3 E1 P* + CARE"
        status step="$STEP" --state RUNNING
        local code tri moved rec cut
        while IFS='|' read -r label subdir set recog seeds arms_s n eps; do
            while true; do
                owners "$label"
                LEDGER_STEP=E1 CL_ONLY_GPUS="$done_g" CL_EP_PREFIX="${set}-" CL_EXTRA="${P14_EPISODES:+--episodes $P14_EPISODES}" \
                    closed_loop "$label" "$subdir" "$set" "$n" "$(( 9 * 3600 ))" yoloe_ft "0" $arms_s
                code=$?
                (( code == 1 )) && stop "budget: E1 ledger > 1.5 x 6 GPU-h (all launches)"
                (( code == 2 )) && stop "$label: runners exit without progress (driver/${label}_gpu*.log)"
                (( code == 3 )) && stop "$label: recogniser server down after 3 restarts"
                tri="$(triage "$subdir" $arms_s)"
                read -r _ moved _ rec <<< "$tri"
                if (( moved > 0 )); then
                    cut=$(( $(cat "$P14/driver/pairs_cut" 2>/dev/null || echo 0) + 1 ))
                    echo "$cut" > "$P14/driver/pairs_cut"
                    say "OOM: $moved crash record(s) of $label moved to _trash (one re-run each); pairs per GPU cut $cut (policy oom)"
                    echo "OOM $label moved $moved cut $cut $(date '+%F %T')" >> "$P14/driver/fallbacks.txt"
                    continue
                fi
                crash_rate_ok "$subdir" "$n" $arms_s || stop "$label: crash rate > 1% (recurring crashes: $rec)"
                break
            done
        done < <(plan calls e1)
        mkdir -p "$P14/runs"; ledger total E1 > "$P14/runs/E1_DONE"
        say "E1 done: ledger E1 $(ledger total E1) GPU-min"
    fi

    # --- 4. S1 + T: checks, tables, gate draft --------------------------------------------------------------------------
    STEP="4 checks + tables"
    status step="$STEP" --state RUNNING
    local rg=() f  # gate row 5 over EVERY reproduced GPU (the per-GPU D0 calls each overwrite the 'repro' record)
    for f in "$P14"/checks/repro_ok_g*; do [[ -e "$f" ]] && rg+=("${f##*_g}"); done
    (( ${#rg[@]} )) && { run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15b_checks repro --config $CFG --gpus ${rg[*]}" \
        >> "$P14/driver/checks.log" 2>&1 || stop "C0 reproduction check over all GPUs failed (gate row 5)"; }
    run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15b_checks fairness --config $CFG" >> "$P14/driver/checks.log" 2>&1 \
        || stop "fairness check failed (gate row 7; checks/checks.json)"
    run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15b_checks contamination --config $CFG --pytest-log $C/checks/pytest_guard.log" \
        >> "$P14/driver/checks.log" 2>&1 || stop "contamination check failed (gate row 6)"
    run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15b_checks sha --config $CFG --tag after" >> "$P14/driver/checks.log" 2>&1 \
        || stop "weights sha256 changed during the phase (gate row 7)"
    run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15b_checks ledger --config $CFG --pytest-log $C/checks/pytest_driver.log" \
        >> "$P14/driver/checks.log" 2>&1 || stop "ledger / policy check failed (gate row 4)"
    run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15b_tables cells --config $CFG" >> "$P14/driver/tables.log" 2>&1 \
        || stop "tables failed (driver/tables.log)"
    run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15b_tables gate --config $CFG" >> "$P14/driver/tables.log" 2>&1 \
        || say "gate draft failed (report only; Part 3 redoes it)"
    STEP="CHAIN DONE"
    date '+%F %T' > "$P14/driver/CHAIN_DONE.txt"
    status step="$STEP" --state "CHAIN DONE"
    say "CHAIN DONE: tables/cells.md, tables/symptoms.md, checks/checks.md; ledger $(ledger report | tr '\n' ';'); Part 3 next"
    FINISHED=1
}

main "$@"
