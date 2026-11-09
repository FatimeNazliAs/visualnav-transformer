#!/bin/bash
# Phase 15a chained driver (kickoff .p15a_kickoff.md v1.0; rules p15a_rules.md). Host side, in screen p15a_chain (start
# with launch_p15a.sh). Steps (every one resumes; budgets in GPU-hours = wall time x GPUs, one unit):
#   0. pre-flight: committed code, rules sha256, P12_DEV_CHOICES, weights sha256 (incl. Qwen3-VL files), contamination;
#   1. D0: C0 reproduction (M21b, N x 2 p13d episodes on each usable GPU, every new switch off) + replay-bench refactor
#      check (p14b_replay.py on 2 runs 14b-2 replayed on that GPU) -> gate row 5;
#   2. R1: VLM variant pick on half A by replay (p15a_vlm_replay.py; one Qwen3-VL server per GPU) -> VLM_PICK.json;
#   3. D1: C0's F runs (F_d) + C1 (P* + F1-med), 219 eps x 4 arms;
#   4. determinism (row 8): one p13d episode with the VLM check, 3x on one GPU (cache off, off, on);
#   5. D2: C2 (P* + VLM check): network arms first, then F (budget cut -> F "not run");
#   6. D3: C3 only if C1 and C2 both pass the keep rule;
#   7. X1: 15c v3 diagnosis (sample, render, diagnose; after D3 when one GPU only);
#   8. T: fairness, contamination, sha256 after, tables, draft G15a -> CHAIN DONE.
# Automatic stops -> STOP_reason.txt, STATUS.md STOPPED, wait. Progress watchdog: closed_loop's SILENT_S (30 min).
# DRY (never results): P14_DIR=<host p15a_dry/chain>, P14_CFG=<dry config>, P14_ALLOW_DIRTY=1, P14_GPUS="1",
# P14_EPISODES="<ids>", P15A_DRY=1, P15A_SKIP_REPRO=1, P15A_FORCE_C3=1, CL_CHECK_S=30, SILENT_S=600.
set -uo pipefail

main() {
    REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
    OUT_MOUNT="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/outputs"}}{{.Source}}{{end}}{{end}}' naz_mapmad)"
    P14="${P14_DIR:-$OUT_MOUNT/mapmad/p15a_stop}"
    C="${P14/$OUT_MOUNT//outputs}"
    WHO=chain
    LOG="$P14/driver/chain.log"
    mkdir -p "$P14/driver" "$P14/checks" "$P14/vlm" "$P14/tables" "$P14/v3diag"
    exec 2>> "$LOG"
    export P14_LOGNAME=phase15a_log.md P14_PHASE=15a
    export P14_PASTE="continue Phase 15a: read STATUS.md and the chain log, then finish the tables, the G15a table and the summary, and close the gate if the must-pass rows pass"
    export P14_CFG="${P14_CFG:-/app/visualnav-transformer/mapmad/configs/p15a_stop.yaml}"
    # shellcheck source=p14_lib.sh
    source "$REPO/train/scripts/mapmad_p14/p14_lib.sh"
    export P14_OUTPUTS="$OUT_MOUNT/mapmad" P14_EPISODES="${P14_EPISODES:-}" CL_UNIT_DIV=1  # budgets: wall x GPUs
    export RECOG_CONFIG=/outputs/mapmad/p14b2_recog/models.yaml  # the FT detector's sidecar entry (sha256 checked)
    local DRY="${P15A_DRY:-}"
    local D0_S=$(( 3 * 3600 / 4 ))   # D0 <= 0.5 GPU-h (stop > 1.5x)
    local R1_S=$(( 3 * 3600 ))       # R1 <= 2 GPU-h replay (stop > 1.5x)
    local C0F_S=$(( 9 * 3600 / 4 ))  # C0's F runs (Decision: own line, <= 1.5 GPU-h; stop > 1.5x)
    local D1_S=$(( 9 * 3600 ))       # D1 = C1 <= 6 GPU-h (stop > 1.5x)
    local D2_S=$(( 12 * 3600 ))      # D2 <= 8 GPU-h (stop > 1.5x; F cut first)
    local D3_S=$(( 12 * 3600 ))      # D3 <= 8 GPU-h (stop > 1.5x)
    local X1_S=$(( 3 * 3600 / 2 ))   # X1 <= 1 GPU-h (stop > 1.5x)
    export PAIRS_PER_GPU="${P15A_PAIRS:-4}"
    local VLM_PAIRS="${P15A_VLM_PAIRS:-3}"  # DRY: 4 pairs + Qwen3-VL peaked at 23.3 of 24.5 GB -> 3 pairs (~2 GB headroom)
    FINISHED=0
    BG_PID=""
    [[ -f "$P14/STOP_reason.txt" ]] && mv "$P14/STOP_reason.txt" "$P14/driver/STOP_reason_$(date +%m%d_%H%M%S).txt"

    stop() {  # reason [question] -> automatic stop; waits for Naz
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
        for pat in "run_search" "sidecar_server" "mapmad_recog.server" "p14b_replay.py" "p15a_vlm_replay.py" \
                   "p15a_v3_states.py" "p15a_v3diag" "p15a_tables" "p15a_checks"; do
            kill_inside "$pat"; done  # our own processes only (patterns of this chain)
        if [[ $FINISHED -ne 1 ]]; then
            { echo "time: $(date '+%F %T')"; echo "step: ${STEP:-?}"; echo "exit code: $code"
              echo "question: relaunch launch_p15a.sh after reading driver/chain.log? (recommended: yes, it resumes)"
              echo "last log line: $(tail -n 1 "$LOG" 2>/dev/null)"; } > "$P14/STOP_reason.txt"
            status reason="driver exit $code" error="driver exit $code" --state STOPPED
            say "STOP (exit $code): see STOP_reason.txt"
        fi
    }
    trap on_exit EXIT
    trap 'exit 143' TERM INT

    plan() { python3 "$SCRIPTS/p14_plan.py" "$HCFG" "$@"; }
    fallback() { status fallback="$1"; say "FALLBACK: $1"; echo "$1" >> "$P14/driver/fallbacks.txt"; }
    dxe() { dx "$1" "export P14_EPISODES='$P14_EPISODES' P14_OUTPUTS=/outputs/mapmad; ${*:2}"; }
    dh_g() { docker exec -e MAPMAD_P13_OWNER="$WHO" -e P14_EPISODES="$P14_EPISODES" -w /app/visualnav-transformer naz_mapmad_habitat bash -lc "$*"; }
    owners() {  # owner table + one decision line (kickoff §5) before a launch
        { echo "### $(date '+%m-%d %H:%M') owner check before: $1"; nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid --format=csv,noheader
          for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user=,pid=,etime=,comm= -p "$pid"; done
          free -h | sed -n 2p; uptime; docker ps --format '{{.Names}}'; ps -eo user --no-headers | sort | uniq -c | tr '\n' ' '; echo; } \
          >> "$P14/driver/owners.log" 2>&1
        local others mode
        others="$(for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user= -p "$pid"; done | grep -v -x nazli | sort -u | tr '\n' ' ')"
        if [[ -z "$others" ]]; then mode="Alone (both GPUs, <= 26 CPU threads)"
        elif [[ "$others" == "koray " ]]; then mode="Koray active (his GPU untouched, <= 8 workers)"
        else mode="other user(s) active: $others (their GPU untouched; note in STATUS.md)"; fi
        say "owner check before $1: GPU users [${others:-none}] -> $mode; free GPUs by the watcher; $PAIRS_PER_GPU pairs per GPU"
    }
    one_gpu() {  # -> 1 when only one GPU is usable for us right now (kickoff fallback: everything sequential)
        local n; n=$(echo $(free_for) | wc -w); (( n <= 1 )) && echo 1 || echo 0
    }

    # --- 0. pre-flight ----------------------------------------------------------------------------------------------
    STEP="0 pre-flight"
    status --reset step="$STEP" started="$(date '+%a %d %b %H:%M')" mode="see owner checks" --state RUNNING
    say "chain start (P14=$P14, CFG=$CFG, pairs/GPU $PAIRS_PER_GPU (VLM cells $VLM_PAIRS), episodes '${P14_EPISODES}')"
    if [[ -z "${P14_ALLOW_DIRTY:-}" ]] && [[ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]]; then
        stop "uncommitted changes in tracked files (launcher commit first)"
    fi
    say "code at $(git -C "$REPO" rev-parse HEAD)"
    local RULES="$OUT_MOUNT/mapmad/p15a_stop/p15a_rules.md" want
    want="$(cut -d' ' -f1 "$OUT_MOUNT/mapmad/p15a_stop/p15a_rules.sha256")"
    [[ "$(sha256sum "$RULES" | cut -d' ' -f1)" == "$want" ]] || stop "p15a_rules.md sha256 mismatch"
    [[ "$(sha256sum "$REPO/mapmad/configs/p15a_rules.md" | cut -d' ' -f1)" == "$want" ]] || stop "repo copy of p15a_rules.md differs"
    [[ -f "$P14/P12_DEV_CHOICES.json" ]] || cp -p "$OUT_MOUNT/mapmad/p14a_finish/P12_DEV_CHOICES.json" "$P14/"
    if [[ ! -f "$P14/checks/qwen_sha256.txt" ]]; then  # the Qwen3-VL weight files (14a's revision) in the model cache
        docker exec naz_mapmad_recog bash -c "cd /model_cache/hf/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b && sha256sum \$(ls *.safetensors | sort)" \
            > "$P14/checks/qwen_sha256.txt" 2>> "$LOG" || stop "Qwen3-VL weights not in the model cache (kickoff fallback: C2 / C3 cannot run)"
    fi
    [[ -s "$P14/checks/qwen_sha256.txt" ]] || stop "Qwen3-VL weight sha256 file empty"
    [[ -f "$P14/checks/sha256_before.json" ]] || run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15a_checks sha --config $CFG --tag before" \
        >> "$P14/driver/checks.log" 2>&1 || stop "checkpoint / detector sha256 mismatch (checks/checks.json)"
    run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15a_checks contamination --config $CFG" >> "$P14/driver/checks.log" 2>&1 \
        || stop "contamination: a run outside the practice set or an exam set in the config (checks/checks.json)"
    say "pre-flight done: $(tail -n 2 "$P14/driver/checks.log" | tr '\n' ' ')"

    # --- 1. D0: C0 reproduction + replay-bench refactor check ---------------------------------------------------------
    local label subdir set recog seeds arms_s n eps g gs t0
    if [[ ! -f "$P14/checks/repro_ok" ]]; then
        STEP="1 D0 C0 reproduction"
        status step="$STEP" --state WAITING
        owners "D0"
        until gs="$(usable_now)"; [[ -n "$gs" ]]; do pause "$CHECK_S"; done
        status gpus="$gs" --state RUNNING
        t0=$SECONDS
        for g in $gs; do
            while IFS='|' read -r label subdir set recog seeds arms_s n eps; do
                [[ "$label" == repro_g${g}_* ]] || continue
                [[ -n "${P15A_SKIP_REPRO:-}" ]] && { say "DRY: $label skipped (the real chain reproduces)"; continue; }
                [[ -n "$eps" ]] || stop "$label: no 14b-2 run on GPU $g to reproduce"
                say "GPU event: GPU $g for $label ($eps)"
                GPU="$g" TOKEN="${label}_$(date +%m%d_%H%M%S)" OWNER="$WHO" PORT0=5560 RPORT0=5700 RECOG=yoloe_ft PAIRS_PER_GPU=1 \
                    run_limit 3600 "run_search .*--subdir $subdir " bash "$REPO/mapmad/scripts/run_p13_pairs.sh" --config "$CFG" \
                    --subdir "$subdir" --set "$set" --arms $arms_s --seeds 0 --episodes $eps >> "$P14/driver/${label}.log" 2>&1 \
                    || stop "reproduction runs $label failed (driver/${label}.log)"
            done < <(plan calls repro)
            if [[ ! -f "$P14/checks/bench_ok_g$g" ]]; then  # replay bench (F1-med refactor): 2 runs 14b-2 replayed on GPU 1
                local bkey; bkey="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
                docker exec -d -e MAPMAD_SIDECAR_KEY="$bkey" -e CUDA_VISIBLE_DEVICES="$g" -e HOME=/model_cache/home \
                    -e MAPMAD_P13_OWNER="$WHO" naz_mapmad_recog bash -c \
                    "exec python -m mapmad_recog.server --model yoloe_ft --port $(( 5880 + g )) --config $RECOG_CONFIG --text-reuse-out $C/checks/bench_text_reuse_g$g.json >> $C/driver/bench_recog_g$g.log 2>&1"
                local beps="p13d-1LXtFkjw3qL-tv_monitor-1145 p13d-5LpN3gDmAk7-sofa-387"
                [[ $g == 0 ]] && beps="$(python3 -c "
import json; print(' '.join(json.loads(l)['run'].split('__')[0] for l in open('$OUT_MOUNT/mapmad/p14b2_recog/driver/r3_yoloe_ft_g0_s0.log').read().splitlines()[:2] if l.startswith('{')))")"
                run_limit 3600 "p14b_replay.py" docker exec -e MAPMAD_SIDECAR_KEY="$bkey" -e MAPMAD_P13_OWNER="$WHO" -e OMP_NUM_THREADS=2 \
                    -w /app/visualnav-transformer naz_mapmad_habitat python mapmad/scripts/p14b_replay.py \
                    --config /app/visualnav-transformer/mapmad/configs/p14b2_recog.yaml --subdir runs/baseline --arms M21b \
                    --gpu "$g" --recog-port $(( 5880 + g )) --episodes $beps --detector yoloe_ft --det-threshold 0.05 \
                    --det-p99 0.9706774163246155 --out "$C/checks/bench_replay" >> "$P14/driver/bench_g$g.log" 2>&1 \
                    || stop "replay bench re-run failed (driver/bench_g$g.log)"
                kill_inside "mapmad_recog.server --model yoloe_ft --port $(( 5880 + g ))"
                touch "$P14/checks/bench_ok_g$g"
            fi
        done
        (( SECONDS - t0 <= D0_S )) || stop "budget: D0 took $(( (SECONDS - t0) / 60 )) min > 1.5 x 0.5 GPU-h"
        [[ -n "${P15A_SKIP_REPRO:-}" ]] || run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15a_checks repro --config $CFG --gpus $gs" >> "$P14/driver/checks.log" 2>&1 \
            || stop "C0 reproduction NOT byte-identical (gate row 5; checks/checks.json)" "investigate the new code with switches off? (recommended: yes)"
        run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15a_checks bench --config $CFG" >> "$P14/driver/checks.log" 2>&1 \
            || stop "replay bench F1-med output changed by the refactor (gate row 5; checks/checks.json)"
        echo "$gs $(( SECONDS - t0 ))" > "$P14/checks/repro_ok"
        say "D0: reproduction + bench check pass on GPU(s) $gs ($(( (SECONDS - t0) / 60 )) min)"
    fi

    # --- 2. R1: VLM variant pick on half A (replay) ---------------------------------------------------------------------
    local QKEY
    QKEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
    if [[ ! -f "$P14/VLM_PICK.json" && -z "$DRY" ]] || [[ -n "$DRY" && ! -f "$P14/vlm/pick.json" ]]; then
        STEP="2 R1 VLM variant pick (replay, half A)"
        status step="$STEP" --state WAITING
        owners "R1"
        until gs="$(usable_now)"; [[ -n "$gs" ]]; do pause "$CHECK_S"; done
        local nw="${P15A_R1_WORKERS:-4}" pids=() k=0 total_w
        total_w=$(( $(echo $gs | wc -w) * nw ))
        status gpus="$gs" --state RUNNING eta="R1 replay ~1 h"
        t0=$SECONDS
        for g in $gs; do
            say "GPU event: GPU $g for R1 (one Qwen3-VL server, port $(( 5990 + g )), $nw replay workers)"
            docker exec -d -e MAPMAD_SIDECAR_KEY="$QKEY" -e CUDA_VISIBLE_DEVICES="$g" -e HOME=/model_cache/home \
                -e HF_HOME=/model_cache/hf -e OMP_NUM_THREADS=4 -e MAPMAD_P13_OWNER="$WHO" naz_mapmad_recog bash -c \
                "exec python -m mapmad_recog.server --model qwen3vl --port $(( 5990 + g )) --clients $nw --text-reuse-out $C/vlm/text_reuse_gpu$g.json >> $C/vlm/server_r1_gpu$g.log 2>&1"
            local w
            for (( w = 0; w < nw; w++ )); do
                docker exec -e MAPMAD_SIDECAR_KEY="$QKEY" -e MAPMAD_P13_OWNER="$WHO" -e P14_EPISODES="$P14_EPISODES" \
                    -w /app/visualnav-transformer naz_mapmad_habitat python mapmad/scripts/p15a_vlm_replay.py --config "$CFG" \
                    --vlm-port $(( 5990 + g )) --gpu "$g" --worker "$k" --workers "$total_w" >> "$P14/driver/r1_w$k.log" 2>&1 &
                pids+=($!)
                k=$(( k + 1 ))
            done
        done
        local alive=1 used=0
        while (( alive )); do
            alive=0
            for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
            pause 60
            used=$(( (SECONDS - t0) * $(echo $gs | wc -w) ))
            (( used > R1_S )) && { kill_inside "p15a_vlm_replay.py"; stop "budget: R1 replay > 1.5 x 2 GPU-h"; }
        done
        local rc=0
        for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
        kill_inside "mapmad_recog.server --model qwen3vl --port 599"
        (( rc == 0 )) || stop "R1 replay: a worker failed (driver/r1_w*.log)"
        run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15a_tables pick --config $CFG ${DRY:+--dry}" >> "$P14/driver/r1.log" 2>&1 \
            || stop "R1 pick failed (driver/r1.log)"
        [[ -n "$DRY" ]] && echo '{"variant": "v1", "why": "DRY: fixed"}' > "$P14/VLM_PICK.json"
        echo "$used" > "$P14/vlm/R1_DONE"
        say "R1: pick $(cat "$P14/VLM_PICK.json" | tr -d '\n') ($(( used / 60 )) GPU-min)"
    fi

    # --- driving cells -----------------------------------------------------------------------------------------------
    cell() {  # stage budget_s [arm filter regex] -> runs the stage's calls with closed_loop; CELL_USED_S
        local stage="$1" budget="$2" filt="${3:-.}" code used_c=0 rc vlm=""
        while IFS='|' read -r label subdir set recog seeds arms_s n eps; do
            local arms_f; arms_f="$(echo $arms_s | tr ' ' '\n' | grep -E "$filt" | tr '\n' ' ')"
            [[ -n "$arms_f" ]] || continue
            local lab="${label}${4:+_$4}"
            rc=yoloe_ft; vlm=""
            [[ "$recog" == *+vlm ]] && vlm=qwen3vl
            n=$(( $(echo $arms_f | wc -w) * n / $(echo $arms_s | wc -w) ))
            owners "$lab"
            VLM="$vlm" PAIRS_PER_GPU="$([[ -n $vlm ]] && echo "$VLM_PAIRS" || echo "$PAIRS_PER_GPU")" CL_EP_PREFIX="${set}-" \
                CL_EXTRA="${P14_EPISODES:+--episodes $P14_EPISODES}" closed_loop "$lab" "$subdir" "$set" "$n" \
                "$(( budget - used_c ))" "$rc" "0" $arms_f
            code=$?
            used_c=$(( used_c + CL_USED_S ))
            (( code == 2 )) && stop "$lab: runners exit without progress (driver/${lab}_gpu*.log)"
            (( code == 3 )) && stop "$lab: recogniser / VLM server down after 3 restarts"
            crash_rate_ok "$subdir" "$n" $arms_f || stop "$lab: crash rate > 1%"
            if (( code == 1 )); then CELL_USED_S=$used_c; return 1; fi
        done < <(plan calls "$stage")
        CELL_USED_S=$used_c
        return 0
    }

    # --- 3. D1: C0's F + C1 ------------------------------------------------------------------------------------------
    if [[ ! -f "$P14/runs/D1_DONE" ]]; then
        STEP="3 D1 C0-F + C1 (F1-med)"
        status step="$STEP" --state RUNNING
        cell c0f "$C0F_S" || stop "budget: C0's F runs > 1.5 x 1.5 GPU-h"
        local u0=$CELL_USED_S
        cell c1 "$D1_S" || stop "budget: D1 (C1) > 1.5 x 6 GPU-h"
        mkdir -p "$P14/runs"; echo "$(( u0 + CELL_USED_S ))" > "$P14/runs/D1_DONE"
        say "D1 done: $(( (u0 + CELL_USED_S) / 60 )) GPU-min (C0-F $(( u0 / 60 )), C1 $(( CELL_USED_S / 60 )))"
        run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15a_tables cells --config $CFG --cells c1" >> "$P14/driver/tables.log" 2>&1 \
            || say "interim C1 table failed (report only)"
    fi

    # --- 4. determinism (row 8) ---------------------------------------------------------------------------------------
    if [[ ! -f "$P14/checks/det_ok" ]]; then
        STEP="4 determinism (row 8, C2)"
        status step="$STEP" --state WAITING
        owners "determinism"
        g="$(wait_gpu 1)"
        status gpus="$g" --state RUNNING
        local x
        for x in a b c; do
            while IFS='|' read -r label subdir set recog seeds arms_s n eps; do
                [[ "$label" == "det_$x" ]] || continue
                [[ -n "$eps" ]] || stop "determinism: no p13d episode fires the rule"
                GPU="$g" TOKEN="${label}_$(date +%m%d_%H%M%S)" OWNER="$WHO" PORT0=5560 RPORT0=5700 RECOG=yoloe_ft PAIRS_PER_GPU=1 \
                    VLM=qwen3vl VLM_CACHE="$([[ $x == c ]] && echo on || echo off)" VPORT0=5970 \
                    run_limit 3600 "run_search .*--subdir $subdir " bash "$REPO/mapmad/scripts/run_p13_pairs.sh" --config "$CFG" \
                    --subdir "$subdir" --set "$set" --arms $arms_s --seeds 0 --episodes $eps >> "$P14/driver/${label}.log" 2>&1 \
                    || stop "determinism run $label failed (driver/${label}.log)"
            done < <(plan calls det)
        done
        run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15a_checks det --config $CFG" >> "$P14/driver/checks.log" 2>&1 \
            || stop "determinism mismatch on the same GPU with the VLM check (gate row 8; checks/checks.json)"
        touch "$P14/checks/det_ok"
    fi

    # --- 5. D2: C2 (network arms first, then F) -------------------------------------------------------------------------
    if [[ ! -f "$P14/runs/D2_DONE" ]]; then
        STEP="5 D2 C2 (VLM check)"
        status step="$STEP" --state RUNNING
        if ! cell c2 "$D2_S" "^(M21b|M21bh|N)_" net; then
            stop "budget: D2 network arms > 1.5 x 8 GPU-h"
        fi
        local u2=$CELL_USED_S
        if ! cell c2 "$(( D2_S - u2 ))" "^F_" f; then
            fallback "D2: F cut at the budget (kickoff fallback 'VLM too slow': network arms first; F reported as not run)"
        fi
        echo "$(( u2 + CELL_USED_S ))" > "$P14/runs/D2_DONE"
        say "D2 done: $(( (u2 + CELL_USED_S) / 60 )) GPU-min"
    fi
    run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15a_tables cells --config $CFG --cells c1 c2" >> "$P14/driver/tables.log" 2>&1 \
        || stop "cell tables (C1, C2) failed (driver/tables.log)"

    # --- 6. D3: C3 only if both pass ------------------------------------------------------------------------------------
    local keeps
    keeps="$(python3 -c "import json,sys; d=json.load(open(sys.argv[1]))['compare']; print(int(d['c1_vs_c0']['keep']), int(d['c2_vs_c0']['keep']))" "$P14/tables/cells.json")"
    say "keep rule: C1 $(echo $keeps | cut -d' ' -f1), C2 $(echo $keeps | cut -d' ' -f2) (1 = pass)"
    [[ -n "${P15A_FORCE_C3:-}" ]] && keeps="1 1"  # DRY only: every cell runs
    if [[ "$keeps" == "1 1" && ! -f "$P14/runs/D3_DONE" ]]; then
        STEP="6 D3 C3 (both)"
        status step="$STEP" --state RUNNING
        cell c3 "$D3_S" || stop "budget: D3 > 1.5 x 8 GPU-h"
        echo "$CELL_USED_S" > "$P14/runs/D3_DONE"
        say "D3 done: $(( CELL_USED_S / 60 )) GPU-min"
    elif [[ "$keeps" != "1 1" ]]; then
        [[ -f "$P14/runs/D3_SKIPPED" ]] || { echo "keep $keeps" > "$P14/runs/D3_SKIPPED"; say "D3 not run: C1 and C2 do not both pass the keep rule ($keeps)"; }
    fi

    # --- 7. X1: 15c v3 diagnosis ------------------------------------------------------------------------------------------
    if [[ ! -f "$P14/v3diag/diag.json" ]]; then
        STEP="7 X1 15c v3 diagnosis"
        status step="$STEP" --state WAITING
        owners "X1"
        g="$(wait_gpu 1)"
        status gpus="$g" --state RUNNING
        t0=$SECONDS
        [[ -f "$P14/v3diag/states.json" ]] || run_bg dh_g "python mapmad/scripts/p15a_v3_states.py sample --config $CFG" \
            >> "$P14/driver/x1.log" 2>&1 || stop "15c sample failed (driver/x1.log)"
        local pids=() w
        for (( w = 0; w < 4; w++ )); do
            docker exec -e MAPMAD_P13_OWNER="$WHO" -w /app/visualnav-transformer naz_mapmad_habitat python \
                mapmad/scripts/p15a_v3_states.py render --config "$CFG" --gpu "$g" --worker "$w" --workers 4 \
                >> "$P14/driver/x1_render_w$w.log" 2>&1 &
            pids+=($!)
        done
        local rc=0
        for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
        (( rc == 0 )) || stop "15c render failed (driver/x1_render_w*.log)"
        run_limit "$X1_S" "p15a_v3diag" dxe "$g" "python -m vint_train.mapmad.closed_loop.p15a_v3diag --config $CFG ${DRY:+--limit 40}" \
            >> "$P14/driver/x1.log" 2>&1 || stop "15c diagnosis failed or ran > 1.5 x 1 GPU-h (driver/x1.log)"
        say "X1 done in $(( (SECONDS - t0) / 60 )) min: $(tail -n 1 "$P14/v3diag/diag.md")"
    fi

    # --- 8. T: checks, tables, gate draft -------------------------------------------------------------------------------
    STEP="8 checks + tables"
    status step="$STEP" --state RUNNING
    local stages="c0f c1 c2"
    [[ -f "$P14/runs/D3_DONE" ]] && stages="$stages c3"
    run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15a_checks fairness --config $CFG --stages $stages" >> "$P14/driver/checks.log" 2>&1 \
        || stop "fairness check failed (gate row 7; checks/checks.json)"
    run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15a_checks contamination --config $CFG" >> "$P14/driver/checks.log" 2>&1 \
        || stop "contamination check failed (gate row 6)"
    run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15a_checks sha --config $CFG --tag after" >> "$P14/driver/checks.log" 2>&1 \
        || stop "weights sha256 changed during the phase (gate row 7)"
    local cells_arg="c1 c2" better=""
    if [[ -f "$P14/runs/D3_DONE" ]]; then
        cells_arg="c1 c2 c3"
        better="$(python3 -c "
import json,sys; d=json.load(open(sys.argv[1]))['compare']; a, b = d['c1_vs_c0'], d['c2_vs_c0']
print('c2' if (b['correct_new'], b['precision_new'] or 0) > (a['correct_new'], a['precision_new'] or 0) else 'c1')" "$P14/tables/cells.json")"
    fi
    run_bg dxe "" "python -m vint_train.mapmad.closed_loop.p15a_tables cells --config $CFG --cells $cells_arg ${better:+--better $better}" \
        >> "$P14/driver/tables.log" 2>&1 || stop "final tables failed (driver/tables.log)"
    STEP="CHAIN DONE"
    date '+%F %T' > "$P14/driver/CHAIN_DONE.txt"
    status step="$STEP" --state "CHAIN DONE"
    say "CHAIN DONE: tables/cells.md, v3diag/diag.md, checks/checks.md; Part 3 (videos, G15a, summary) next"
    FINISHED=1
}

main "$@"
