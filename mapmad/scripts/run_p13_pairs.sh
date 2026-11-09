#!/bin/bash
# Phase 15a: VLM=<model key> (qwen3vl) also starts ONE VLM server for this GPU (port VPORT0 + GPU, --clients
# PAIRS_PER_GPU) and passes --vlm-port (and --vlm-cache VLM_CACHE) to every runner; unset = exactly as before.
# Phase 13 closed-loop runs on ONE GPU = run_p12_pairs.sh (PAIRS_PER_GPU pairs of one simulator server + one
# recogniser server (model RECOG, default yoloe; none = no sidecar; RECOG_CONFIG = its models file, Phase 14b-2) + one runner, one shared run queue per TOKEN), with
# two changes: every process is marked MAPMAD_P13_OWNER (the Phase 13 GPU watcher), and RECOG "<model>+itm" (arm VF)
# also starts ONE BLIP-2 ITM server for this GPU (naz_mapmad_recog, mapmad_recog.itm_server, port IPORT0 + GPU, shared
# by the GPU's pairs) and passes --itm-port to every runner. Run on the host (the chain driver does it):
#
#   GPU=1 TOKEN=examb_x STOP_FILE=/outputs/... PORT0=5560 RPORT0=5700 IPORT0=5960 RECOG=yoloe+itm \
#       mapmad/scripts/run_p13_pairs.sh --config /app/visualnav-transformer/mapmad/configs/p13_claim.yaml \
#       --set examb --arms VF --subdir runs/examb
#
# Every argument goes to run_search (see its --help). A fresh bridge key per call goes through the environment (never
# a command line); both servers of a pair use it. Server output: <outputs>/<out_dir>/<subdir>/server_gpu<g>_<k>.log and
# recog_gpu<g>_<k>.log. A server that dies (non-zero exit) is restarted after 3 s (the runner reconnects and retries the
# run); every recogniser restart is counted in <subdir>/recog_restarts/gpu<g>_<k> (one line each) -- the chain stops
# when a recogniser had to be restarted more than 3 times (block item 9). STOP_FILE is a path INSIDE the containers.
set -euo pipefail

HABITAT=naz_mapmad_habitat
NOMAD=naz_mapmad
RECOGC=naz_mapmad_recog
GPU=${GPU:?set GPU}
TOKEN=${TOKEN:?set TOKEN}
PAIRS_PER_GPU=${PAIRS_PER_GPU:-3}
OWNER=${OWNER:-chain}  # marks servers and runners for the GPU watcher (MAPMAD_P13_OWNER)
PORT0=${PORT0:-5560}
RPORT0=${RPORT0:-5700}
RECOG=${RECOG:-yoloe}
ITM=0
if [[ "$RECOG" == *+itm ]]; then ITM=1; RECOG="${RECOG%+itm}"; fi
IPORT0=${IPORT0:-5960}
VLM=${VLM:-}           # Phase 15a: a VLM model key (qwen3vl) -> ONE VLM server for this GPU's pairs (stop_check arms)
VPORT0=${VPORT0:-5990}
VLM_CACHE=${VLM_CACHE:-}  # Phase 15a: on | off (run_search --vlm-cache; empty = the config's mode)
STOP_ARGS=()
[[ -n "${STOP_FILE:-}" ]] && STOP_ARGS=(--stop-file "$STOP_FILE")
SUBDIR=""
CONFIG=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    [[ "${args[$i]}" == "--subdir" ]] && SUBDIR="${args[$((i + 1))]}"
    [[ "${args[$i]}" == "--config" ]] && CONFIG="${args[$((i + 1))]}"
done
[[ -n "$CONFIG" && -n "$SUBDIR" ]] || { echo "--config and --subdir are required" >&2; exit 2; }
LOG_DIR="$(docker exec "$HABITAT" python -c "from mapmad_sim.run_layout import RunLayout
r = RunLayout.load('${CONFIG}', subdir='${SUBDIR}').root; r.mkdir(parents=True, exist_ok=True); print(r)")"

export MAPMAD_SIDECAR_KEY
MAPMAD_SIDECAR_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"

run() { echo "+ $*" >&2; "$@"; }

itm_args=()
if (( ITM == 1 )); then  # one BLIP-2 ITM server for this GPU's pairs (arm VF)
    iport=$((IPORT0 + GPU))
    docker exec "$RECOGC" pkill -f "mapmad_recog.itm_server --port $iport" 2>/dev/null || true
    run docker exec -d -e MAPMAD_SIDECAR_KEY -e CUDA_VISIBLE_DEVICES="$GPU" -e OMP_NUM_THREADS=4 -e HOME=/model_cache/home \
        -e HF_HOME=/model_cache/hf -e MAPMAD_P13_OWNER="$OWNER" "$RECOGC" bash -c \
        "mkdir -p $LOG_DIR/recog_restarts; until python -m mapmad_recog.itm_server --port $iport >> $LOG_DIR/itm_gpu${GPU}.log 2>&1; do
             c=\$?; echo \"itm server exited with \$c, restarting \$(date -Is)\" >> $LOG_DIR/itm_gpu${GPU}.log
             echo \"\$(date -Is) exit \$c\" >> $LOG_DIR/recog_restarts/itm_gpu${GPU}; sleep 3; done"
    itm_args=(--itm-port "$iport")
fi

vlm_args=()
if [[ -n "$VLM" ]]; then  # Phase 15a: one VLM server for this GPU, serving every pair (--clients; calls serialised)
    vport=$((VPORT0 + GPU))
    docker exec "$RECOGC" pkill -f "mapmad_recog.server --model $VLM --port $vport " 2>/dev/null || true
    run docker exec -d -e MAPMAD_SIDECAR_KEY -e CUDA_VISIBLE_DEVICES="$GPU" -e OMP_NUM_THREADS=4 -e HOME=/model_cache/home \
        -e HF_HOME=/model_cache/hf -e MAPMAD_P13_OWNER="$OWNER" "$RECOGC" bash -c \
        "mkdir -p $LOG_DIR/recog_restarts $LOG_DIR/text_reuse; until python -m mapmad_recog.server --model $VLM --port $vport --clients $PAIRS_PER_GPU --text-reuse-out $LOG_DIR/text_reuse/${VLM}_gpu${GPU}.json >> $LOG_DIR/vlm_gpu${GPU}.log 2>&1; do
             c=\$?; echo \"vlm server exited with \$c, restarting \$(date -Is)\" >> $LOG_DIR/vlm_gpu${GPU}.log
             echo \"\$(date -Is) exit \$c\" >> $LOG_DIR/recog_restarts/vlm_gpu${GPU}; sleep 3; done"
    vlm_args=(--vlm-port "$vport")
    [[ -n "$VLM_CACHE" ]] && vlm_args+=(--vlm-cache "$VLM_CACHE")
fi

pids=()
for ((k = 0; k < PAIRS_PER_GPU; k++)); do
    port=$((PORT0 + 10 * GPU + k))
    rport=$((RPORT0 + 10 * GPU + k))
    docker exec "$HABITAT" pkill -f "sidecar_server --port $port " 2>/dev/null || true  # our own leftover server
    run docker exec -d -e MAPMAD_SIDECAR_KEY -e OMP_NUM_THREADS=2 -e MAPMAD_P13_OWNER="$OWNER" "$HABITAT" bash -c \
        "until python -m mapmad_sim.sidecar_server --port $port --gpu $GPU >> $LOG_DIR/server_gpu${GPU}_$k.log 2>&1; do
             echo \"server exited with \$?, restarting \$(date -Is)\" >> $LOG_DIR/server_gpu${GPU}_$k.log; sleep 3; done"
    recog_args=()
    if [[ "$RECOG" != none ]]; then
        docker exec "$RECOGC" pkill -f "mapmad_recog.server --model [a-z0-9_]* --port $rport " 2>/dev/null || true
        mkdir_cmd="mkdir -p $LOG_DIR/recog_restarts $LOG_DIR/text_reuse"
        run docker exec -d -e MAPMAD_SIDECAR_KEY -e CUDA_VISIBLE_DEVICES="$GPU" -e OMP_NUM_THREADS=4 -e HOME=/model_cache/home \
            -e MAPMAD_P13_OWNER="$OWNER" "$RECOGC" bash -c \
            "$mkdir_cmd; until python -m mapmad_recog.server --model $RECOG --port $rport --text-reuse-out $LOG_DIR/text_reuse/${RECOG}_gpu${GPU}_$k.json${RECOG_CONFIG:+ --config $RECOG_CONFIG} >> $LOG_DIR/recog_gpu${GPU}_$k.log 2>&1; do
                 c=\$?; echo \"recogniser exited with \$c, restarting \$(date -Is)\" >> $LOG_DIR/recog_gpu${GPU}_$k.log
                 echo \"\$(date -Is) exit \$c\" >> $LOG_DIR/recog_restarts/gpu${GPU}_$k; sleep 3; done"
        recog_args=(--recog-port "$rport")
    fi
    run docker exec -e MAPMAD_SIDECAR_KEY -e CUDA_VISIBLE_DEVICES="$GPU" -e MPLCONFIGDIR=/tmp/mpl \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUBLAS_WORKSPACE_CONFIG=:4096:8 -e OMP_NUM_THREADS=2 \
        -e MAPMAD_P13_OWNER="$OWNER" -e PYTHONPATH=/app/visualnav-transformer/mapmad/src -w /app/visualnav-transformer/train \
        "$NOMAD" python -m vint_train.mapmad.closed_loop.run_search --port "$port" --shard "$((10 * GPU + k))" \
        --claims "$TOKEN" --shutdown-server "${recog_args[@]}" "${itm_args[@]}" "${vlm_args[@]}" "${STOP_ARGS[@]}" "$@" &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ "$RECOG" != none ]]; then  # the runners are done: stop this launch's recogniser servers (and their restart loops)
    for ((k = 0; k < PAIRS_PER_GPU; k++)); do
        rport=$((RPORT0 + 10 * GPU + k))
        docker exec "$RECOGC" pkill -f "until python -m mapmad_recog.server --model $RECOG --port $rport " 2>/dev/null || true
        docker exec "$RECOGC" pkill -f "mapmad_recog.server --model $RECOG --port $rport " 2>/dev/null || true
    done
fi
if [[ -n "$VLM" ]]; then
    docker exec "$RECOGC" pkill -f "until python -m mapmad_recog.server --model $VLM --port $vport " 2>/dev/null || true
    docker exec "$RECOGC" pkill -f "mapmad_recog.server --model $VLM --port $vport " 2>/dev/null || true
fi
if (( ITM == 1 )); then
    docker exec "$RECOGC" pkill -f "until python -m mapmad_recog.itm_server --port $iport " 2>/dev/null || true
    docker exec "$RECOGC" pkill -f "mapmad_recog.itm_server --port $iport" 2>/dev/null || true
fi
exit $status
