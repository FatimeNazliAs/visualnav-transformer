#!/bin/bash
# Start Phase 15d's unattended part (kickoff §0 / Part 2): screen p15d_chain (run_p15d_chain.sh) + a host watcher
# p15d_chain_watch (STOP_reason.txt when the chain's screen ends without CHAIN_DONE.txt or STOP_reason.txt) + the GPU
# watcher p15d_gpuwatch (mapmad_p10/gpu_watch.py reading the ONE policy file <out>/driver/gpu_policy.yaml = 15b's) if it
# is not running.
#
#   bash train/scripts/mapmad_p14/launch_p15d.sh            # the real chain
#   P14_DIR=<host p15d_dry> P14_CFG=/app/visualnav-transformer/mapmad/configs/p15d_dry.yaml P14_ALLOW_DIRTY=1 \
#       P14_GPUS="1" P15D_DRY="sofa_chair,toilet|0,4" LEDGER_STEP_OVERRIDE=P0 bash .../launch_p15d.sh dry
set -euo pipefail
NAME="p15d_chain"
[[ "${1:-}" == dry ]] && NAME="p15d_dry"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT_MOUNT="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/outputs"}}{{.Source}}{{end}}{{end}}' naz_mapmad)"
P14="${P14_DIR:-$OUT_MOUNT/mapmad/p15d_audit}"
GW="$OUT_MOUNT/mapmad/p15d_audit/driver"
mkdir -p "$P14/driver" "$GW"
[[ -f "$GW/gpu_policy.yaml" ]] || cp "$REPO/mapmad/configs/p15b_gpu_policy.yaml" "$GW/gpu_policy.yaml"
if ! screen -ls | grep -q '[.]p15d_gpuwatch[[:space:]]'; then
    screen -dmS p15d_gpuwatch env MAPMAD_GPU_POLICY="$GW/gpu_policy.yaml" python3 "$HERE/../mapmad_p10/gpu_watch.py" "$GW"
    echo "started screen p15d_gpuwatch (policy $GW/gpu_policy.yaml; free GPUs need 4 x 5 min of checks from now)"
fi
PASS=()
for v in P14_CFG P14_ALLOW_DIRTY P14_GPUS P15D_DRY LEDGER_STEP_OVERRIDE CHECK_S; do
    [[ -n "${!v:-}" ]] && PASS+=("$v=${!v}")
done
screen -dmS "$NAME" env P14_DIR="$P14" "${PASS[@]}" P14_GPU_FREE="${P14_GPU_FREE:-$GW/gpu_free.json}" \
    MAPMAD_GPU_POLICY="$GW/gpu_policy.yaml" bash "$HERE/run_p15d_chain.sh"
screen -dmS "${NAME}_watch" bash -c "sleep 5; while screen -ls | grep -q '[.]$NAME[[:space:]]'; do sleep 30; done; \
if [[ -f '$P14/driver/CHAIN_DONE.txt' && '$P14/driver/CHAIN_DONE.txt' -nt '$P14/driver/${NAME}.start' ]]; then msg='$NAME ended: done'; \
elif [[ -f '$P14/STOP_reason.txt' ]]; then msg='$NAME ended: STOP_reason.txt present'; \
else msg='$NAME ended WITHOUT CHAIN_DONE or STOP_reason (kill -9?)'; echo \"\$msg\" > '$P14/STOP_reason.txt'; fi; \
echo \"[\$(date '+%Y-%m-%d %H:%M:%S')] \$msg\" >> '$P14/driver/watch.log'"
touch "$P14/driver/${NAME}.start"
echo "started screens $NAME + ${NAME}_watch (log $P14/driver/chain.log, $P14/phase15d_log.md)"
