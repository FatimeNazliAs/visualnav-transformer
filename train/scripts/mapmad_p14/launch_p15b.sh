#!/bin/bash
# Start Phase 15b's unattended part (kickoff §0 / Part 2): screen p15b_chain (run_p15b_chain.sh) with a host watcher
# p15b_chain_watch that writes STOP_reason.txt when the chain's screen ends without CHAIN_DONE.txt or STOP_reason.txt,
# and the GPU watcher p15b_gpuwatch (mapmad_p10/gpu_watch.py reading the ONE policy file driver/gpu_policy.yaml:
# 4 x 5 min free, 60-min window for other users, tolerated idle services with >= 5 GB headroom) if it is not running.
#
#   bash train/scripts/mapmad_p14/launch_p15b.sh            # the real chain (E1 part)
#   bash train/scripts/mapmad_p14/launch_p15b.sh hssd       # the HSSD chain (H1-H3, run_p15b_hssd.sh)
#   P14_DIR=<host p15b_dry/chain> P14_CFG=/app/visualnav-transformer/mapmad/configs/p15b_dry.yaml P14_ALLOW_DIRTY=1 \
#       P14_GPUS="1" P14_EPISODES="<ids>" P15B_DRY=1 CL_CHECK_S=30 SILENT_S=600 bash .../launch_p15b.sh dry
set -euo pipefail
NAME="p15b_chain"
SCRIPT="run_p15b_chain.sh"
[[ "${1:-}" == dry ]] && NAME="p15b_dry"
[[ "${1:-}" == hssd ]] && { NAME="p15b_hssd"; SCRIPT="run_p15b_hssd.sh"; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT_MOUNT="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/outputs"}}{{.Source}}{{end}}{{end}}' naz_mapmad)"
P14="${P14_DIR:-$OUT_MOUNT/mapmad/p15b_care}"
GW="$OUT_MOUNT/mapmad/p15b_care/driver"
mkdir -p "$P14/driver" "$GW"
[[ -f "$GW/gpu_policy.yaml" ]] || cp "$REPO/mapmad/configs/p15b_gpu_policy.yaml" "$GW/gpu_policy.yaml"
if ! screen -ls | grep -q '[.]p15b_gpuwatch[[:space:]]'; then
    screen -dmS p15b_gpuwatch env MAPMAD_GPU_POLICY="$GW/gpu_policy.yaml" python3 "$HERE/../mapmad_p10/gpu_watch.py" "$GW"
    echo "started screen p15b_gpuwatch (policy $GW/gpu_policy.yaml; free GPUs need 4 x 5 min of checks from now)"
fi
PASS=()
for v in P14_CFG P14_ALLOW_DIRTY P14_GPUS SILENT_S CL_CHECK_S P14_EPISODES P15B_DRY P15B_PAIRS; do
    [[ -n "${!v:-}" ]] && PASS+=("$v=${!v}")
done
screen -dmS "$NAME" env P14_DIR="$P14" "${PASS[@]}" P14_GPU_FREE="${P14_GPU_FREE:-$GW/gpu_free.json}" \
    bash "$HERE/$SCRIPT"
DONE="CHAIN_DONE.txt"
[[ "$NAME" == p15b_hssd ]] && DONE="HSSD_DONE.txt"
screen -dmS "${NAME}_watch" bash -c "sleep 5; while screen -ls | grep -q '[.]$NAME[[:space:]]'; do sleep 30; done; \
if [[ -f '$P14/driver/$DONE' && '$P14/driver/$DONE' -nt '$P14/driver/${NAME}.start' ]]; then msg='$NAME ended: done'; \
elif [[ -f '$P14/STOP_reason.txt' ]]; then msg='$NAME ended: STOP_reason.txt present'; \
else msg='$NAME ended WITHOUT $DONE or STOP_reason (kill -9?)'; echo \"\$msg\" > '$P14/STOP_reason.txt'; \
P14_PHASE=15b P14_LOGNAME=phase15b_log.md python3 '$HERE/p14_status.py' '$P14' chain --set reason=\"\$msg\" --state STOPPED; fi; \
echo \"[\$(date '+%Y-%m-%d %H:%M:%S')] \$msg\" >> '$P14/driver/watch.log'"
touch "$P14/driver/${NAME}.start"
echo "started screens $NAME + ${NAME}_watch (log $P14/driver/, $P14/STATUS.md)"
