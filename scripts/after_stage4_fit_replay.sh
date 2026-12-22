#!/bin/sh
# After the Stage 4 run: wait for scripts/launch_stage4.sh to finish, then run the fit replay of
# scripts/verify_stage4.py on the same card. Starts only if the run and its analysis finished and no other
# process holds more than 1 GB on the card. Run on the server, detached:
#   setsid nohup sh scripts/after_stage4_fit_replay.sh <PCI bus id> > /dev/null 2>&1 < /dev/null &
set -eu
BUS=$1
ROOT=/data1/zahra/deepgen-project
PY=/data1/zahra/env/bin/python
LOG=$ROOT/results/stage4_worst_position/logs
cd "$ROOT"
echo "$(date) waiting for the Stage 4 run to finish" >> "$LOG/verify_fit.log"
while pgrep -u zahra -f "^sh scripts/launch_stage4" > /dev/null; do sleep 60; done
grep -q "analysis done" "$LOG/launch.log" \
  || { echo "$(date) fit replay NOT started: the run or its analysis did not finish" >> "$LOG/verify_fit.log"; exit 1; }
IDX=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | awk -F', ' -v b="$BUS" '$2==b {print $1}')
[ -n "$IDX" ] || { echo "$(date) no GPU with bus id $BUS" >> "$LOG/verify_fit.log"; exit 1; }
BUSY=$(nvidia-smi --query-compute-apps=gpu_bus_id,used_memory --format=csv,noheader,nounits \
       | awk -F', ' -v b="$BUS" '$1==b && $2>1024 {n++} END {print n+0}')
[ "$BUSY" -eq 0 ] || { echo "$(date) fit replay NOT started: another process uses >1 GB on $BUS" >> "$LOG/verify_fit.log"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$IDX
echo "$(date) fit replay start on $BUS (index $IDX), pid $$" >> "$LOG/verify_fit.log"
if "$PY" scripts/verify_stage4.py --replay-fit --device cuda >> "$LOG/verify_fit.log" 2>&1; then
  echo "$(date) fit replay done: all checks pass" >> "$LOG/verify_fit.log"
else
  echo "$(date) fit replay done: SOME CHECKS FAILED (see above)" >> "$LOG/verify_fit.log"
fi
