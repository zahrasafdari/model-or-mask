#!/bin/sh
# Run the frozen Stage 4 (docs/stage4_protocol.md) on ONE GPU: seeds 1-6 in order, then the analysis.
# Run on the server, detached:
#   setsid nohup sh scripts/launch_stage4.sh <PCI bus id, e.g. 00000000:2A:00.0> > /dev/null 2>&1 &
# The card is named by PCI bus id (not index) so there is no doubt which physical card is used.
# Refuses to start if any other process holds more than 1 GB on that card. Re-running resumes:
# finished seeds are skipped and an interrupted seed restarts from its last saved chunk.
set -eu
BUS=$1
ROOT=/data1/zahra/deepgen-project
PY=/data1/zahra/env/bin/python
LOG=$ROOT/results/stage4_worst_position/logs
cd "$ROOT"
mkdir -p "$LOG"

IDX=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | awk -F', ' -v b="$BUS" '$2==b {print $1}')
[ -n "$IDX" ] || { echo "no GPU with bus id $BUS" >> "$LOG/launch.log"; exit 1; }
BUSY=$(nvidia-smi --query-compute-apps=gpu_bus_id,used_memory --format=csv,noheader,nounits \
       | awk -F', ' -v b="$BUS" '$1==b && $2>1024 {n++} END {print n+0}')
if [ "$BUSY" -gt 0 ]; then
  echo "$(date) refusing: another process uses >1 GB on $BUS (index $IDX)" >> "$LOG/launch.log"; exit 1
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$IDX
echo "$(date) start on $BUS (index $IDX), pid $$" >> "$LOG/launch.log"
for s in 1 2 3 4 5 6; do
  echo "$(date) seed $s start" >> "$LOG/launch.log"
  "$PY" scripts/run_stage4.py configs/stage4.yaml --seed "$s" --device cuda >> "$LOG/seed$s.log" 2>&1 \
    || { echo "$(date) seed $s FAILED (see seed$s.log)" >> "$LOG/launch.log"; exit 1; }
  echo "$(date) seed $s done" >> "$LOG/launch.log"
done
"$PY" scripts/analyze_stage4.py configs/stage4.yaml >> "$LOG/analyze.log" 2>&1 \
  && echo "$(date) analysis done" >> "$LOG/launch.log" \
  || echo "$(date) analysis FAILED (see analyze.log)" >> "$LOG/launch.log"
