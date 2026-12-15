#!/bin/bash
# Exits (so that whoever started it is notified) when the tournament log shows the finish text, a new FAILED line,
# a supervisor that gave up, or when the GPU has been idle for 4 minutes in a row.
#   scripts/watch_gpu.sh <log> <finish text>
cd "$(dirname "$0")/.."
log=$1; finish=$2; f0=$(grep -c "FAILED" "$log" 2>/dev/null); idle=0
while true; do
  grep -q "$finish" "$log" 2>/dev/null && { echo "finished: $finish  $(date)"; exit 0; }
  [ "$(grep -c "FAILED" "$log" 2>/dev/null)" -gt "${f0:-0}" ] && { echo "a run FAILED  $(date)"; grep "FAILED" "$log" | tail -2; exit 1; }
  grep -qs "giving up" "$log.supervisor" && { echo "supervisor gave up  $(date)"; exit 1; }
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
  if [ "${u:-0}" -lt 10 ]; then idle=$((idle + 1)); else idle=0; fi
  [ $idle -ge 8 ] && { echo "GPU idle for 4 minutes  $(date)"; tail -3 "$log"; exit 1; }
  sleep 30
done
