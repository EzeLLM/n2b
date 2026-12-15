#!/bin/bash
# Exits (so whoever started it is notified) when the GPU queue completes a job, records a failed attempt,
# its supervisor gives up, or the GPU is idle for 4 minutes in a row.
main() {
  cd "$(dirname "$0")/.."
  d0=$(grep -c "" experiments/queue.done 2>/dev/null); f0=$(grep -c "" experiments/queue.fail 2>/dev/null); idle=0
  while true; do
    [ "$(grep -c "" experiments/queue.done 2>/dev/null)" -gt "${d0:-0}" ] && { echo "job done $(date '+%a %H:%M'): $(tail -1 experiments/queue.done)"; exit 0; }
    [ "$(grep -c "" experiments/queue.fail 2>/dev/null)" -gt "${f0:-0}" ] && { echo "job FAILED $(date '+%a %H:%M'): $(tail -1 experiments/queue.fail)"; grep "FAILED" experiments/queue.log | tail -3; exit 1; }
    grep -qs "giving up" experiments/queue.log.supervisor && { echo "queue supervisor gave up $(date)"; exit 1; }
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    if [ "${u:-0}" -lt 10 ]; then idle=$((idle + 1)); else idle=0; fi
    [ $idle -ge 8 ] && { echo "GPU idle for 4 minutes $(date '+%a %H:%M')"; tail -4 experiments/queue.log; exit 1; }
    sleep 30
  done
}
main "$@"
