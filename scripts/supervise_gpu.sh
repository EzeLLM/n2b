#!/bin/bash
# Keeps a GPU job alive: if its tmux session dies before the log shows the finish line, start it again
# (trainers resume from their checkpoints, finished runs are skipped). Gives up after 8 restarts.
#   scripts/supervise_gpu.sh <tmux session> <log> <finish text> <command...>
cd "$(dirname "$0")/.."
session=$1; log=$2; finish=$3; shift 3; restarts=0
while ! grep -q "$finish" "$log" 2>/dev/null; do
  if ! tmux has-session -t "=$session" 2>/dev/null; then
    restarts=$((restarts + 1))
    if [ $restarts -gt 8 ]; then echo "$(date) supervisor: giving up after 8 restarts" >> "$log.supervisor"; exit 1; fi
    [ $restarts -gt 1 ] && echo "$(date) supervisor: session gone without finish line, restart #$((restarts - 1))" >> "$log.supervisor"
    tmux new-session -d -s "$session" "$* 2>&1 | tee -a $log"
  fi
  sleep 30
done
echo "$(date) supervisor: finished" >> "$log.supervisor"
