#!/bin/bash
# Keeps a generation script alive: if its tmux session dies before the log shows the finish line,
# start it again (every stage resumes from what is on disk). Gives up after 15 restarts.
#   scripts/supervise.sh <tmux session> <script> <log> <finish text>
cd "$(dirname "$0")/.."
session=$1; script=$2; log=$3; finish=$4; restarts=0
while ! grep -q "$finish" "$log" 2>/dev/null; do
  if ! tmux has-session -t "=$session" 2>/dev/null; then
    restarts=$((restarts + 1))
    if [ $restarts -gt 15 ]; then echo "$(date) supervisor: giving up after 15 restarts" >> "$log.supervisor"; exit 1; fi
    echo "$(date) supervisor: session gone without finish line, restart #$restarts" >> "$log.supervisor"
    # wait for the teacher to answer before restarting (it may be reloading)
    until curl -s -m 5 http://127.0.0.1:8000/v1/models >/dev/null; do sleep 20; done
    tmux new-session -d -s "$session" "$script 2>&1 | tee -a $log"
  fi
  sleep 30
done
echo "$(date) supervisor: finished" >> "$log.supervisor"
