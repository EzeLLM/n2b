#!/bin/bash
# Exit when every generation stream has printed its finish line (or a supervisor gave up).
cd "$(dirname "$0")/.."
need=("data/interim/w1.log|wave 1 finished" "data/interim/w1.docs.log|docs wave finished" "data/interim/w2.log|wave 2 finished"
      "data/interim/w1.regit.log|regit w1 finished" "data/interim/h1.log|head wave finished")
while true; do
  n=0
  for x in "${need[@]}"; do grep -q "${x#*|}" "${x%%|*}" 2>/dev/null && n=$((n+1)); done
  [ $n -eq ${#need[@]} ] && { echo "all ${#need[@]} streams finished $(date)"; exit 0; }
  if grep -qs "giving up" data/interim/*.supervisor; then echo "a supervisor gave up $(date)"; grep -s "giving up" data/interim/*.supervisor; exit 1; fi
  sleep 60
done
