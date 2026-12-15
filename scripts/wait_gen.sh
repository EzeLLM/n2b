#!/bin/bash
# Exit when the three generation streams have printed their finish lines (or a supervisor gave up).
cd "$(dirname "$0")/.."
while true; do
  n=0
  grep -q "wave 1 finished" data/interim/w1.log && n=$((n+1))
  grep -q "docs wave finished" data/interim/w1.docs.log && n=$((n+1))
  grep -q "wave 2 finished" data/interim/w2.log && n=$((n+1))
  [ $n -eq 3 ] && { echo "all three streams finished $(date)"; exit 0; }
  if grep -qs "giving up" data/interim/*.supervisor; then echo "a supervisor gave up $(date)"; exit 1; fi
  sleep 60
done
