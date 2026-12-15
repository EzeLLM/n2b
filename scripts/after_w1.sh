#!/bin/bash
# Follow-up to wave 1: wait for it to finish, then run the git pass (scripts/regit.sh). Safe to rerun.
cd "$(dirname "$0")/.."
until grep -q "wave 1 finished" data/interim/w1.log; do sleep 30; done
scripts/regit.sh w1 || exit 1
echo "=== $(date) regit w1 finished"
