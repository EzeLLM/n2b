#!/bin/bash
# Second tournament stage: waits for the learning-rate round, then the optimizer round.
cd "$(dirname "$0")/.."
until grep -q "tournament rounds finished: lr" experiments/tourney-A.log 2>/dev/null; do sleep 20; done
DATA=data/final/v2 scripts/tourney.sh opt
