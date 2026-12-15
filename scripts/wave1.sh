#!/bin/bash
# Overnight generation, wave 1. Safe to rerun: every stage skips what is already done.
cd "$(dirname "$0")/.."
export N2B_TEACHER_CONC=96
mkdir -p data/interim/w1
for scale in 1.0 2.5; do
  echo "=== $(date) pass scale=$scale"
  uv run python -m n2b.data.wave cand   --wave w1 --scale $scale || exit 1
  uv run python -m n2b.data.wave verify --wave w1 || exit 1
  uv run python -m n2b.data.wave phrase --wave w1 || exit 1
  uv run python -m n2b.data.wave judge  --wave w1 || exit 1
  uv run python -m n2b.data.wave stats  --wave w1
done
echo "=== $(date) wave 1 finished"
