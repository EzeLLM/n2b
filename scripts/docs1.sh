#!/bin/bash
# Manual-page wave and ask-example judge for wave 1. Safe to rerun: both stages resume.
cd "$(dirname "$0")/.."
export N2B_TEACHER_CONC=40
echo "=== $(date) docs"
uv run python -m n2b.data.wave docs --wave w1 || exit 1
echo "=== $(date) judge-ask"
uv run python -m n2b.data.wave judge-ask --wave w1 || exit 1
echo "=== $(date) docs wave finished"
