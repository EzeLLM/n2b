#!/bin/bash
# System-locations wave (see n2b/data/head.py, SYS_TOPICS). Safe to rerun: every stage resumes.
cd "$(dirname "$0")/.."
export N2B_TEACHER_CONC=${N2B_TEACHER_CONC:-24}
mkdir -p data/interim/s1
echo "=== $(date) sys wave start"
uv run python -m n2b.data.wave cand   --wave s1 --worlds sys || exit 1
uv run python -m n2b.data.wave verify --wave s1 || exit 1
uv run python -m n2b.data.wave phrase --wave s1 || exit 1
uv run python -m n2b.data.wave judge  --wave s1 || exit 1
uv run python -m n2b.data.wave stats  --wave s1
echo "=== $(date) sys wave finished"
