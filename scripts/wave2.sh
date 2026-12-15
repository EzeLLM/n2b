#!/bin/bash
# Wave 2: second-generation worlds (varied layouts, dictionary names). Safe to rerun: every stage resumes.
cd "$(dirname "$0")/.."
export N2B_TEACHER_CONC=${N2B_TEACHER_CONC:-160}   # raised from 64 at 03:54 Sun: this wave is the long pole and the server queue is first-come
mkdir -p data/interim/w2
echo "=== $(date) wave 2 start"
uv run python -m n2b.data.wave cand   --wave w2 --worlds v2 --scale ${1:-1.0} || exit 1
uv run python -m n2b.data.wave verify --wave w2 || exit 1
uv run python -m n2b.data.wave phrase --wave w2 || exit 1
uv run python -m n2b.data.wave judge  --wave w2 || exit 1
uv run python -m n2b.data.wave stats  --wave w2
echo "=== $(date) wave 2 finished"
