#!/bin/bash
# Head wave: the most common commands (see n2b/data/head.py). Safe to rerun: every stage resumes.
cd "$(dirname "$0")/.."
export N2B_TEACHER_CONC=${N2B_TEACHER_CONC:-48}
mkdir -p data/interim/h1
echo "=== $(date) head wave start"
uv run python -m n2b.data.wave cand       --wave h1 --worlds head || exit 1
uv run python -m n2b.data.wave verify     --wave h1 || exit 1
uv run python -m n2b.data.wave head-fixed --wave h1 || exit 1
uv run python -m n2b.data.wave phrase     --wave h1 || exit 1
uv run python -m n2b.data.wave judge      --wave h1 || exit 1
uv run python -m n2b.data.wave stats      --wave h1
echo "=== $(date) head wave finished"
