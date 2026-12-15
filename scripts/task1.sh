#!/bin/bash
# Everyday-task wave (see n2b/data/head.py, TASK_*_TOPICS). Needs the teacher server. Safe to rerun: every stage resumes.
#   scripts/task1.sh t1                     the everyday-task wave
#   WORLDS=contrast scripts/task1.sh c1     the contrast wave (CONTRAST_*: sets of requests that sound alike)
cd "$(dirname "$0")/.."
main() {
export N2B_TEACHER_CONC=${N2B_TEACHER_CONC:-64}
W=${1:-t1}
mkdir -p data/interim/$W
echo "=== $(date) task wave $W start"
uv run python -m n2b.data.wave cand   --wave $W --worlds ${WORLDS:-task} ${LIMIT:+--limit $LIMIT} || exit 1
uv run python -m n2b.data.wave verify --wave $W || exit 1
uv run python -m n2b.data.wave phrase --wave $W || exit 1
uv run python -m n2b.data.wave judge  --wave $W || exit 1
uv run python -m n2b.data.wave stats  --wave $W
echo "=== $(date) task wave $W finished"
}
# `exit` on the same line: bash reads a script as it goes, and after main returned it used to read on from the old
# position of a file that had been edited meanwhile (Sun 12:00: it ran half a line of a newer version).
main "$@"; exit $?
