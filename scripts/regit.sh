#!/bin/bash
# After a wave has finished: accept git operations the homes cannot perform (see verify.git_stub), then phrase and
# judge the newly accepted commands. Resumable like the wave scripts.
#   scripts/regit.sh <wave>
cd "$(dirname "$0")/.."
W=$1
export N2B_TEACHER_CONC=${N2B_TEACHER_CONC:-64}
echo "=== $(date) regit $W"
if [ ! -f data/interim/$W/regit.done ]; then
  uv run python -m n2b.data.wave regit --wave $W && touch data/interim/$W/regit.done || exit 1
fi
uv run python -m n2b.data.wave phrase --wave $W || exit 1
uv run python -m n2b.data.wave judge --wave $W || exit 1
uv run python -m n2b.data.wave stats --wave $W
echo "regit $W finished $(date)"
