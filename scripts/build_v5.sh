#!/bin/bash
# Dataset v5 = v3 + the "here" wave h3 (files named by what they are, in the current folder), with v3's tokenizer.
# CPU only, about 12 minutes. Writes data/final/v5/BUILT when complete.
cd "$(dirname "$0")/.."
main() {
  mkdir -p data/final/v5
  uv run python -m n2b.data.build --waves w1 w2 h1 s1 t1 h3 --tok-from data/final/v3/tok --out data/final/v5 > data/final/v5/build.log 2>&1 || { echo FAILED >> data/final/v5/build.log; return 1; }
  cp data/final/v3/pretrain.pt data/final/v5/pretrain.pt
  date > data/final/v5/BUILT
}
main "$@"; exit $?
