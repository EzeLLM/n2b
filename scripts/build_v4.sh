#!/bin/bash
# Dataset v4 = v3 + the contrast wave c1, with v3's tokenizer (so v3 and v4 models read the same evaluation files and
# the same stage-0 text). CPU only, about 12 minutes. Writes data/final/v4/BUILT when complete.
cd "$(dirname "$0")/.."
main() {
  mkdir -p data/final/v4
  uv run python -m n2b.data.build --waves w1 w2 h1 s1 t1 c1 --tok-from data/final/v3/tok --out data/final/v4 > data/final/v4/build.log 2>&1 || { echo FAILED >> data/final/v4/build.log; return 1; }
  cp data/final/v3/pretrain.pt data/final/v4/pretrain.pt
  date > data/final/v4/BUILT
}
main "$@"; exit $?
