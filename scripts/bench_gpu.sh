#!/bin/bash
# Training throughput table: tokens/s for the baseline model under different settings.
#   scripts/bench_gpu.sh data/final/v2
# Each line: setting, padded tokens/s (last log interval, after compilation), peak GPU memory.
cd "$(dirname "$0")/.."
DATA=${1:-data/final/v1}
OUT=experiments/_bench; rm -rf $OUT; mkdir -p $OUT
run() {  # label, module, args...
  label=$1; mod=$2; shift 2
  name=_bench/$(echo "$label" | tr ' =,' '___')
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > $OUT/mem.txt & smi=$!
  uv run python -m n2b.train.$mod --data $DATA --name $name "$@" > experiments/$name.log 2>&1
  kill $smi 2>/dev/null
  tps=$(grep -o '"padded_tok_per_s": [0-9]*' experiments/$name.log | tail -1 | grep -o '[0-9]*$')
  mem=$(sort -n $OUT/mem.txt | tail -1)
  printf "%-44s %10s tok/s  %6s MiB\n" "$label" "${tps:-FAILED}" "$mem" | tee -a $OUT/table.txt
}
S="--steps 600 --log-every 200 --eval-every 100000 --warmup 50"
run "single, no compile, 32k tokens"   loop $S --batch-tokens 32768 --no-compile
run "single, compiled, 32k tokens"     loop $S --batch-tokens 32768
run "single, compiled, 65k tokens"     loop $S --batch-tokens 65536
run "single, compiled, 131k tokens"    loop $S --batch-tokens 131072
run "single, compiled, 262k tokens"    loop $S --batch-tokens 262144
for M in 1 2 4 8; do
  seeds=$(seq -s ' ' 0 $((M-1)))
  run "stacked x$M, compiled, 32k tokens each" stacked $S --batch-tokens 32768 --seeds $seeds --arm name=base
done
run "stacked x4, compiled, 65k tokens each" stacked $S --batch-tokens 65536 --seeds 0 1 2 3 --arm name=base
run "stacked x8, compiled, 16k tokens each" stacked $S --batch-tokens 16384 --seeds 0 1 2 3 4 5 6 7 --arm name=base
echo; cat $OUT/table.txt
