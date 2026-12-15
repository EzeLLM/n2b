#!/bin/bash
# The tournament: short runs that each answer one question. Every run resumes, and a finished run is skipped,
# so this script can be restarted at any time (scripts/supervise.sh does that).
#   DATA=data/final/v2 EP=6 scripts/tourney.sh <round> [<round> ...]
# Results: experiments/<run>/ (models, log, results.jsonl) and a table appended to experiments/tables.txt
cd "$(dirname "$0")/.."
# The whole script is one function, so bash has read all of it before running anything: editing this file while a
# tournament runs cannot change that run (it did once, on Sun 06:08, and cost four hours).
main() {
DATA=${DATA:-data/final/v2}; EP=${EP:-6}; BT=${BT:-32768}; SEEDS=${SEEDS:-"0 1"}; BAD=""
SPLITS=${SPLITS:-"dev dev_v2 dev_head dev_oos user user2 test_tpl test_docs"}; LIMIT=${LIMIT:-1000}
# dropout 0.2 is the default since Sun evening: over 3 seeds on v2 it gave dev_v2 54.1 against 50.2, test_tpl 47.2 against 43.0 (round noise)
COMMON="--data $DATA --epochs $EP --batch-tokens $BT --drop ${DROP:-0.2} --resume --eval-every 1000 --log-every 200 --one-at-a-time"

stk() {  # run name, then stacked-trainer arguments
  name=$1; shift
  echo "=== $(date) $name"
  uv run python -m n2b.train.stacked --name $name $COMMON --data ${D:-$DATA} --lr ${LR:-1e-3} "$@" >> experiments/$name.log 2>&1 || { echo "FAILED: $name (see experiments/$name.log)"; BAD=1; return 1; }
  table $name
}
table() {
  { echo; echo "### $1  ($(date '+%a %H:%M'), data ${D:-$DATA}, $EP epochs)"; uv run python -m n2b.eval.table experiments/$1 --data ${TD:-${D:-$DATA}} --splits $SPLITS --limit $LIMIT --bits ${BITS:-0} 2>&1 | grep -v Warning; } | tee -a experiments/tables.txt
}
W384="d=384 n_head=6"

for round in "$@"; do case $round in
  lr)       # learning rate, one seed each
    stk r0-lr --seeds 0 --base $W384 --arm name=lr5e-4 lr=5e-4 --arm name=lr1e-3 lr=1e-3 --arm name=lr2e-3 lr=2e-3 --arm name=lr4e-3 lr=4e-3 ;;
  reg)      # how long to train, and dropout. Reason: the 6-epoch runs overfit (dev loss lowest near epoch 2.7, training loss 0.02 at the end)
    stk r0c-ep2  --seeds 0 --base $W384 --epochs 2 --arm name=ep2
    stk r0c-ep3  --seeds 0 --base $W384 --epochs 3 --arm name=ep3 --arm name=ep3-drop10 drop=0.1
    stk r0c-ep6d --seeds 0 --base $W384 --epochs 6 --arm name=ep6-drop10 drop=0.1 --arm name=ep6-drop20 drop=0.2
    table r0-lr ;;
  tok)      # tokenizer pieces: a name has the same tokens wherever it stands (see n2b/data/variant.py PRE); compare with r0-lr lr1e-3
    for v in iso trail; do
      [ -f $DATA-$v/train.pt ] || uv run python -m n2b.data.variant --src $DATA --out $DATA-$v --pre $v || { BAD=1; continue; }
      D=$DATA-$v stk r0d-tok-$v --seeds 0 --base $W384 --arm name=tok-$v
    done ;;
  looks)    # dataset v2b: no trajectory "knows" which folder to open; loose-name search instead. Same tokenizer, scored on v2's evaluation files
    [ -f ${DATA}b/train.pt ] || { echo "FAILED: ${DATA}b is not built"; BAD=1; continue; }
    D=${DATA}b TD=$DATA stk r0e-v2b --seeds 0 --base $W384 --arm name=v2b ;;
  mix)      # more weight on everyday requests: the same examples, the common ones repeated more often (compare with r0-lr lr1e-3)
    for v in "hr8:head=8 repo=8" "hr8b3:head=8 repo=8 basic=3 sys=3"; do
      n=${v%%:*}
      [ -f $DATA-$n/train.pt ] || uv run python -m n2b.data.variant --src $DATA --out $DATA-$n --repeat ${v#*:} || { BAD=1; continue; }
      D=$DATA-$n stk r0f-mix-$n --seeds 0 --base $W384 --arm name=mix-$n
    done ;;
  noise)    # noise floor of the recipe, with and without dropout: seeds 1 and 2 next to the seed-0 models of r0-lr and r0c-ep6d
    mkdir -p experiments/r1-noise
    [ -f experiments/r1-noise/d0-s0.pt ]  || cp experiments/r0-lr/lr1e-3-s0.pt experiments/r1-noise/d0-s0.pt
    [ -f experiments/r1-noise/d20-s0.pt ] || cp experiments/r0c-ep6d/ep6-drop20-s0.pt experiments/r1-noise/d20-s0.pt
    stk r1-noise --seeds 1 2 --base $W384 --arm name=d0 --arm name=d20 drop=0.2 ;;
  long12)   # twice the epochs, with dropout (6 epochs beat 3 although dev loss was already rising)
    stk r1-ep12 --seeds 0 --base $W384 --epochs 12 --arm name=ep12-d20 drop=0.2 ;;
  v3)       # first models on dataset v3 (all waves, look rules of v2b, tokenizer "iso"), without and with dropout
    stk r2-v3 --seeds 0 --base $W384 --arm name=v3-d0 --arm name=v3-d20 drop=0.2 ;;
  cand2)    # is 24 epochs still better than 12? (pretrained, dropout 0.2)
    stk r2-cand24 --seeds 0 --base $W384 --epochs 24 --arm name=pre2-d20-ep24 --init pre2-d20-ep24=experiments/r7-pre0/model.pt ;;
  cand3)    # the 53M model with the full recipe: stage 0, dropout 0.2, 12 epochs
    echo "=== $(date) r7-pre0-53M"
    uv run python -m n2b.train.loop --data $DATA --name r7-pre0-53M --train-file pretrain.pt --keep final --epochs 2 --batch-tokens 16384 --resume --eval-every 2000 --set d=576 n_head=8 >> experiments/r7-pre0-53M.log 2>&1 \
      && stk r2-cand53 --seeds 0 --base d=576 n_head=8 schedule=unique:12 --batch-tokens 16384 --epochs 12 --arm name=u12x576-pre2-d20-ep12 --init u12x576-pre2-d20-ep12=experiments/r7-pre0-53M/model.pt || BAD=1 ;;
  v4)       # dataset v4 = v3 + contrast wave, same tokenizer; scored on v3's evaluation files. Compare with r2-v3 v3-d20 (same settings)
    for i in $(seq 180); do [ -f data/final/v4/BUILT ] && break; sleep 10; done
    [ -f data/final/v4/BUILT ] || { echo "FAILED: data/final/v4 is not built"; BAD=1; continue; }
    D=data/final/v4 TD=data/final/v3 stk r2-v4 --seeds 0 --base $W384 --arm name=v4-d20 ;;
  final)    # the recipe chosen Mon 17:25: 12x384 unique, prefix attention, dropout 0.2, 8 epochs of stage 0, 24 task epochs. FSEED picks the seed
    stk r9-final-s${FSEED:-0} --seeds ${FSEED:-0} --base $W384 --epochs 24 --arm name=final-v3 --init final-v3=experiments/r7-pre0e8/model.pt ;;
  final5)   # the same on dataset v5 (v3 + "here" wave), scored on v3's evaluation files; then both finals on v5's new set dev_here
    sleep 5   # the build is started by the teacher session just before this job; give up at once if it never started or failed
    for i in $(seq 240); do [ -f data/final/v5/BUILT ] && break; [ -f data/final/v5/build.log ] || break; grep -q FAILED data/final/v5/build.log && break; sleep 10; done
    [ -f data/final/v5/BUILT ] || { echo "FAILED: data/final/v5 is not built"; BAD=1; continue; }
    R5=r9-final-v5${FSEED:+-s$FSEED}
    D=data/final/v5 TD=data/final/v3 stk $R5 --seeds ${FSEED:-0} --base $W384 --epochs 24 --arm name=final-v5 --init final-v5=experiments/r7-pre0e8/model.pt
    SPLITS="dev_here" TD=data/final/v5 table $R5
    [ -n "${FSEED:-}" ] || SPLITS="dev_here" TD=data/final/v5 table r9-final-s0 ;;
  here)     # the other final models on v5's set dev_here (files named by what they are, in the current folder)
    for r in r9-final-v4 r9-final-s1; do SPLITS="dev_here" TD=data/final/v5 table $r; done ;;
  final4)   # the same on dataset v4 (v3 + contrast wave), scored on v3's evaluation files
    D=data/final/v4 TD=data/final/v3 stk r9-final-v4 --seeds 0 --base $W384 --epochs 24 --arm name=final-v4 --init final-v4=experiments/r7-pre0e8/model.pt ;;
  opt)      # Muon on the hidden matrices (single trainer) against AdamW (compare with the same-lr arm of r0-lr / r1-base)
    mkdir -p experiments/r0b-opt
    for v in "muon1e-3:1e-3" "muon5e-4:5e-4" "muon2e-3:2e-3"; do
      n=${v%%:*}
      echo "=== $(date) r0b-opt $n"
      uv run python -m n2b.train.loop --data $DATA --name r0b-opt/_$n --opt muon --lr ${v#*:} --epochs $EP --batch-tokens $BT --resume \
          --eval-every 1000 --log-every 200 --set $W384 >> experiments/r0b-opt.log 2>&1 && cp experiments/r0b-opt/_$n/model.pt experiments/r0b-opt/$n-s0.pt \
          || { echo "FAILED: r0b-opt $n (see experiments/r0b-opt.log)"; BAD=1; }
    done
    table r0b-opt ;;
  base)     # noise floor (3 seeds) and attention type; seed 0 of `prefix` is the v3-d20 model of r2-v3 (same settings)
    mkdir -p experiments/r1-base
    [ -f experiments/r1-base/prefix-s0.pt ] || cp experiments/r2-v3/v3-d20-s0.pt experiments/r1-base/prefix-s0.pt
    stk r1-base --seeds 1 2 --base $W384 --arm name=prefix --arm name=causal attn=causal ;;
  cand)     # candidates for the final recipe: pretraining (2 or 8 epochs of stage 0) + dropout 0.2 + 12 epochs; and 53M with dropout
    stk r2-cand --seeds 0 --base $W384 --epochs 12 --arm name=pre2-d20-ep12 --init pre2-d20-ep12=experiments/r7-pre0/model.pt
    echo "=== $(date) r7-pre0e8"
    uv run python -m n2b.train.loop --data $DATA --name r7-pre0e8 --train-file pretrain.pt --keep final --epochs 8 --batch-tokens 65536 --resume --eval-every 2000 --set $W384 >> experiments/r7-pre0e8.log 2>&1 \
      && stk r2-cand8 --seeds 0 --base $W384 --epochs 12 --arm name=pre8-d20-ep12 --init pre8-d20-ep12=experiments/r7-pre0e8/model.pt || BAD=1
    stk r3-size-53M-d20 --seeds 0 --base d=576 n_head=8 schedule=unique:12 --batch-tokens 16384 --arm name=u12x576-d20 ;;
  share)    # which blocks to share, at depth 12 and width 384
    stk r2-share --seeds $SEEDS --base $W384 --arm name=abab6x2 schedule=abab:6:2 --arm name=aabb6x2 schedule=aabb:6:2 \
        --arm name=ends7 schedule=ends:7:2 --arm name=abab4x3 schedule=abab:4:3 --arm name=abab6x2-le schedule=abab:6:2 loop_embed=true loop_gain=true ;;
  size)     # accuracy against bytes, unique layers
    stk r3-size-4M  --seeds $SEEDS --base d=192 n_head=4 schedule=unique:6  --arm name=u6x192
    stk r3-size-8M  --seeds $SEEDS --base d=256 n_head=4 schedule=unique:8  --arm name=u8x256
    stk r3-size-13M --seeds $SEEDS --base d=272 n_head=4 schedule=unique:12 --arm name=u12x272
    stk r3-size-53M --seeds $SEEDS --base d=576 n_head=8 schedule=unique:12 --batch-tokens 16384 --arm name=u12x576 ;;
  bytes)    # headline: equal download size, sharing against lower bit-width
    BITS="0 8 4"
    stk r4-wide  --seeds $SEEDS --base d=528 n_head=8 --arm name=abab6x2x528 schedule=abab:6:2 --arm name=u12x528 schedule=unique:12
    stk r4-4bit  --seeds $SEEDS --base $W384 --qat-frac 0.15 --arm name=u12-q4 bits=4 --arm name=abab6x2-q8 schedule=abab:6:2 bits=8 --arm name=u12-q8 bits=8
    table r1-base; BITS=0 ;;
  scale)    # is the next gain data or parameters?
    stk r5-data25 --seeds 0 1 --base $W384 --train-frac 0.25 --epochs $(python3 -c "print($EP*4)") --arm name=d25
    stk r5-data50 --seeds 0 1 --base $W384 --train-frac 0.5  --epochs $(python3 -c "print($EP*2)") --arm name=d50 ;;
  long)     # does more training help? (2x and 4x the epochs)
    stk r6-ep2x --seeds 0 --base $W384 --epochs $(python3 -c "print($EP*2)") --arm name=ep2x
    stk r6-ep4x --seeds 0 --base $W384 --epochs $(python3 -c "print($EP*4)") --arm name=ep4x ;;
  pre)      # stage 0 on manual text first, then the task
    [ -f $DATA/pretrain.pt ] || uv run python -m n2b.data.pretrain --data $DATA || { echo "FAILED: pretrain text"; BAD=1; continue; }
    echo "=== $(date) r7-pre0"
    uv run python -m n2b.train.loop --data $DATA --name r7-pre0 --train-file pretrain.pt --keep final --epochs 2 --batch-tokens 65536 --resume --eval-every 2000 --set $W384 >> experiments/r7-pre0.log 2>&1
    stk r7-pre --seeds $SEEDS --base $W384 --arm name=pre --init pre=experiments/r7-pre0/model.pt   # compare with r1-base
    table r1-base ;;
  tools)    # the three tools: reserved tokens against plain text, manual on/off, look on/off (same examples, same tokenizer)
    for v in "plain:--plain-actions" "noman:--drop man" "nolook:--drop look"; do
      [ -f $DATA-${v%%:*}/train.pt ] || uv run python -m n2b.data.variant --src $DATA --out $DATA-${v%%:*} ${v#*:} || exit 1
    done
    SPLITS="dev dev_v2 user user2 test_docs test_docs_unseen test_heldout"
    D=$DATA-plain  stk r8-plain  --seeds $SEEDS --base $W384 --arm name=plain-actions
    D=$DATA-noman  stk r8-noman  --seeds $SEEDS --base $W384 --arm name=no-man
    D=$DATA-nolook stk r8-nolook --seeds $SEEDS --base $W384 --arm name=no-look
    table r1-base ;;
  docs)     # how many manual-page examples: all, a quarter, none
    for v in "docs25:--keep-docs 0.25" "docs0:--keep-docs 0"; do
      [ -f $DATA-${v%%:*}/train.pt ] || uv run python -m n2b.data.variant --src $DATA --out $DATA-${v%%:*} ${v#*:} || exit 1
    done
    SPLITS="dev dev_v2 user user2 test_docs test_docs_unseen"
    D=$DATA-docs25 stk r9-docs25 --seeds 0 1 --base $W384 --arm name=docs25
    D=$DATA-docs0  stk r9-docs0  --seeds 0 1 --base $W384 --arm name=docs0
    table r1-base ;;
  *) echo "unknown round $round" ;;
esac; done
[ -n "$BAD" ] && { echo "tournament rounds had failures: $*"; return 1; }
echo "tournament rounds finished: $*"
}
# `exit` on the same line: bash reads a script as it goes, and after main returned it used to read on from the old
# position of a file that had been edited meanwhile (Sun 12:00: it ran half a line of a newer version).
main "$@"; exit $?
