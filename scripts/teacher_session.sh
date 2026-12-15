#!/bin/bash
# One teacher session as a GPU-queue job: scores our current model's misses with the teacher as judge, then runs the
# everyday-task wave. The queue runs one job at a time, so the teacher (31 GB of VRAM) never overlaps with training.
# Safe to rerun: every stage resumes; the server is stopped on any exit.
#   MODEL=experiments/r0c-ep6d/ep6-drop20-s0.pt WAVE=t1 scripts/teacher_session.sh
#   MODEL=... DATA=data/final/v3 WAVE=c1 WORLDS=contrast GO_WAIT=60 AFTER=scripts/build_v4.sh scripts/teacher_session.sh
# WORLDS picks the wave's jobs (scripts/task1.sh); GO_WAIT is how long the dry run waits to be read (x10 s);
# AFTER is started in the background once the wave is complete (a dataset build: CPU only, the queue moves on).
# NO_WAVE=1 ends the session after the judged scores and the benchmark replay.
cd "$(dirname "$0")/.."
main() {
MODEL=${MODEL:-experiments/r0c-ep6d/ep6-drop20-s0.pt}; WAVE=${WAVE:-t1}; DATA=${DATA:-data/final/v2}
J=experiments/judged/$(basename $(dirname $MODEL))-$(basename $MODEL .pt); mkdir -p $J data/interim/$WAVE data/interim/${WAVE}dry
export N2B_TEACHER_CONC=${N2B_TEACHER_CONC:-128}
JS="user user2 dev_head dev_v2 dev"; [ -f $DATA/eval_dev_task.jsonl ] && JS="$JS dev_task"
up() { curl -sf -m 5 http://127.0.0.1:8000/v1/models > /dev/null; }

echo "=== $(date) teacher session: predictions of $MODEL (GPU, before the teacher starts)"
if ! up; then
  for s in $JS; do
    [ -s $J/$s.jsonl ] || uv run python -m n2b.eval.exec_eval --model $MODEL --data $DATA --split $s --limit 1000 --repair --dump $J/$s.tmp 2>&1 | tail -1 | cut -c1-300 && [ -s $J/$s.tmp ] && mv $J/$s.tmp $J/$s.jsonl
  done
fi

trap 'echo "=== $(date) stopping the teacher"; ~/bin/serve-llm stop' EXIT
if ! up; then
  echo "=== $(date) starting the teacher"
  ~/bin/serve-llm stop > /dev/null 2>&1          # a server that does not answer is of no use: never two servers
  ~/bin/serve-llm -P qwen4-datagen || { echo "teacher did not start"; return 1; }
fi
up || { echo "teacher does not answer"; return 1; }

echo "=== $(date) judged acceptance"
for s in $JS; do
  [ -s $J/$s.jsonl ] && uv run python -m n2b.eval.judge_eval $J/$s.jsonl 2>&1 | tail -1 | tee $J/$s.result.json | cut -c1-400
done

echo "=== $(date) NL2SH-ALFA replay of $MODEL (model on the CPU, teacher as judge; unofficial)"
[ -s $J/alfa.result.json ] || { CUDA_VISIBLE_DEVICES= timeout 1200 uv run python -m n2b.eval.alfa_eval --model $MODEL --data $DATA 2>&1 | tail -1 > $J/alfa.tmp; grep -q '"strict"' $J/alfa.tmp && mv $J/alfa.tmp $J/alfa.result.json; }
cut -c1-300 $J/alfa.result.json 2>/dev/null

[ -n "${NO_WAVE:-}" ] && { echo "=== $(date) teacher session finished (no wave asked)"; return 0; }
echo "=== $(date) dry run of the task wave (${WAVE}dry)"
LIMIT=10 scripts/task1.sh ${WAVE}dry || return 1
# the dry run is read before the full wave starts: `touch data/interim/<wave>dry/GO` to go on at once,
# `touch .../STOP` to end the session; after 25 minutes without either it goes on by itself
for i in $(seq ${GO_WAIT:-150}); do
  [ -e data/interim/${WAVE}dry/GO ] && break
  [ -e data/interim/${WAVE}dry/STOP ] && { echo "=== $(date) stopped after the dry run"; rm -f data/interim/${WAVE}dry/STOP; return 0; }
  sleep 10
done

echo "=== $(date) full task wave $WAVE"
scripts/task1.sh $WAVE || return 1
[ -n "${AFTER:-}" ] && { echo "=== $(date) starting in the background: $AFTER"; nohup $AFTER > data/interim/$WAVE/after.log 2>&1 & }
echo "=== $(date) teacher session finished"
}
main "$@"; exit $?
