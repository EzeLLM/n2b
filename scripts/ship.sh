#!/bin/bash
# Picks the model to ship among the final runs, packages it and checks the package end to end.
# Choice: highest mean execution match over the generated dev sets (dev, dev_v2, dev_head, dev_task; 1,000 examples
# each, float weights). The hand-written sets are not used for the choice, so they stay a fair measure of it.
# Exception, stated in the code below: the model trained on v5 is preferred when it is within one point of the best.
# Writes dist/n2b-x86_64-linux.tar.gz and dist/RESULTS.txt. CPU only, apart from one short model pass per set.
cd "$(dirname "$0")/.."
main() {
  export PATH="$HOME/.cargo/bin:$PATH"
  mkdir -p dist
  best=$(uv run python - <<'PY'
import json, glob, collections
score = {}
for f in glob.glob("experiments/r9-final-*/results.jsonl"):
    by = collections.defaultdict(dict)
    for l in open(f):
        r = json.loads(l)
        if r.get("eval_bits", 0) == 0 and r["split"] in ("dev", "dev_v2", "dev_head", "dev_task"):
            by[r["model"]][r["split"]] = r["match"]
    for m, d in by.items():
        if len(d) == 4:
            score[f.rsplit("/", 1)[0] + "/" + m] = sum(d.values()) / 4
for m, s in sorted(score.items(), key=lambda x: -x[1]):
    print(f"# {s:.4f} {m}")
best = max(score, key=score.get) if score else ""
# the v5 model was trained for a skill these four sets do not measure (files named by what they are, in the current
# folder; set dev_here): it is shipped unless it is more than one point (the seed spread) below the best
v5 = [m for m in score if "final-v5" in m]
if v5 and score[v5[0]] >= score[best] - 0.01:
    best = v5[0]
print(best)
PY
)
  echo "$best" | grep '^#' | tee dist/RESULTS.txt
  best=$(echo "$best" | tail -1)
  # SHIP=<model.pt> overrides the choice (the reason is then written by hand in RESEARCH_LOG.md)
  [ -n "${SHIP:-}" ] && { best=$SHIP; echo "choice overridden with SHIP=$SHIP" | tee -a dist/RESULTS.txt; }
  [ -f "$best" ] || { echo "no final model found"; return 1; }
  echo "shipping: $best" | tee -a dist/RESULTS.txt
  scripts/package.sh "$best" data/final/v3 8 n2b 2>&1 | tail -9 | tee -a dist/RESULTS.txt
  for s in user user2 dev_v2 dev; do
    uv run python -m n2b.eval.harness_eval dist/n2b --model "$best" --data data/final/v3 --split $s --limit 300 --threads 4 2>&1 | grep '^{' | tee -a dist/RESULTS.txt
  done
  [ -f data/final/v5/eval_dev_here.jsonl ] && uv run python -m n2b.eval.harness_eval dist/n2b --model "$best" --data data/final/v5 --split dev_here --limit 300 --threads 4 2>&1 | grep '^{' | tee -a dist/RESULTS.txt
  echo "=== $(date) ship finished" | tee -a dist/RESULTS.txt
}
main "$@"; exit $?
