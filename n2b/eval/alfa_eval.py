"""NL2SH-ALFA test (300 tasks), replayed locally without Docker. UNOFFICIAL: see the notes below.

    python -m n2b.eval.alfa_eval --teacher                                  # the teacher model as translator
    python -m n2b.eval.alfa_eval --model experiments/x/model.pt --data data/final/v2

The decision rule is the official one (icalfa 0.3.6, BashEnv.get_reward): a task counts only if
  1. the model's command changes the same paths as the gold command,
  2. files added by both have equal content, and
  3. the commands are equal, or their outputs (stdout+stderr) are equal, or a judge model says the model's
     command accomplishes the task (same instructions as the official judge prompt).
Differences from the official run: the environment is rebuilt in bubblewrap on this host (see
data/fixtures/alfa/REPLAY_REPORT.md), and the judge is the local teacher model, not gpt-4-0613.
Both a strict score (no judge) and the judged score are printed; neither is comparable digit for digit
with published numbers.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import protocol as PR
from ..data import docs, teacher
from . import alfa_sandbox as A

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/alfa"
TRANSLATE_SYS = ("Your task is to translate a natural language instruction to a Bash command. You will receive an instruction in "
                 "English and output a Bash command that can be run in a Linux terminal. "
                 'Answer with JSON only: {"command": "..."}')
JUDGE_SYS = ("You will be given a task, two Bash commands, and the output of the two Bash commands. The first command is the ground "
             "truth. If the second command accomplishes the task, return true. Otherwise, return false. "
             'Answer with JSON only: {"result": true} or {"result": false}')


def gold_of(t: dict) -> str:
    return t.get("icalfa_gold", t["bash"])


def teacher_predictions(tasks: list[dict], tag: str) -> list[str]:
    jobs = [{"id": str(t["idx"]), "system": TRANSLATE_SYS, "user": t["nl"]} for t in tasks]
    asyncio.run(teacher.run_jobs(jobs, OUT / f"{tag}.pred.jsonl", max_tokens=300, temperature=0.0, label="alfa"))
    ans = teacher.read_results(OUT / f"{tag}.pred.jsonl")
    return [(ans.get(str(t["idx"])) or {}).get("command", "") if isinstance(ans.get(str(t["idx"])), dict) else "" for t in tasks]


def model_predictions(tasks: list[dict], model_path: str, data: str) -> list[str]:
    """Closed loop: `look` probes run inside the task's own image, `man` reads the bundled manual, `ask` gives up."""
    import torch
    from ..tok.tokenizer import Tok
    from . import exec_eval as E
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = Tok(Path(data) / "tok"), E.load_model(Path(model_path), dev)
    kinds = {tok.id(v): k for k, v in PR.ACTIONS.items()}
    ctx = [[tok.id(PR.Q)] + tok.encode_plain(t["nl"]) for t in tasks]
    final = ["" for _ in tasks]
    active = list(range(len(tasks)))
    for _ in range(PR.MAX_STEPS):
        if not active:
            break
        gen = E.greedy_batch(model, [ctx[i] for i in active], tok.end_id, tok.pad_id)
        nxt = []
        for i, g in zip(active, gen):
            kind = kinds.get(g[0]) if g else None
            body = g[1:-1] if g and g[-1] == tok.end_id else g[1:]
            arg = tok.decode([x for x in body if x < tok.vocab - len(tok.special)]) if g else ""
            if kind in PR.FINAL:
                final[i] = arg
            elif kind == "look":
                r = A.run_alfa_task(tasks[i]["idx"], arg, docker_quoting=False, snapshot_fs=False, timeout=5)
                obs = PR.PROBE_FAILED if r.exit_code != 0 else PR.clip_obs(r.stdout) if r.stdout.strip() else PR.NOTHING
                ctx[i] = ctx[i] + g + [tok.id(PR.OBS)] + tok.encode_plain(obs)
                nxt.append(i)
            elif kind == "man":
                ctx[i] = ctx[i] + g + [tok.id(PR.OBS)] + tok.encode_plain(docs.index().lookup(arg, tasks[i]["nl"]))
                nxt.append(i)
        active = [i for i in nxt if len(ctx[i]) < model.cfg.max_len - 8]
    return final


def changes(r) -> dict[str, str]:
    b, a = r.fs_before, r.fs_after
    out = {p: "added" for p in a if p not in b}
    out.update({p: "removed" for p in b if p not in a})
    out.update({p: "changed" for p in a if p in b and a[p] != b[p]})
    return out


def score(tasks: list[dict], preds: list[str], tag: str) -> dict:
    built = time.time() - 1800

    def run_pair(tp):
        t, pred = tp
        gold = gold_of(t)
        g = A.run_alfa_task(t["idx"], gold, merge_stderr=True, built_at=built)
        if not pred.strip():
            return {"files": False, "content": False, "same_cmd": False, "same_out": False, "gout": g.stdout, "mout": ""}
        m = A.run_alfa_task(t["idx"], pred, merge_stderr=True, built_at=built)
        cg, cm = changes(g), changes(m)
        both_added = [p for p in cg if cg[p] in ("added", "changed") and cm.get(p) == cg[p]]
        return {"files": cg == cm, "content": all(g.fs_after.get(p) == m.fs_after.get(p) for p in both_added),
                "same_cmd": gold == pred, "same_out": g.stdout == m.stdout, "gout": g.stdout, "mout": m.stdout}

    with ThreadPoolExecutor(max_workers=8) as pool:
        rs = list(pool.map(run_pair, zip(tasks, preds)))
    jobs = []
    for t, p, r in zip(tasks, preds, rs):
        if p.strip() and r["files"] and r["content"] and not (r["same_cmd"] or r["same_out"]):
            jobs.append({"id": str(t["idx"]), "system": JUDGE_SYS,
                         "user": f"Task: {t['nl']}, Ground Truth Command: {gold_of(t)}, Model Command: {p}, "
                                 f"Ground Truth Command Output: {r['gout'][:1000]}, Model Command Output: {r['mout'][:1000]}"})
    judged = {}
    if jobs:
        try:
            asyncio.run(teacher.run_jobs(jobs, OUT / f"{tag}.judge.jsonl", max_tokens=30, temperature=0.0, label="alfa-judge"))
            judged = {k: bool(v.get("result")) for k, v in teacher.read_results(OUT / f"{tag}.judge.jsonl").items() if isinstance(v, dict)}
        except Exception as e:  # no teacher server: strict score only
            print(f"judge unavailable ({type(e).__name__}); strict score only")
    strict = [r["files"] and r["content"] and (r["same_cmd"] or r["same_out"]) for r in rs]
    full = [s or (r["files"] and r["content"] and judged.get(str(t["idx"]), False)) for s, r, t in zip(strict, rs, tasks)]
    with open(OUT / f"{tag}.scored.jsonl", "w") as f:
        for t, p, s, a in zip(tasks, preds, strict, full):
            f.write(json.dumps({"idx": t["idx"], "nl": t["nl"], "gold": gold_of(t), "pred": p, "strict": s, "judged": a}) + "\n")
    n = len(tasks)
    return {"tag": tag, "n": n, "strict": round(sum(strict) / n, 4), "judged": round(sum(full) / n, 4),
            "sent_to_judge": len(jobs), "judge_answers": len(judged), "empty_predictions": sum(not p.strip() for p in preds)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", action="store_true")
    ap.add_argument("--model", default="")
    ap.add_argument("--data", default=str(ROOT / "data/final/v1"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = A.load_tasks()
    tag = a.tag or ("teacher" if a.teacher else Path(a.model).parent.name + "-" + Path(a.model).stem)
    preds = teacher_predictions(tasks, tag) if a.teacher else model_predictions(tasks, a.model, a.data)
    preds = [" ".join(p.strip().splitlines()) if isinstance(p, str) else "" for p in preds]
    print(json.dumps(score(tasks, preds, tag)))


if __name__ == "__main__":
    main()
