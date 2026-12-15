"""Ceiling reference: the teacher model answers the same evaluation examples, scored by the same scorer.

    python -m n2b.eval.teacher_baseline --data data/final/v1 --split dev --limit 1000

The teacher is given the full listing of the user's home folder (our model has to `look` for it), so this is
an upper reference, not a like-for-like comparison. Answers are saved (resumable) under experiments/teacher/.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from ..data import fixtures as fx, teacher
from . import exec_eval as E

SYS = """You turn a plain-English request from a Linux user into ONE bash command line.
- The current directory is the user's home folder. Use relative paths as they appear in the listing; never invent file names.
- One line. Join steps with && when the request has several steps. No explanations, no comments, no placeholders.
- If the request cannot be carried out without asking the user something (an essential name or value is missing from the request), do not guess: ask one short question instead.
Answer with JSON only: {"command": "..."} or {"ask": "..."}"""


def jobs_for(exs: list[dict]) -> list[dict]:
    jobs = []
    for ex in exs:
        listing = f"Home folder listing:\n{fx.tree(E.FIX / f'w{ex['world']:02d}')}\n\n" if ex["world"] is not None else ""
        jobs.append({"id": ex["id"], "system": SYS, "user": f"{listing}Request: {ex['q']}"})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(E.ROOT / "data/final/v1"))
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=1000)
    a = ap.parse_args()
    exs = E.load_examples(Path(a.data), a.split, a.limit)
    out = E.ROOT / "experiments/teacher" / f"{Path(a.data).name}-{a.split}.jsonl"
    stats = asyncio.run(teacher.run_jobs(jobs_for(exs), out, max_tokens=300, temperature=0.0, label=f"teacher:{a.split}"))
    ans = teacher.read_results(out)
    res = []
    for ex in exs:
        o = ans.get(ex["id"])
        o = o if isinstance(o, dict) else {}
        if isinstance(o.get("command"), str) and o["command"].strip():
            cmd = " ".join(o["command"].strip().splitlines())
            res.append({"actions": [("run", cmd)], "final": ("run", cmd)})
        elif isinstance(o.get("ask"), str):
            res.append({"actions": [("ask", o["ask"])], "final": None})
        else:
            res.append({"actions": [], "final": None})
    agg, ms = E.score(exs, res)
    agg.pop("kind_ok", None)
    print(json.dumps({"model": "teacher", "split": a.split, "requests": stats, **agg}))
    with open(out.with_suffix(".scored.jsonl"), "w") as f:
        for ex, r, m in zip(exs, res, ms):
            f.write(json.dumps({"q": ex["q"], "ref": ex["steps"][-1]["arg"], "world": ex["world"], "actions": r["actions"],
                                "match": m["match"], "kind": ex["kind"]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
