"""Judged acceptance: a second look at predictions that did not match the reference.

    python -m n2b.eval.judge_eval experiments/teacher/v1-dev.scored.jsonl

Single-reference matching undercounts (`ls -la` for "show everything here" is right but differs from `ls`).
For every non-matching prediction the command is really run in the sandbox and the teacher model is asked whether
it fulfils the request, seeing the folder contents, the real output and file changes, and the reference command
as one known-correct answer. Reported: strict match, and match-or-accepted. Needs the teacher server.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from ..data import sandbox, teacher, verify, wave
from . import exec_eval as E

SYS = """You grade an assistant that turns a plain-English request from a Linux user into one bash command, started in the user's home folder.

You get the request, one command that is known to be a correct answer, and the assistant's command. When it could be executed you also get the relevant folder contents and what the assistant's command really printed and changed.

Accept the assistant's command if a reasonable user would be satisfied: it does what was asked on the right files, with nothing extra that is destructive or surprising. Different but equivalent tools, flags, formatting or extra harmless detail are fine. Reject it if it does something else, acts on the wrong files, misses part of the request, fails, or only partly answers.

Answer with JSON only: {"ok": true} or {"ok": false, "why": "a few words"}"""


def job_for(n: int, r: dict) -> dict | None:
    final = next((a for a in reversed(r["actions"]) if a[0] in ("run", "chg")), None)
    if final is None:
        return None
    cmd = final[1]
    user = f"REQUEST: {r['q']}\nKNOWN CORRECT COMMAND: {r['ref']}\nASSISTANT'S COMMAND: {cmd}\n"
    if r["world"] is not None and sandbox.syntax_ok(cmd) and not verify.needs_syntax_tier(cmd):
        res = sandbox.run(cmd, E.FIX / f"w{r['world']:02d}", timeout=5)
        diff = verify._real_diff(res.fs_diff)
        user += f"FOLDER CONTENTS:\n{wave.relevant_listing(cmd + ' ' + r['ref'], r['world'])}\n"
        user += f"EXIT CODE: {'timeout' if res.timed_out else res.exit_code}\nIT PRINTED:\n{res.stdout[:500] or '(nothing)'}\n"
        if res.stderr.strip():
            user += f"ERRORS:\n{res.stderr[:200]}\n"
        user += f"IT CHANGED: {json.dumps(diff)[:300] if any(diff.values()) else 'nothing'}\n"
    return {"id": f"{n}", "system": SYS, "user": user}


def main():
    path = Path(sys.argv[1])
    rows = [json.loads(l) for l in open(path)]
    jobs = [j for n, r in enumerate(rows) if not r["match"] and (j := job_for(n, r))]
    out = path.with_suffix(".judged.jsonl")
    stats = asyncio.run(teacher.run_jobs(jobs, out, max_tokens=120, temperature=0.0, label="judge-eval"))
    verdict = teacher.read_results(out)
    ok = {int(k) for k, v in verdict.items() if isinstance(v, dict) and v.get("ok") is True}
    n = len(rows)
    strict = sum(r["match"] for r in rows)
    by_kind: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_kind.setdefault(r["kind"], []).append(int(r["match"] or i in ok))
    print(json.dumps({"file": str(path), "n": n, "strict": round(strict / n, 4), "accepted": round((strict + len(ok)) / n, 4),
                      "judged": len(jobs), "by_kind": {k: round(sum(v) / len(v), 4) for k, v in by_kind.items()}, "requests": stats}))


if __name__ == "__main__":
    main()
