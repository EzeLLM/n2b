"""End-to-end check of the packaged harness: the real binary, on the real files of a test home, inside the sandbox.

    python -m n2b.eval.harness_eval dist/n2b --model experiments/x/model.pt --data data/final/v3 --split user2

For every request the binary is started as a user would start it (`n2b --print <request>`: it prints the command it
would run), and its answer is compared with what the PyTorch model gives in the evaluator's closed loop. The two
differ in everything but the weights: Rust tokenizer, int8 matrices, Rust probes and path repair. Requests on which
the model asks a question are counted separately (the binary has nobody to ask here).
Reported: agreement, the harness's own execution match, and seconds per request on this machine's CPU.
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from ..data import sandbox
from ..tok.tokenizer import Tok
from . import exec_eval as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("package", help="folder with n2b, model.n2b, tiktoken.*, docs.tsv")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="user2")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--threads", type=int, default=1, help="1 = honest latency; more = faster check")
    a = ap.parse_args()
    data = Path(a.data)
    tok = Tok(data / "tok")
    exs = [e for e in E.load_examples(data, a.split, a.limit) if e["world"] is not None]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = E.rollout(E.load_model(Path(a.model), dev), tok, exs, fix_paths=True)
    homes: dict[int, Path] = {}
    tmp = Path(tempfile.mkdtemp(prefix="n2b-e2e-", dir=sandbox.SCRATCH_BASE))
    try:
        for w in {e["world"] for e in exs}:
            homes[w] = tmp / f"w{w}"
            shutil.copytree(E.FIX / f"w{w:02d}", homes[w], symlinks=True)
            shutil.copytree(a.package, homes[w] / ".n2b")

        def one(ex):
            t0 = time.time()
            r = sandbox.run(f"~/.n2b/n2b --dir ~/.n2b --print {shlex.quote(ex['q'])}", homes[ex["world"]], timeout=60, snapshot_fs=False)
            line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "none\t" + r.stderr.strip()[-200:]
            kind, _, cmd = line.partition("\t")
            return kind, cmd, time.time() - t0

        with ThreadPoolExecutor(a.threads) as pool:
            got = list(pool.map(one, exs))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    res2 = [{"actions": [(k, c)] if k in ("run", "chg") else [], "final": (k, c) if k in ("run", "chg") else None} for k, c, _ in got]
    agg, ms = E.score(exs, res2)
    n = same = asked = 0
    diffs = []
    for ex, r, (k, c, _) in zip(exs, ref, got):
        final = r["final"]
        if any(kk == "ask" for kk, _ in r["actions"]) or final is None:
            asked += 1
            continue
        n += 1
        if (k, c) == tuple(final):
            same += 1
        else:
            diffs.append({"q": ex["q"], "pytorch": list(final), "harness": [k, c]})
    secs = sorted(t for _, _, t in got)
    print(json.dumps({"split": a.split, "n": len(exs), "asked_or_none_in_pytorch": asked, "compared": n, "same_command": same,
                      "harness_match": agg["match"], "pytorch_match": E.score(exs, ref)[0]["match"],
                      "seconds_median": round(secs[len(secs) // 2], 2), "seconds_p90": round(secs[int(len(secs) * 0.9)], 2), "seconds_max": round(secs[-1], 2)}))
    for d in diffs[:25]:
        print("  DIFF", json.dumps(d))


if __name__ == "__main__":
    main()
