"""Derived datasets for ablations: the same examples and the same tokenizer, trajectories encoded differently.

    python -m n2b.data.variant --src data/final/v2 --out data/final/v2-plain  --plain-actions   # actions as text, not reserved tokens
    python -m n2b.data.variant --src data/final/v2 --out data/final/v2-noman  --drop man         # the model never opens the manual
    python -m n2b.data.variant --src data/final/v2 --out data/final/v2-nolook --drop look        # the model never looks
    python -m n2b.data.variant --src data/final/v2 --out data/final/v2-docs25 --keep-docs 0.25   # fewer manual-page examples

Evaluation files are shared with the source dataset (same requests, same references), so scores are comparable.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch

from ..tok import tokenizer as T
from ..train import data_gpu
from . import build


PRE = T.PRE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plain-actions", action="store_true")
    ap.add_argument("--drop", choices=["man", "look"], default=None)
    ap.add_argument("--keep-docs", type=float, default=1.0, help="share of the manual-page training examples to keep")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--head-repeat", type=int, default=3, help="as in build.py: copies of each head/repo example in the training tensors")
    ap.add_argument("--repeat", nargs="*", default=[], metavar="KIND=N", help="copies of each training example of a kind, e.g. head=8 repo=8 basic=2")
    ap.add_argument("--pre", choices=sorted(PRE), default=None, help="train a new tokenizer on the same corpus with another way of cutting text into pieces")
    ap.add_argument("--vocab", type=int, default=8192)
    a = ap.parse_args()
    src, out = Path(a.src).resolve(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.pre:
        T.train(src / "corpus.txt", out / "tok", a.vocab, pre="regex:" + PRE[a.pre])
    else:
        shutil.copytree(src / "tok", out / "tok", dirs_exist_ok=True)
    if a.plain_actions:
        (out / "tok" / "plain_actions").write_text("actions are written as text in this dataset\n")
    for f in list(src.glob("eval_*.jsonl")) + [src / "examples.jsonl", src / "pretrain.pt"]:
        if f.exists() and not (out / f.name).exists():
            os.symlink(f, out / f.name)
    tok = T.Tok(out / "tok")
    repeat = {"head": a.head_repeat, "repo": a.head_repeat} | {k: int(v) for k, v in (x.split("=") for x in a.repeat)}
    report = {"repeat": repeat, "src": str(src), "plain_actions": a.plain_actions, "drop": a.drop, "keep_docs": a.keep_docs}
    by_split = {"train": [], "dev": []}
    for line in open(src / "examples.jsonl"):
        ex = json.loads(line)
        if ex["split"] in by_split:
            by_split[ex["split"]].append(ex)
    for split, name in (("train", "train.pt"), ("dev", "dev.pt")):
        pairs = []
        for ex in by_split[split]:
            steps = ex["steps"]
            if split == "train" and ex["kind"] == "docs" and build.h(ex["id"] + "keep") % 1000 >= a.keep_docs * 1000:
                continue
            if a.drop:
                if a.drop == "look" and ex["kind"] == "notfound":
                    continue                      # that example is about a look that fails
                steps = [s for s in steps if s["t"] != a.drop]
            rep = repeat.get(ex["kind"], 1) if split == "train" else 1
            for c, t in build.encode_traj(tok, ex["q"], steps, plain_actions=a.plain_actions):
                if len(c) + len(t) <= a.max_len:
                    pairs += [(c, t)] * rep
        torch.save(data_gpu.pack(pairs), out / name)
        report[f"pairs_{split}"] = len(pairs)
        report[f"tokens_{split}"] = sum(len(c) + len(t) for c, t in pairs)
    meta = json.loads((src / "meta.json").read_text())
    meta.update(variant={"plain_actions": a.plain_actions, "drop": a.drop, "pre": a.pre}, vocab=tok.vocab, pad_id=tok.pad_id, end_id=tok.end_id,
                specials=tok.special)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
