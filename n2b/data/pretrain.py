"""Stage-0 text for language-model pretraining: English about the shell, before the task itself.

    python -m n2b.data.pretrain --data data/final/v2           # writes <data>/pretrain.pt

Sources, all local: this machine's manual pages (sections 1, 5, 7, 8), every tldr page, and the training requests
with their commands. Text is cut into pieces; each piece becomes (context = its beginning, target = the rest),
the same shape the task uses, so the same trainer and attention pattern apply.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .. import protocol as PR
from ..tok import tokenizer as T
from ..train import data_gpu
from . import docs

ROOT = Path(__file__).resolve().parents[2]
MAN_CACHE = ROOT / "data/interim/man_text.jsonl"
_OVERSTRIKE = re.compile(r".\x08")


def _render(path: str) -> str:
    try:
        r = subprocess.run(["man", "-l", "--nh", "--nj", path], capture_output=True, text=True, timeout=20,
                           env={**os.environ, "MANWIDTH": "100", "LC_ALL": "C.UTF-8", "MANPAGER": "cat", "PAGER": "cat"})
    except (subprocess.TimeoutExpired, OSError):
        return ""
    text = _OVERSTRIKE.sub("", r.stdout)
    return text if text.isascii() or sum(c.isascii() for c in text) > 0.98 * len(text) else ""


def man_pages() -> list[str]:
    if MAN_CACHE.exists():
        return [json.loads(l)["text"] for l in open(MAN_CACHE)]
    files = [str(p) for sec in ("man1", "man5", "man7", "man8") for p in sorted(Path("/usr/share/man", sec).glob("*")) if p.is_file()]
    with ThreadPoolExecutor(max_workers=16) as pool:
        texts = [t for t in pool.map(_render, files) if len(t) > 400]
    MAN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(MAN_CACHE, "w") as f:
        for t in texts:
            f.write(json.dumps({"text": t}) + "\n")
    return texts


def paragraphs(text: str, max_chars: int = 1200) -> list[str]:
    """Blank-line separated blocks, merged up to max_chars, with layout whitespace collapsed."""
    out, cur = [], ""
    for block in re.split(r"\n\s*\n", text):
        block = "\n".join(" ".join(l.split()) for l in block.splitlines() if l.strip())
        if not block:
            continue
        if len(cur) + len(block) > max_chars and cur:
            out.append(cur)
            cur = ""
        cur = (cur + "\n" + block) if cur else block
    if cur:
        out.append(cur)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/final/v1"))
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--max-pieces", type=int, default=600_000)
    a = ap.parse_args()
    data = Path(a.data)
    tok = T.Tok(data / "tok")
    rng = random.Random(0)
    pieces: list[str] = []
    mans = man_pages()
    for t in mans:
        pieces += paragraphs(t)
    n_man = len(pieces)
    for page in docs.index().pages.values():
        pieces.append(page.render(8))
    n_tldr = len(pieces) - n_man
    for l in open(data / "examples.jsonl"):   # the task's own language, as plain text: request, then the command
        ex = json.loads(l)
        if ex["split"] == "train":
            pieces.append(ex["q"] + "\n" + ex["steps"][-1]["arg"])
    n_task = len(pieces) - n_man - n_tldr
    rng.shuffle(pieces)
    pieces = pieces[: a.max_pieces]
    q, end = tok.id(PR.Q), tok.end_id
    pairs = []
    for p in pieces:
        ids = tok.encode_plain(p)[: a.max_len - 3]
        if len(ids) < 12:
            continue
        cut = rng.randint(4, max(4, min(len(ids) // 2, 96)))    # short context, long target: most tokens carry loss
        pairs.append(([q] + ids[:cut], [tok.id(PR.RUN)] + ids[cut:] + [end]))
    torch.save(data_gpu.pack(pairs), data / "pretrain.pt")
    print(json.dumps({"man_pages": len(mans), "pieces_man": n_man, "pieces_tldr": n_tldr, "pieces_task": n_task,
                      "pairs": len(pairs), "tokens": sum(len(c) + len(t) for c, t in pairs)}))


if __name__ == "__main__":
    main()
