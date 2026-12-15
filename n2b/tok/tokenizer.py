"""Tokenizer: trained with WiseTok (BPE), loaded for encoding through tiktoken.

    python -m n2b.tok.tokenizer train data/final/v1/corpus.txt data/final/v1/tok --vocab 8192

The protocol tokens are registered as special tokens, so each is exactly one id and can never be
produced by ordinary text. Total vocabulary = `vocab` BPE tokens + len(SPECIALS).
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import tiktoken

from ..protocol import SPECIALS, PAD, END

# Ways of cutting text into pieces before BPE. The default (GPT-4 style) glues one preceding character to a word:
# " anxiety", "/anxiety", "'anxiety" and "-anxiety" are four different pieces, so a file name has different tokens in
# the request, in a listing and in a path, and copying it means re-spelling it. In the two variants a word has the
# same tokens wherever it stands. Measured (round r0d, 12x384, 6 epochs, one seed): "iso" against the default: dev 71.5
# against 68.1, dev_v2 55.0 against 50.7, manual-page examples 56.7 against 39.1, for 56% more tokens per example;
# "trail" is no better than the default (dev 67.1): gluing anything to a word undoes the gain.
PRE = {
    "iso": r"\p{L}+|\p{N}{1,3}|[^\s\p{L}\p{N}]| |\s+",              # words, digit groups, every punctuation mark and every space alone
    "trail": r"\p{L}+ ?|\p{N}{1,3} ?|[^\s\p{L}\p{N}] ?|\s+",        # the same, but a following space is glued on: no extra tokens
}

WISETOK = os.environ.get("WISETOK", str(Path.home() / ".cargo/bin/wisetok"))


def train(corpus: Path, out: Path, vocab: int = 8192, agg: Path | None = None, pre: str = "gpt4+digits") -> None:
    pre = "regex:" + PRE[pre] if pre in PRE else pre
    cmd = [WISETOK, "train", "--vocab-size", str(vocab), "--output", str(out), "--format", "hf,tiktoken",
           "--pre-tokenizer", pre, "--min-freq", "2"]
    for s in SPECIALS:
        cmd += ["--special-tokens", s]
    cmd += ["--agg-file", str(agg)] if agg and agg.exists() else ["--files", str(corpus)]
    subprocess.run(cmd, check=True)


class Tok:
    def __init__(self, path: Path):
        meta = json.loads((Path(path) / "tiktoken.json").read_text())
        ranks = {}
        for line in open(Path(path) / "tiktoken.bpe"):
            b64, rank = line.split()
            ranks[base64.b64decode(b64)] = int(rank)
        self.special = meta["special_tokens"]
        self.enc = tiktoken.Encoding(name="n2b", pat_str=meta["pattern"], mergeable_ranks=ranks, special_tokens=self.special)
        self.vocab = len(ranks) + len(self.special)
        self.pad_id, self.end_id = self.special[PAD], self.special[END]
        self.plain_actions = (Path(path) / "plain_actions").exists()   # ablation datasets: actions written as text

    def encode(self, text: str) -> list[int]:
        """Text that may contain protocol tokens (trusted, built by our own code)."""
        return self.enc.encode(text, allowed_special="all")

    def encode_plain(self, text: str) -> list[int]:
        """User-supplied text: protocol tokens inside it are treated as ordinary characters."""
        return self.enc.encode(text, disallowed_special=())

    def decode(self, ids: list[int]) -> str:
        return self.enc.decode(ids)

    def id(self, special: str) -> int:
        return self.special[special]


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "train":
        v = int(sys.argv[sys.argv.index("--vocab") + 1]) if "--vocab" in sys.argv else 8192
        train(Path(sys.argv[2]), Path(sys.argv[3]), v)
        t = Tok(Path(sys.argv[3]))
        s = "<|q|>extract the archive here<|look|>ls -p<|end|><|obs|>data.tar.gz notes.txt<|chg|>tar -xzf data.tar.gz<|end|>"
        ids = t.encode(s)
        print("vocab", t.vocab, "| tokens", len(ids), "| roundtrip", t.decode(ids) == s)
        print([t.decode([i]) for i in ids])
