"""Whole dataset on the GPU, no DataLoader.

A packed dataset file (.pt) holds:  ids (1-D uint16, all examples concatenated), off (int64, N+1 offsets),
ctx (int32, N context lengths).  Each example is context tokens followed by target tokens.

Examples are grouped into fixed-length buckets so every batch has a static shape (one compiled graph per
bucket) and little padding. Batches are drawn by sampling indices on the device.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

# (L, K): padded length and the most target tokens an example in the bucket may have. The loss is computed on a
# window of K positions after the context, not on all L (targets are 23% of the tokens). The second group are
# fallbacks for text whose target is the whole sequence (stage-0 pretraining).
BUCKETS = ((32, 24), (48, 32), (64, 40), (96, 56), (128, 64), (192, 80), (256, 96), (512, 160),
           (48, 47), (96, 95), (192, 191), (384, 383), (512, 511))
MIN_BUCKET = 256   # a bucket with fewer examples is not worth a compiled graph: its examples move to a larger one


@dataclass
class Bucket:
    ids: torch.Tensor      # N,L  int32 (padded with pad_id)
    lengths: torch.Tensor  # N    int32
    ctx: torch.Tensor      # N    int32
    L: int
    K: int = 0             # loss window (0: all positions)

    @property
    def n(self) -> int:
        return self.ids.size(0)

    @property
    def tokens(self) -> int:
        return int(self.lengths.sum())


def pack(examples: list[tuple[list[int], list[int]]]) -> dict:
    """examples: [(ctx_ids, tgt_ids)] -> packed dict ready for torch.save."""
    flat, off, ctx = [], [0], []
    for c, t in examples:
        flat.extend(c)
        flat.extend(t)
        off.append(len(flat))
        ctx.append(len(c))
    return {"ids": torch.tensor(flat, dtype=torch.uint16), "off": torch.tensor(off, dtype=torch.int64),
            "ctx": torch.tensor(ctx, dtype=torch.int32)}


def subset(packed: dict, frac: float, seed: int = 0) -> dict:
    """A fixed random share of the examples of a packed file (for data-scaling runs)."""
    if frac >= 1.0:
        return packed
    off, n = packed["off"], packed["ctx"].numel()
    sel = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:max(1, int(n * frac))].sort().values
    lens = off[sel + 1] - off[sel]
    src = torch.repeat_interleave(off[sel], lens) + (torch.arange(int(lens.sum())) - torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens))
    return {"ids": packed["ids"][src], "off": torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(lens, 0)]), "ctx": packed["ctx"][sel]}


def load_buckets(packed: dict, pad_id: int, device, max_len: int = 512, buckets=BUCKETS) -> list[Bucket]:
    ids, off, ctx = packed["ids"].to(torch.int32), packed["off"], packed["ctx"]
    lengths = (off[1:] - off[:-1]).to(torch.int32)
    tgt = lengths - ctx
    left = lengths <= max_len
    cands = sorted((L, K) for L, K in buckets if L <= max_len)   # an example goes to the first bucket that holds it: least padding
    out = []
    for i, (L, K) in enumerate(cands):
        fits = left & (lengths <= L) & (tgt <= K)
        n = int(fits.sum())
        later = any(L2 >= L and K2 >= K for L2, K2 in cands[i + 1:])
        if n == 0 or (n < MIN_BUCKET and later):
            continue
        left = left & ~fits
        sel = torch.nonzero(fits).flatten()
        mat = torch.full((n, L), pad_id, dtype=torch.int32)
        starts, lens = off[sel], lengths[sel].long()
        # vectorised fill: positions (row, col) for every real token
        rows = torch.repeat_interleave(torch.arange(n), lens)
        cols = torch.arange(int(lens.sum())) - torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens)
        src = torch.repeat_interleave(starts, lens) + cols
        mat[rows, cols] = ids[src]
        out.append(Bucket(mat.to(device), lengths[sel].to(device), ctx[sel].to(device), L, K if K < L - 1 else 0))
    assert not bool(left.any()), "an example fits no bucket"
    return out


class Sampler:
    """Draws (K, ids, lengths, ctx) batches of roughly `token_budget` padded tokens, buckets weighted by size."""

    def __init__(self, buckets: list[Bucket], token_budget: int, seed: int = 0):
        self.buckets = buckets
        self.bs = [max(8, token_budget // b.L) for b in buckets]
        w = torch.tensor([float(b.n) / bs for b, bs in zip(buckets, self.bs)])  # batches per epoch in each bucket
        self.probs = w / w.sum()
        self.gen = torch.Generator(device=buckets[0].ids.device).manual_seed(seed)
        self.cpu_gen = torch.Generator().manual_seed(seed)
        self.steps_per_epoch = int(w.sum().ceil())

    def next(self):
        bi = int(torch.multinomial(self.probs, 1, generator=self.cpu_gen))
        b = self.buckets[bi]
        idx = torch.randint(0, b.n, (self.bs[bi],), device=b.ids.device, generator=self.gen)
        return b.K, b.ids[idx], b.lengths[idx], b.ctx[idx]


def iterate(buckets: list[Bucket], batch_tokens: int):
    """Every example once, in order (for evaluation)."""
    for b in buckets:
        bs = max(8, batch_tokens // b.L)
        for i in range(0, b.n, bs):
            yield b.K, b.ids[i:i + bs], b.lengths[i:i + bs], b.ctx[i:i + bs]
