"""The n2b transformer: small, pre-norm, RoPE, QK-norm, tied embeddings, optional weight sharing.

Depth is described by a *schedule*: the index of the unique block applied at each depth step.
  unique 12 layers : (0,1,2,...,11)
  ABAB  6x2        : (0,1,2,3,4,5,0,1,2,3,4,5)     whole stack applied twice
  AABB  6x2        : (0,0,1,1,2,2,3,3,4,4,5,5)     each block applied twice in a row
  ends unique      : (0,1,2,3,2,3,2,3,4,5)         looped middle

Attention mode: "prefix" lets context tokens see the whole context (bidirectional) while the
action being generated is causal; "causal" is plain left-to-right.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 8192
    d: int = 384
    n_head: int = 6
    ff_mult: float = 4.0
    schedule: tuple[int, ...] = tuple(range(12))
    max_len: int = 512
    attn: str = "prefix"          # "prefix" | "causal"
    loop_embed: bool = False      # learned vector added at each depth step (helps shared blocks know where they are)
    loop_gain: bool = False       # per-depth-step residual gains (cheap per-loop relaxation)
    name: str = "base"

    @property
    def n_unique(self) -> int:
        return max(self.schedule) + 1

    @property
    def depth(self) -> int:
        return len(self.schedule)

    def to_dict(self):
        d = asdict(self)
        d["schedule"] = list(self.schedule)
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d)
        d["schedule"] = tuple(d["schedule"])
        return Config(**d)


def schedule(kind: str, n_unique: int, loops: int = 1) -> tuple[int, ...]:
    if kind == "unique":
        return tuple(range(n_unique))
    if kind == "abab":
        return tuple(range(n_unique)) * loops
    if kind == "aabb":
        return tuple(i for i in range(n_unique) for _ in range(loops))
    if kind == "ends":  # first and last block unique, middle blocks looped
        mid = tuple(range(1, n_unique - 1)) * loops
        return (0,) + mid + (n_unique - 1,)
    raise ValueError(kind)


def rms(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


class Rotary(nn.Module):
    def __init__(self, head_dim: int, max_len: int):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        ang = torch.outer(torch.arange(max_len).float(), inv_freq)
        self.register_buffer("cos", ang.cos()[None, None], persistent=False)  # 1,1,T,hd/2
        self.register_buffer("sin", ang.sin()[None, None], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # B,H,T,hd
        T = x.size(2)
        cos, sin = self.cos[:, :, :T], self.sin[:, :, :T]
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d, h = cfg.d, int(cfg.d * cfg.ff_mult)
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, h, bias=False)
        self.out = nn.Linear(h, d, bias=False)
        self.qk_scale = nn.Parameter(torch.full((1, cfg.n_head, 1, 1), 10.0))
        self.drop = 0.0   # residual dropout, set by the trainer (N2B.set_drop); a training setting, not saved with the model
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, mask, rot: Rotary, gain=None):
        B, T, D = x.shape
        q, k, v = self.qkv(rms(x)).view(B, T, 3, self.n_head, D // self.n_head).permute(2, 0, 3, 1, 4)
        q, k = rot(F.normalize(q, dim=-1)) * self.qk_scale, rot(F.normalize(k, dim=-1))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
        a = self.proj(a.transpose(1, 2).reshape(B, T, D))
        if self.training and self.drop > 0:
            a = F.dropout(a, self.drop)
        x = x + (a if gain is None else a * gain[0])
        m = self.out(F.relu(self.fc(rms(x))).square())
        if self.training and self.drop > 0:
            m = F.dropout(m, self.drop)
        return x + (m if gain is None else m * gain[1])


def attention_mask(lengths: torch.Tensor, ctx_len: torch.Tensor, T: int, mode: str) -> torch.Tensor:
    """Boolean B,1,T,T: True where position i may attend to position j."""
    pos = torch.arange(T, device=lengths.device)
    valid = pos[None, :] < lengths[:, None]                              # B,T   real (non-pad) tokens
    allow = pos[None, :, None] >= pos[None, None, :]                     # causal part
    if mode == "prefix":
        allow = allow | (pos[None, None, :] < ctx_len[:, None, None])    # everyone sees the whole context
    allow = allow & valid[:, None, :]
    allow = allow | torch.eye(T, dtype=torch.bool, device=lengths.device)[None]  # pad rows attend to themselves
    return allow[:, None]


class N2B(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_unique))
        self.rot = Rotary(cfg.d // cfg.n_head, cfg.max_len)
        self.loop_emb = nn.Parameter(torch.zeros(cfg.depth, cfg.d)) if cfg.loop_embed else None
        self.loop_gain = nn.Parameter(torch.ones(cfg.depth, 2)) if cfg.loop_gain else None
        self.out_scale = nn.Parameter(torch.tensor(1.0))

    def set_drop(self, p: float):
        for b in self.blocks:
            b.drop = float(p)

    def hidden(self, ids, lengths, ctx_len):
        mask = attention_mask(lengths, ctx_len, ids.size(1), self.cfg.attn)
        x = rms(self.emb(ids))
        for step, bi in enumerate(self.cfg.schedule):
            if self.loop_emb is not None:
                x = x + self.loop_emb[step]
            x = self.blocks[bi](x, mask, self.rot, None if self.loop_gain is None else self.loop_gain[step])
        return rms(x)

    def forward(self, ids, lengths, ctx_len, k: int = 0):
        """Mean cross-entropy over target tokens (positions after the context).
        k > 0: only a window of k positions after the context goes through the output layer; the caller guarantees
        that no example has more than k target tokens (data_gpu buckets do), so the result is the same."""
        T = ids.size(1)
        h = self.hidden(ids, lengths, ctx_len)
        if k and k < T - 1:
            j = torch.arange(k, device=ids.device)[None]
            at = (ctx_len[:, None].long() - 1 + j).clamp(0, T - 2)                # hidden position that predicts target j
            hw = torch.gather(h, 1, at[..., None].expand(-1, -1, h.size(-1)))
            tgt = torch.gather(ids.long(), 1, at + 1)
            w = ((ctx_len[:, None] + j) < lengths[:, None]).float()
        else:
            hw, tgt = h[:, :-1], ids[:, 1:].long()
            pos = torch.arange(1, T, device=ids.device)[None]
            w = ((pos >= ctx_len[:, None]) & (pos < lengths[:, None])).float()
        logits = F.linear(hw, self.emb.weight) * (self.out_scale * self.cfg.d ** -0.5 * 16)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none")
        return (loss * w.reshape(-1)).sum() / w.sum()

    @torch.no_grad()
    def generate(self, ctx: torch.Tensor, end_id: int, max_new: int = 96) -> list[int]:
        """Greedy decode for one context (1-D tensor of ids). Reference implementation, not optimised."""
        ids, n_ctx, out = ctx[None].clone(), ctx.numel(), []
        for _ in range(max_new):
            T = ids.size(1)
            if T >= self.cfg.max_len:
                break
            lengths = torch.tensor([T], device=ids.device)
            h = self.hidden(ids, lengths, torch.tensor([n_ctx], device=ids.device))
            logits = F.linear(h[:, -1], self.emb.weight)
            nxt = int(logits.argmax(-1))
            out.append(nxt)
            if nxt == end_id:
                break
            ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device, dtype=ids.dtype)], dim=1)
        return out

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def describe(cfg: Config) -> str:
    m = N2B(cfg)
    n = m.n_params()
    return (f"{cfg.name}: d={cfg.d} heads={cfg.n_head} unique={cfg.n_unique} depth={cfg.depth} attn={cfg.attn} "
            f"params={n / 1e6:.2f}M  int8={n / 1e6:.1f}MB  4bit={n / 2e6:.1f}MB")


if __name__ == "__main__":
    for cfg in [Config(name="base-12x384"),
                Config(name="loop-6x2-384", schedule=schedule("abab", 6, 2)),
                Config(name="loop-6x2-544", d=544, n_head=8, schedule=schedule("abab", 6, 2)),
                Config(name="tiny-6x256", d=256, n_head=4, schedule=schedule("unique", 6)),
                Config(name="big-16x512", d=512, n_head=8, schedule=schedule("unique", 16))]:
        print(describe(cfg))
    m = N2B(Config(vocab=512, d=64, n_head=2, schedule=(0, 1, 0, 1), loop_embed=True, loop_gain=True))
    ids = torch.randint(0, 512, (3, 20)); L = torch.tensor([20, 12, 7]); C = torch.tensor([10, 5, 3])
    print("loss", float(m(ids, L, C)))
    # prefix mode must not leak the target into the context: changing target tokens leaves context states alone
    h1 = m.hidden(ids, L, C); ids2 = ids.clone(); ids2[0, 15] = (ids2[0, 15] + 1) % 512
    h2 = m.hidden(ids2, L, C)
    print("ctx unchanged:", bool(torch.allclose(h1[0, :10], h2[0, :10], atol=1e-6)), "| target changed:", not torch.allclose(h1[0, 15:], h2[0, 15:]))
    # padding must not change real positions
    ids3 = ids.clone(); ids3[2, 7:] = 0
    print("pad-invariant:", bool(torch.allclose(m.hidden(ids3, L, C)[2, :7], h1[2, :7], atol=1e-5)))
