"""Train M models at once as one batched network: every weight carries a leading model dimension.

Why: a 10-50M parameter model leaves most of a 5090 idle. Stacking turns M small matmuls into one
batched matmul, so seeds and ablation arms share the card instead of queueing for it.

Models in a stack must agree on width, heads, depth and vocabulary. They may differ in: seed, learning
rate, weight decay, attention mode (prefix / causal), loop embeddings on or off, and the depth
*schedule* (which unique block runs at each depth step), so "12 unique" versus "6 looped twice" versus
"AABB" all fit in one stack; a model simply never touches the blocks its schedule does not name.

    python -m n2b.train.stacked --data data/final/v1 --name r1 --epochs 8 \
        --arm name=base --arm name=causal attn=causal --arm name=abab schedule=abab:6:2 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model.model import Config
from ..model.quant import fake_quant
from . import data_gpu
from .loop import lr_at, parse_overrides

ROOT = Path(__file__).resolve().parents[2]


def rms(x):
    return F.rms_norm(x, (x.size(-1),))


class Stacked(nn.Module):
    def __init__(self, cfgs: list[Config], seeds: list[int], bits: list[int] | None = None):
        super().__init__()
        self.qat_on = False
        self.drop = 0.0   # residual dropout, one value for the whole stack (training setting)
        c0 = cfgs[0]
        assert all((c.d, c.n_head, c.ff_mult, c.vocab, c.max_len, c.depth) == (c0.d, c0.n_head, c0.ff_mult, c0.vocab, c0.max_len, c0.depth) for c in cfgs), \
            "stacked models must share width, heads, depth, vocabulary"
        self.cfgs, self.M, self.d, self.H, self.depth = cfgs, len(cfgs), c0.d, c0.n_head, c0.depth
        M, d, h, U = self.M, c0.d, int(c0.d * c0.ff_mult), max(c.n_unique for c in cfgs)
        self.U = U

        def init(shape, std, zero=False):
            out = torch.zeros(M, *shape)
            if not zero:
                for m, seed in enumerate(seeds):  # each model gets the init it would get alone with its seed
                    g = torch.Generator().manual_seed(seed * 1000003 + len(shape) * 7919 + shape[-1])
                    out[m] = torch.randn(shape, generator=g) * std
            return nn.Parameter(out)

        self.emb = init((c0.vocab, d), 0.02)
        self.qkv = init((U, 3 * d, d), d ** -0.5 * 0.577)
        self.proj = init((U, d, d), 0, zero=True)
        self.fc = init((U, h, d), d ** -0.5 * 0.577)
        self.out = init((U, d, h), 0, zero=True)
        self.qk_scale = nn.Parameter(torch.full((M, U, c0.n_head), 10.0))
        self.loop_emb = nn.Parameter(torch.zeros(M, self.depth, d))
        self.loop_gain = nn.Parameter(torch.ones(M, self.depth, 2))   # per-step residual gains; stay at 1 for models without loop_gain
        self.out_scale = nn.Parameter(torch.ones(M))
        self.register_buffer("qmax", torch.tensor([float(2 ** (b - 1) - 1) if b else 0.0 for b in (bits or [0] * M)]))  # M, 0 = none
        self.register_buffer("sched", torch.tensor([list(c.schedule) for c in cfgs]))             # M,depth
        self.register_buffer("prefix", torch.tensor([c.attn == "prefix" for c in cfgs]))          # M
        self.register_buffer("use_loop_emb", torch.tensor([float(c.loop_embed) for c in cfgs]))   # M
        self.register_buffer("use_loop_gain", torch.tensor([float(c.loop_gain) for c in cfgs]))   # M
        hd = d // c0.n_head
        inv_freq = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        ang = torch.outer(torch.arange(c0.max_len).float(), inv_freq)
        self.register_buffer("cos", ang.cos()[None, None], persistent=False)
        self.register_buffer("sin", ang.sin()[None, None], persistent=False)

    def w(self, p, ar=None, bi=None):
        """A weight as used in the forward pass: selected per model, fake-quantised for models that ask for it."""
        x = p if ar is None else p[ar, bi]
        if not self.qat_on:
            return x
        return fake_quant(x, self.qmax.view(-1, *([1] * (x.ndim - 1))))

    def rot(self, x):  # MB,H,T,hd
        T = x.size(2)
        cos, sin = self.cos[:, :, :T], self.sin[:, :, :T]
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)

    def mask(self, lengths, ctx_len, T):  # lengths, ctx_len: M,B  ->  MB,1,T,T
        pos = torch.arange(T, device=lengths.device)
        valid = pos[None, None, :] < lengths[..., None]                                   # M,B,T
        allow = (pos[:, None] >= pos[None, :])[None, None]                                # 1,1,T,T causal
        pre = (pos[None, None, None, :] < ctx_len[..., None, None]) & self.prefix[:, None, None, None]
        allow = (allow | pre) & valid[:, :, None, :]
        allow = allow | torch.eye(T, dtype=torch.bool, device=lengths.device)[None, None]
        return allow.flatten(0, 1)[:, None]

    def hidden(self, ids, lengths, ctx_len):  # ids: M,B,T
        M, B, T = ids.shape
        d, H = self.d, self.H
        mask = self.mask(lengths, ctx_len, T)
        ar = torch.arange(M, device=ids.device)
        emb = self.w(self.emb)
        x = rms(emb[ar[:, None, None], ids.long()])                                  # M,B,T,d
        x = x.reshape(M, B * T, d)
        for step in range(self.depth):
            bi = self.sched[:, step]
            x = x + (self.loop_emb[:, step] * self.use_loop_emb[:, None])[:, None, :]
            qkv = torch.bmm(rms(x), self.w(self.qkv, ar, bi).transpose(1, 2))                     # M,BT,3d
            q, k, v = qkv.view(M * B, T, 3, H, d // H).permute(2, 0, 3, 1, 4)             # each MB,H,T,hd
            scale = self.qk_scale[ar, bi].repeat_interleave(B, 0)[:, :, None, None]       # MB,H,1,1
            q, k = self.rot(F.normalize(q, dim=-1)) * scale, self.rot(F.normalize(k, dim=-1))
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
            a = a.transpose(1, 2).reshape(M, B * T, d)
            gain = 1 + (self.loop_gain[:, step] - 1) * self.use_loop_gain[:, None]            # M,2 (exactly 1 where unused)
            a = torch.bmm(a, self.w(self.proj, ar, bi).transpose(1, 2))
            if self.training and self.drop > 0:
                a = F.dropout(a, self.drop)
            x = x + a * gain[:, 0, None, None]
            m = F.relu(torch.bmm(rms(x), self.w(self.fc, ar, bi).transpose(1, 2))).square()
            m = torch.bmm(m, self.w(self.out, ar, bi).transpose(1, 2))
            if self.training and self.drop > 0:
                m = F.dropout(m, self.drop)
            x = x + m * gain[:, 1, None, None]
        return rms(x).view(M, B, T, d)

    def forward(self, ids, lengths, ctx_len, k: int = 0):
        """Per-model mean cross-entropy over target tokens: tensor of shape M. k: loss window, as in N2B.forward."""
        M, B, T = ids.shape
        h = self.hidden(ids, lengths, ctx_len)
        if k and k < T - 1:
            j = torch.arange(k, device=ids.device)[None, None]
            at = (ctx_len[..., None].long() - 1 + j).clamp(0, T - 2)                               # M,B,k
            hw = torch.gather(h, 2, at[..., None].expand(-1, -1, -1, self.d)).reshape(M, B * k, self.d)
            tgt = torch.gather(ids.long(), 2, at + 1).reshape(M, -1)
            w = ((ctx_len[..., None] + j) < lengths[..., None]).float().reshape(M, -1)
        else:
            hw = h[:, :, :-1].reshape(M, B * (T - 1), self.d)
            tgt = ids[:, :, 1:].long().reshape(M, -1)
            pos = torch.arange(1, T, device=ids.device)[None, None]
            w = ((pos >= ctx_len[..., None]) & (pos < lengths[..., None])).float().reshape(M, -1)
        logits = torch.bmm(hw, self.w(self.emb).transpose(1, 2)) * (self.out_scale * self.d ** -0.5 * 16)[:, None, None]
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none").view(M, -1)
        return (loss * w).sum(1) / w.sum(1)

    def state_for(self, m: int) -> dict:
        """State dict of model m in the single-model (N2B) layout."""
        cfg = self.cfgs[m]
        st = {"emb.weight": self.emb[m], "out_scale": self.out_scale[m]}
        for u in range(cfg.n_unique):
            st[f"blocks.{u}.qkv.weight"] = self.qkv[m, u]
            st[f"blocks.{u}.proj.weight"] = self.proj[m, u]
            st[f"blocks.{u}.fc.weight"] = self.fc[m, u]
            st[f"blocks.{u}.out.weight"] = self.out[m, u]
            st[f"blocks.{u}.qk_scale"] = self.qk_scale[m, u].view(1, -1, 1, 1)
        if cfg.loop_embed:
            st["loop_emb"] = self.loop_emb[m]
        if cfg.loop_gain:
            st["loop_gain"] = self.loop_gain[m]
        return {k: v.detach().clone().cpu() for k, v in st.items()}

    def load_single(self, m: int, state: dict):
        """Copy a single-model state dict into slot m (used by the equivalence test)."""
        with torch.no_grad():
            self.emb[m] = state["emb.weight"]
            self.out_scale[m] = state["out_scale"]
            for u in range(self.cfgs[m].n_unique):
                self.qkv[m, u] = state[f"blocks.{u}.qkv.weight"]
                self.proj[m, u] = state[f"blocks.{u}.proj.weight"]
                self.fc[m, u] = state[f"blocks.{u}.fc.weight"]
                self.out[m, u] = state[f"blocks.{u}.out.weight"]
                self.qk_scale[m, u] = state[f"blocks.{u}.qk_scale"].flatten()
            if "loop_emb" in state:
                self.loop_emb[m] = state["loop_emb"]
            if "loop_gain" in state:
                self.loop_gain[m] = state["loop_gain"]


class StackedAdamW:
    """AdamW written out by hand so learning rate and weight decay can differ per model (leading dimension)."""

    def __init__(self, model: Stacked, lr: torch.Tensor, wd: torch.Tensor, betas=(0.9, 0.95), eps=1e-8):
        self.params = [p for p in model.parameters()]
        self.decay = [p.ndim >= 3 and p is not model.emb and p is not model.loop_emb and p is not model.loop_gain and p is not model.qk_scale for p in self.params]
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.lr, self.wd, self.b1, self.b2, self.eps, self.t = lr, wd, betas[0], betas[1], eps, 0

    @torch.no_grad()
    def step(self, lr_scale: float, clip: float):
        self.t += 1
        M = self.lr.numel()
        if clip:
            sq = sum(p.grad.reshape(M, -1).float().square().sum(1) for p in self.params)
            factor = (clip / (sq.sqrt() + 1e-6)).clamp(max=1.0)
        bc1, bc2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, m, v, dec in zip(self.params, self.m, self.v, self.decay):
            shape = (M,) + (1,) * (p.ndim - 1)
            g = p.grad * factor.view(shape) if clip else p.grad
            m.lerp_(g, 1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            lr = (self.lr * lr_scale).view(shape)
            if dec:
                p.mul_(1 - lr * self.wd.view(shape))
            p.sub_(lr * (m / bc1) / ((v / bc2).sqrt() + self.eps))
            p.grad = None


class StackedSampler:
    """Independent batches per model, same bucket for all (static shapes)."""

    def __init__(self, buckets, token_budget: int, M: int, seed: int):
        self.b, self.M = buckets, M
        self.bs = [max(8, token_budget // b.L) for b in buckets]
        w = torch.tensor([float(b.n) / bs for b, bs in zip(buckets, self.bs)])
        self.probs = w / w.sum()
        self.steps_per_epoch = int(w.sum().ceil())
        self.gen = torch.Generator(device=buckets[0].ids.device).manual_seed(seed)
        self.cpu_gen = torch.Generator().manual_seed(seed)

    def next(self):
        bi = int(torch.multinomial(self.probs, 1, generator=self.cpu_gen))
        b = self.b[bi]
        idx = torch.randint(0, b.n, (self.M, self.bs[bi]), device=b.ids.device, generator=self.gen)
        return b.K, b.ids[idx], b.lengths[idx], b.ctx[idx]


@torch.no_grad()
def evaluate(model: Stacked, buckets, batch_tokens: int, amp) -> list[float]:
    tot = torch.zeros(model.M, device=buckets[0].ids.device)
    n = 0
    model.eval()
    for k, ids, lengths, ctx in data_gpu.iterate(buckets, batch_tokens):
        w = int((lengths - ctx).sum())
        e = lambda t: t[None].expand(model.M, *t.shape)
        with amp:
            tot += model(e(ids), e(lengths), e(ctx), k).float() * w
        n += w
    model.train()
    return (tot / max(1, n)).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/final/v1"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--arm", action="append", nargs="+", default=[], help="name=x key=value ... (model overrides, plus lr= wd=)")
    ap.add_argument("--base", nargs="*", default=[], help="overrides applied to every arm")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--batch-tokens", type=int, default=32768, help="padded tokens per model per step")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--drop", type=float, default=0.0, help="residual dropout (an arm may override it with drop=...)")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--qat-frac", type=float, default=0.1)
    ap.add_argument("--resume", action="store_true", help="continue from experiments/<name>/ckpt.pt if it exists")
    ap.add_argument("--init", nargs="*", default=[], help="arm=path/to/model.pt: start that arm from pretrained weights")
    ap.add_argument("--train-file", default="train.pt", help="packed training pairs inside --data (pretrain.pt for stage 0)")
    ap.add_argument("--train-frac", type=float, default=1.0, help="train on a fixed random share of the examples")
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--one-at-a-time", action="store_true",
                    help="train every (arm, seed) as its own process, one after the other, and collect the models in experiments/<name>/ "
                         "(measured on the 5090: one 24M model already saturates the card, and two stacked ones run 30%% slower in total)")
    a = ap.parse_args()
    if a.resume and (ROOT / "experiments" / a.name / "done.json").exists():
        print(f"{a.name}: already finished, nothing to do")
        return
    if a.one_at_a_time and len(a.arm or [1]) * len(a.seeds) > 1:
        import shutil, subprocess, sys
        out = ROOT / "experiments" / a.name
        out.mkdir(parents=True, exist_ok=True)
        t0, finals = time.time(), {}
        for arm in a.arm:
            arm_name = str(parse_overrides(list(arm)).get("name", "arm"))
            for seed in a.seeds:
                sub = f"{a.name}/_{arm_name}-s{seed}"
                cmd = [sys.executable, "-m", "n2b.train.stacked", "--data", a.data, "--name", sub, "--arm", *arm, "--seeds", str(seed),
                       "--epochs", str(a.epochs), "--steps", str(a.steps), "--batch-tokens", str(a.batch_tokens), "--lr", str(a.lr),
                       "--wd", str(a.wd), "--warmup", str(a.warmup), "--clip", str(a.clip), "--drop", str(a.drop), "--log-every", str(a.log_every),
                       "--eval-every", str(a.eval_every), "--qat-frac", str(a.qat_frac), "--train-file", a.train_file,
                       "--train-frac", str(a.train_frac), "--resume"]
                cmd += (["--base", *a.base] if a.base else []) + (["--init", *a.init] if a.init else [])
                cmd += ([] if a.compile else ["--no-compile"]) + (["--cpu"] if a.cpu else [])
                print(f"--- {sub}", flush=True)
                subprocess.run(cmd, check=True)       # a finished sub-run is skipped by its own done.json
                shutil.copy2(ROOT / "experiments" / sub / f"{arm_name}-s{seed}.pt", out / f"{arm_name}-s{seed}.pt")
                finals.update(json.loads((ROOT / "experiments" / sub / "done.json").read_text()).get("final_dev_loss") or {})
        (out / "done.json").write_text(json.dumps({"name": a.name, "final_dev_loss": finals, "seconds": round(time.time() - t0, 1)}))
        print(json.dumps({"name": a.name, "final_dev_loss": finals}))
        return
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.recompile_limit = 64   # one graph per (length, loss window) bucket; the default of 8 is too few
    data = Path(a.data)
    meta = json.loads((data / "meta.json").read_text())
    cfgs, seeds, lrs, wds, names, bits, drops = [], [], [], [], [], [], []
    for arm in (a.arm or [["name=base"]]):
        ov = parse_overrides(list(a.base) + list(arm))
        name, lr, wd = str(ov.pop("name", "arm")), float(ov.pop("lr", a.lr)), float(ov.pop("wd", a.wd))
        b = int(ov.pop("bits", 0))
        drops.append(float(ov.pop("drop", a.drop)))
        for s in a.seeds:
            cfgs.append(Config(vocab=meta["vocab"], name=f"{name}-s{s}", **ov))
            seeds.append(s); lrs.append(lr); wds.append(wd); names.append(f"{name}-s{s}"); bits.append(b)
    assert len(set(drops)) == 1, "models trained in one stack share one dropout value (use --one-at-a-time)"
    model = Stacked(cfgs, seeds, bits).to(dev)
    model.drop = drops[0]
    for m, n in enumerate(names):  # arms listed in --init start from a pretrained single-model file: --init arm=path ...
        src = dict(x.split("=", 1) for x in a.init).get(n.rsplit("-s", 1)[0])
        if src:
            model.load_single(m, {k: v.to(dev) for k, v in torch.load(src, map_location="cpu")["state"].items()})
    train_b = data_gpu.load_buckets(data_gpu.subset(torch.load(data / a.train_file), a.train_frac), meta["pad_id"], dev, cfgs[0].max_len)
    dev_b = data_gpu.load_buckets(torch.load(data / "dev.pt"), meta["pad_id"], dev, cfgs[0].max_len)
    data_seed = 1234 + (7919 * seeds[0] if model.M == 1 else 0)   # a lone model gets its own batch order per seed
    sampler = StackedSampler(train_b, a.batch_tokens, model.M, seed=data_seed)
    opt = StackedAdamW(model, torch.tensor(lrs, device=dev), torch.tensor(wds, device=dev))
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
    fwd = torch.compile(model, fullgraph=True, dynamic=False) if (a.compile and dev.type == "cuda") else model
    steps = a.steps or int(a.epochs * sampler.steps_per_epoch)
    out = ROOT / "experiments" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"args": vars(a), "models": [c.to_dict() for c in cfgs], "lrs": lrs, "wds": wds}, indent=1))
    print(f"{a.name}: {model.M} models x {sum(p.numel() for p in model.parameters()) / model.M / 1e6:.2f}M slots, "
          f"{sampler.steps_per_epoch} steps/epoch, {steps} steps", flush=True)
    log = open(out / "log.jsonl", "a")
    start, ckpt_path = 0, out / "ckpt.pt"
    best, best_step = [float("inf")] * model.M, [0] * model.M   # the saved model of each arm is its best evaluation so far
    if a.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.m, opt.v, opt.t = ck["m"], ck["v"], ck["t"]
        start, model.qat_on = ck["step"], ck["qat_on"]
        best, best_step = ck.get("best", best), ck.get("best_step", best_step)
        sampler = StackedSampler(train_b, a.batch_tokens, model.M, seed=data_seed + start)
        if model.qat_on:
            fwd = torch.compile(model, fullgraph=True, dynamic=False) if (a.compile and dev.type == "cuda") else model
        print(f"resumed from step {start}", flush=True)

    def checkpoint(step_done: int):
        tmp = out / "ckpt.tmp"
        torch.save({"model": model.state_dict(), "m": opt.m, "v": opt.v, "t": opt.t, "step": step_done, "qat_on": model.qat_on,
                    "best": best, "best_step": best_step}, tmp)
        tmp.replace(ckpt_path)

    def save_models(only=None):
        for m, n in enumerate(names):
            if only is None or m in only:
                torch.save({"cfg": cfgs[m].to_dict(), "state": model.state_for(m), "qat_bits": bits[m]}, out / f"{n}.pt")

    acc = torch.zeros(model.M, device=dev)
    tok, t0, t_last, n_acc = 0, time.time(), time.time(), 0
    qat_start = int(steps * (1 - a.qat_frac)) if any(bits) else -1
    rec = {}
    for step in range(start, steps):
        if step == qat_start:
            model.qat_on = True
            best = [float("inf") if b else x for b, x in zip(bits, best)]   # a quantised arm must ship a model from the quantised phase
            fwd = torch.compile(model, fullgraph=True, dynamic=False) if (a.compile and dev.type == "cuda") else model
            print(f"step {step}: fake quantisation on for arms with bits set", flush=True)
        k, ids, lengths, ctx = sampler.next()
        with amp:
            loss = fwd(ids, lengths, ctx, k)
        loss.sum().backward()
        opt.step(lr_at(step, steps, 1.0, a.warmup), a.clip)
        acc += loss.detach().float()
        n_acc += 1
        tok += ids.numel()
        last = step + 1 == steps
        if (step + 1) % a.log_every == 0 or last:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            now = time.time()
            rec = {"step": step + 1, "padded_tok_per_s": round(tok / (now - t_last)), "elapsed": round(now - t0, 1),
                   "loss": {n: round(v, 4) for n, v in zip(names, (acc / n_acc).tolist())}}
            acc.zero_(); tok, n_acc = 0, 0
            if (step + 1) % a.eval_every == 0 or last:
                dl = evaluate(model, dev_b, a.batch_tokens, amp)
                rec["dev_loss"] = {n: round(v, 4) for n, v in zip(names, dl)}
                better = [m for m in range(model.M) if dl[m] < best[m]]
                for m in better:
                    best[m], best_step[m] = dl[m], step + 1
                # The arm's file is the latest model. Lowest dev loss is NOT the best model here: a 2-epoch run scored 5 points
                # lower than a 6-epoch run whose dev loss had been rising since epoch 2.7 (r0c-ep2 against r0-lr). The model
                # with the lowest dev loss is kept beside it, in bestloss/, so the two can be compared.
                save_models()
                (out / "bestloss").mkdir(exist_ok=True)
                for m in better:
                    torch.save({"cfg": cfgs[m].to_dict(), "state": model.state_for(m), "qat_bits": bits[m]}, out / "bestloss" / f"{names[m]}.pt")
                checkpoint(step + 1)
            t_last = time.time()
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
    save_models()
    final = {"name": a.name, "final_dev_loss": rec.get("dev_loss") if start < steps else None,
             "best_dev_loss": {n: round(b, 4) for n, b in zip(names, best)}, "best_step": dict(zip(names, best_step)), "steps": steps,
             "seconds": round(time.time() - t0, 1)}
    (out / "done.json").write_text(json.dumps(final))
    print(json.dumps(final))


if __name__ == "__main__":
    main()
