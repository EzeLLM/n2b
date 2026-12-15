"""Single-model training run.

    python -m n2b.train.loop --data data/final/v1 --name base --steps 20000 [--set d=384 schedule=abab:6:2 attn=causal ...]

Writes experiments/<name>/{config.json, log.jsonl, model.pt}. Throughput (target tokens/s and all tokens/s)
is logged so the saturation work can be measured, not assumed.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from ..model import quant
from ..model.model import Config, N2B, schedule
from . import data_gpu

ROOT = Path(__file__).resolve().parents[2]


def parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for p in pairs:
        k, v = p.split("=", 1)
        if k == "schedule":
            kind, n, *loops = v.split(":")
            out[k] = schedule(kind, int(n), int(loops[0]) if loops else 1)
        elif v in ("true", "false"):
            out[k] = v == "true"
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return peak * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t)))


def make_optimizer(model: N2B, lr: float, wd: float, kind: str):
    mats = [p for n, p in model.named_parameters() if p.ndim == 2 and "emb" not in n]
    rest = [p for n, p in model.named_parameters() if not (p.ndim == 2 and "emb" not in n)]
    if kind == "muon":
        # Muon on hidden matrices, AdamW on embeddings / scalars
        return [torch.optim.Muon(mats, lr=lr * 20, weight_decay=wd),
                torch.optim.AdamW(rest, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)]
    return [torch.optim.AdamW([{"params": mats, "weight_decay": wd}, {"params": rest, "weight_decay": 0.0}],
                              lr=lr, betas=(0.9, 0.95), fused=torch.cuda.is_available())]


@torch.no_grad()
def evaluate(model, buckets, batch_tokens: int, amp) -> float:
    model.eval()
    tot, n = 0.0, 0
    for k, ids, lengths, ctx in data_gpu.iterate(buckets, batch_tokens):
        w = int((lengths - ctx).sum())
        with amp:
            tot += float(model(ids, lengths, ctx, k)) * w
        n += w
    model.train()
    return tot / max(1, n)


def train(args) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.recompile_limit = 64   # one graph per (length, loss window) bucket; the default of 8 is too few
    torch.backends.cudnn.allow_tf32 = True
    data = Path(args.data)
    meta = json.loads((data / "meta.json").read_text())
    cfg = Config(vocab=meta["vocab"], name=args.name, **parse_overrides(args.set))
    done = ROOT / "experiments" / args.name / "done.json"
    if args.resume and done.exists():
        print(f"{args.name}: already finished, nothing to do")
        return json.loads(done.read_text())
    train_b = data_gpu.load_buckets(data_gpu.subset(torch.load(data / args.train_file), args.train_frac), meta["pad_id"], dev, cfg.max_len)
    dev_b = data_gpu.load_buckets(torch.load(data / "dev.pt"), meta["pad_id"], dev, cfg.max_len)
    sampler = data_gpu.Sampler(train_b, args.batch_tokens, args.seed)
    model = N2B(cfg).to(dev)
    model.set_drop(args.drop)
    if args.init:  # start from pretrained weights (same architecture)
        model.load_state_dict(torch.load(args.init, map_location=dev)["state"])
    out = ROOT / "experiments" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"model": cfg.to_dict(), "args": vars(args), "params": model.n_params()}, indent=1))
    opts = make_optimizer(model, args.lr, args.wd, args.opt)
    base_lrs = [[g["lr"] for g in o.param_groups] for o in opts]
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
    fwd = torch.compile(model, fullgraph=True, dynamic=False) if (args.compile and dev.type == "cuda") else model
    steps = args.steps or int(args.epochs * sampler.steps_per_epoch)
    print(f"{args.name}: {model.n_params() / 1e6:.2f}M params, {sum(b.n for b in train_b)} train examples "
          f"({sum(b.tokens for b in train_b) / 1e6:.1f}M tokens), {sampler.steps_per_epoch} steps/epoch, {steps} steps", flush=True)
    log = open(out / "log.jsonl", "a")
    start = 0
    ckpt_path = out / "ckpt.pt"
    if args.resume and ckpt_path.exists():  # continue an interrupted run from its last checkpoint
        ck = torch.load(ckpt_path, map_location=dev)
        if ck["qat"]:
            quant.enable(model, args.qat_bits)
            fwd = torch.compile(model, fullgraph=True, dynamic=False) if (args.compile and dev.type == "cuda") else model
        model.load_state_dict(ck["model"])
        for o, st in zip(opts, ck["opts"]):
            o.load_state_dict(st)
        start = ck["step"]
        sampler = data_gpu.Sampler(train_b, args.batch_tokens, args.seed + start)
        print(f"resumed from step {start}", flush=True)

    def checkpoint(step_done: int, qat: bool):
        tmp = out / "ckpt.tmp"
        torch.save({"model": model.state_dict(), "opts": [o.state_dict() for o in opts], "step": step_done, "qat": qat}, tmp)
        tmp.replace(ckpt_path)  # atomic: a crash mid-write cannot corrupt the last good checkpoint

    loss_acc = torch.zeros((), device=dev)
    tok_all = tok_tgt = 0
    t0 = t_last = time.time()
    best, saved_best = float("inf"), False
    qat_start = int(steps * (1 - args.qat_frac)) if args.qat_bits else -1
    rec = {}
    for step in range(start, steps):
        if step == qat_start:  # last part of training sees the rounding the shipped file will apply
            quant.enable(model, args.qat_bits)
            fwd = torch.compile(model, fullgraph=True, dynamic=False) if (args.compile and dev.type == "cuda") else model
            print(f"step {step}: fake quantisation to {args.qat_bits} bits on", flush=True)
        scale = lr_at(step, steps, 1.0, args.warmup)
        for o, bl in zip(opts, base_lrs):
            for g, l in zip(o.param_groups, bl):
                g["lr"] = l * scale
        k, ids, lengths, ctx = sampler.next()
        with amp:
            loss = fwd(ids, lengths, ctx, k)
        loss.backward()
        if args.clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        loss_acc += loss.detach()
        tok_all += ids.numel()
        tok_tgt += int((lengths - ctx).sum()) if step % 50 == 0 else 0  # sampled, to avoid a sync every step
        if (step + 1) % args.log_every == 0 or step + 1 == steps:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            now = time.time()
            rec = {"step": step + 1, "loss": float(loss_acc) / args.log_every, "lr_scale": round(scale, 4),
                   "padded_tok_per_s": round(tok_all / (now - t_last)), "elapsed": round(now - t0, 1)}
            loss_acc.zero_()
            tok_all, t_last = 0, now
            if (step + 1) % args.eval_every == 0 or step + 1 == steps:
                rec["dev_loss"] = evaluate(model, dev_b, args.batch_tokens * 2, amp)
                if rec["dev_loss"] < best and args.keep == "best" and not args.qat_bits:
                    torch.save({"cfg": cfg.to_dict(), "state": model.state_dict(), "qat_bits": 0}, out / "model.pt")
                    saved_best = True
                best = min(best, rec["dev_loss"])
                checkpoint(step + 1, bool(args.qat_bits) and step >= qat_start)
                t_last = time.time()
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    if args.qat_bits:
        quant.disable(model)
    if not saved_best:
        torch.save({"cfg": cfg.to_dict(), "state": model.state_dict(), "qat_bits": args.qat_bits}, out / "model.pt")
    final = {"name": args.name, "dev_loss": rec.get("dev_loss"), "best_dev_loss": best, "params": model.n_params(),
             "seconds": round(time.time() - t0, 1)}
    done.write_text(json.dumps(final))
    return final


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/final/v1"))
    ap.add_argument("--name", default="base")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=10.0)
    ap.add_argument("--batch-tokens", type=int, default=65536)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--opt", default="adamw", choices=["adamw", "muon"])
    ap.add_argument("--drop", type=float, default=0.0, help="residual dropout")
    ap.add_argument("--keep", default="final", choices=["best", "final"], help="which model to save: the last step, or the lowest dev loss (measured worse)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--qat-bits", type=int, default=0, help="fake-quantise weights to this many bits for the last part of training")
    ap.add_argument("--qat-frac", type=float, default=0.1)
    ap.add_argument("--resume", action="store_true", help="continue from experiments/<name>/ckpt.pt if it exists")
    ap.add_argument("--train-file", default="train.pt", help="packed training pairs inside --data (pretrain.pt for stage 0)")
    ap.add_argument("--init", default="", help="model.pt to start from")
    ap.add_argument("--train-frac", type=float, default=1.0, help="train on a fixed random share of the examples")
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="model overrides, e.g. d=256 n_head=4 schedule=abab:6:2 attn=causal")
    return ap


if __name__ == "__main__":
    print(json.dumps(train(parser().parse_args())))
