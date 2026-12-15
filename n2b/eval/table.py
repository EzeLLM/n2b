"""Evaluate every model of a run (closed loop) and print one table. Results are cached, so it can be rerun.

    python -m n2b.eval.table experiments/r1-size [--data data/final/v2] [--splits dev user test_docs] [--limit 1500]
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from ..model import quant
from ..tok.tokenizer import Tok
from . import exec_eval as E


def bytes_at(model, bits: int) -> int:
    """Download size of the weights: matrices at `bits` per weight (+ one f32 scale per row), the rest f32."""
    n = 0
    for p in model.parameters():
        n += p.numel() * bits // 8 + p.shape[0] * 4 if p.dim() == 2 else p.numel() * 4
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--data", default=str(E.ROOT / "data/final/v1"))
    ap.add_argument("--splits", nargs="+", default=["dev", "user"])
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--bits", type=int, nargs="+", default=[0],
                    help="weight precisions to evaluate at: 0 = float, 8 / 4 = matrices rounded as the shipped file rounds them. "
                         "A model trained with fake quantisation is always evaluated at its own bit-width too.")
    a = ap.parse_args()
    run, data = Path(a.run), Path(a.data)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tok(data / "tok")
    cache_path = run / "results.jsonl"
    cache = {}
    if cache_path.exists():
        for l in open(cache_path):
            r = json.loads(l)
            cache[(r["model"], r["split"], r["limit"])] = r
    sets = {s: E.load_examples(data, s, a.limit) for s in a.splits}
    models = sorted(p for p in run.glob("*.pt") if p.name not in ("ckpt.pt",))
    with open(cache_path, "a") as f:
        for p in models:
            qb = torch.load(p, map_location="cpu").get("qat_bits", 0)
            for bits in sorted(set(a.bits) | ({qb} if qb else set())):
                label = p.name if not bits else f"{p.stem}@{bits}.pt"
                model = None
                for s, exs in sets.items():
                    if (label, s, a.limit) in cache:
                        continue
                    if model is None:
                        model = E.load_model(p, dev)
                        if bits:   # round the matrices exactly as export.py does
                            for mod in quant._targets(model):
                                mod.weight.data = quant.fake_quant(mod.weight.data, 2 ** (bits - 1) - 1)
                    agg, _ = E.score(exs, E.rollout(model, tok, exs))
                    r = {"model": label, "split": s, "limit": a.limit, "params": sum(x.numel() for x in model.parameters()),
                         "bytes8": bytes_at(model, 8), "bytes4": bytes_at(model, 4), "qat_bits": qb, "eval_bits": bits, **agg}
                    cache[(label, s, a.limit)] = r
                    f.write(json.dumps(r) + "\n"); f.flush()
    # ---- table: one row per arm (seeds averaged)
    arms: dict[str, dict[str, list[dict]]] = {}
    for (m, s, lim), r in cache.items():
        if lim == a.limit and s in a.splits:
            stem, _, at = m[:-3].partition("@")          # "<arm>-s<seed>[@bits].pt"
            arms.setdefault(stem.rsplit("-s", 1)[0] + (f" @{at}bit" if at else ""), {}).setdefault(s, []).append(r)
    head = f"{'arm':28} {'params':>7} {'MB@8':>5} {'MB@4':>5} " + " ".join(f"{s:>16}" for s in a.splits)
    print(head + "\n" + "-" * len(head))
    for arm in sorted(arms):
        any_r = next(iter(arms[arm].values()))[0]
        cells = []
        for s in a.splits:
            v = [r["match"] * 100 for r in arms[arm].get(s, [])]
            cells.append(f"{statistics.mean(v):6.1f} ±{(statistics.stdev(v) if len(v) > 1 else 0):4.1f} n={len(v)}" if v else " " * 16)
        print(f"{arm:28} {any_r['params'] / 1e6:6.2f}M {any_r['bytes8'] / 1e6:5.1f} {any_r['bytes4'] / 1e6:5.1f} " + " ".join(f"{c:>16}" for c in cells))


if __name__ == "__main__":
    main()
