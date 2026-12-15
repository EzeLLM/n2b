"""Model invariants: masking, stacked == separate, QAT == export, Rust == PyTorch."""
import os
import random
import subprocess
from pathlib import Path

import pytest
import torch

from n2b.model import export, quant
from n2b.model.model import Config, N2B, schedule
from n2b.train.stacked import Stacked

V = 300
HARNESS = Path(__file__).resolve().parents[1] / "harness/target/release/n2b"


def rand_model(cfg):
    torch.manual_seed(0)
    m = N2B(cfg)
    with torch.no_grad():  # fresh models have zero output projections; give every weight a real value
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return m


def batch(n=4, T=20):
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, V, (n, T), generator=g)
    L = torch.tensor([T, 15, 9, T][:n])
    C = torch.tensor([8, 5, 3, 10][:n])
    return ids, L, C


def test_context_cannot_see_target_and_padding_is_inert():
    m = rand_model(Config(vocab=V, d=64, n_head=2, schedule=(0, 1, 0, 1), loop_embed=True))
    ids, L, C = batch()
    h = m.hidden(ids, L, C)
    changed = ids.clone()
    changed[0, 15] = (changed[0, 15] + 1) % V          # a target token of row 0
    h2 = m.hidden(changed, L, C)
    assert torch.allclose(h[0, :8], h2[0, :8], atol=1e-6) and not torch.allclose(h[0, 15:], h2[0, 15:])
    padded = ids.clone()
    padded[2, 9:] = 0                                   # row 2 has length 9
    assert torch.allclose(m.hidden(padded, L, C)[2, :9], h[2, :9], atol=1e-5)


def test_stacked_equals_separate_models():
    cfgs = [Config(vocab=V, d=64, n_head=2, schedule=schedule("unique", 4)),
            Config(vocab=V, d=64, n_head=2, schedule=schedule("abab", 2, 2), attn="causal"),
            Config(vocab=V, d=64, n_head=2, schedule=schedule("aabb", 2, 2), loop_embed=True, loop_gain=True),
            Config(vocab=V, d=64, n_head=2, schedule=(0, 1, 2, 1))]
    singles = [rand_model(c) for c in cfgs]
    st = Stacked(cfgs, [0, 1, 2, 3])
    for i, m in enumerate(singles):
        st.load_single(i, m.state_dict())
    ids, L, C = batch()
    e = lambda t: t[None].expand(4, *t.shape)
    ls = st(e(ids), e(L), e(C))
    ref = torch.stack([m(ids, L, C) for m in singles])
    assert torch.allclose(ls, ref, atol=1e-5)
    ls.sum().backward(); ref.sum().backward()
    assert torch.allclose(st.qkv.grad[1, 0], singles[1].blocks[0].qkv.weight.grad, atol=1e-6)
    m2 = N2B(cfgs[2]); m2.load_state_dict(st.state_for(2))
    assert torch.allclose(m2(ids, L, C), ref[2], atol=1e-5)


@pytest.mark.parametrize("bits", [8, 4])
def test_qat_forward_equals_exported_weights(tmp_path, bits):
    cfg = Config(vocab=V, d=64, n_head=2, schedule=schedule("abab", 2, 2))
    m = rand_model(cfg)
    ids, L, C = batch()
    torch.save({"cfg": cfg.to_dict(), "state": m.state_dict()}, tmp_path / "m.pt")
    ref = export.load_reference(tmp_path / "m.pt", bits)(ids, L, C)
    quant.enable(m, bits)
    assert torch.allclose(m(ids, L, C), ref, atol=1e-5)
    quant.disable(m)
    st = Stacked([cfg, cfg], [0, 1], [bits, 0]); st.load_single(0, m.state_dict()); st.load_single(1, m.state_dict())
    st.qat_on = True
    e = lambda t: t[None].expand(2, *t.shape)
    sl = st(e(ids), e(L), e(C))
    assert torch.allclose(sl[0], ref, atol=1e-5) and torch.allclose(sl[1], m(ids, L, C), atol=1e-5)


@pytest.mark.skipif(not HARNESS.exists(), reason="harness not built")
@pytest.mark.parametrize("cfg,bits", [
    (Config(vocab=600, d=96, n_head=4, schedule=schedule("unique", 3)), 8),
    (Config(vocab=600, d=96, n_head=4, schedule=schedule("abab", 2, 2), attn="causal", loop_embed=True, loop_gain=True), 8),
    (Config(vocab=600, d=64, n_head=2, schedule=schedule("ends", 4, 2)), 4)])
def test_rust_inference_matches_pytorch(tmp_path, cfg, bits):
    m = rand_model(cfg)
    torch.save({"cfg": cfg.to_dict(), "state": m.state_dict()}, tmp_path / "m.pt")
    export.export(tmp_path / "m.pt", tmp_path / "m.n2b", bits)
    ref = export.load_reference(tmp_path / "m.pt", bits)
    rng = random.Random(0)
    ctxs = [[rng.randrange(600) for _ in range(rng.randint(2, 40))] for _ in range(20)]
    out = subprocess.run([str(HARNESS), "gen-check", str(tmp_path / "m.n2b"), "7"],
                         input="\n".join(" ".join(map(str, c)) for c in ctxs) + "\n", capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-400:]
    for c, line in zip(ctxs, out.stdout.strip().split("\n")):
        rust = [int(x) for x in line.split("|")[1].split()]
        assert ref.generate(torch.tensor(c), 7, 24) == rust


def test_loss_window_equals_full_loss():
    """The loss over a window of k positions after the context equals the loss over all positions (single and stacked)."""
    from n2b.train.stacked import Stacked
    cfg = Config(vocab=V, d=64, n_head=2, schedule=(0, 1))
    m = rand_model(cfg)
    torch.manual_seed(3)
    B, T = 6, 40
    ids = torch.randint(0, V, (B, T), dtype=torch.int32)
    C = torch.tensor([1, 5, 12, 20, 30, 33], dtype=torch.int32)
    L = C + torch.tensor([7, 3, 9, 1, 10, 6], dtype=torch.int32)          # at most 10 target tokens
    full, win = m(ids, L, C), m(ids, L, C, 10)
    assert torch.allclose(full, win, atol=1e-5), (full, win)
    st = Stacked([cfg, cfg], [0, 1])
    e = lambda t: t[None].expand(2, *t.shape)
    assert torch.allclose(st(e(ids), e(L), e(C)), st(e(ids), e(L), e(C), 12), atol=1e-5)


def test_every_example_lands_in_a_bucket_that_holds_its_targets():
    from n2b.train import data_gpu
    torch.manual_seed(0)
    ex = [(list(range(1, 1 + c)), list(range(1, 1 + t))) for c, t in [(5, 3), (20, 30), (10, 100), (300, 20), (2, 400), (40, 8)] * 50]
    bs = data_gpu.load_buckets(data_gpu.pack(ex), 0, "cpu")
    assert sum(b.n for b in bs) == len(ex)
    for b in bs:
        assert int(b.lengths.max()) <= b.L and (b.K == 0 or int((b.lengths - b.ctx).max()) <= b.K)
