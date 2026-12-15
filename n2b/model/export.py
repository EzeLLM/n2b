"""Export a trained model to the single flat file the Rust harness reads.

    python -m n2b.model.export experiments/base/model.pt out/model.n2b [--bits 8]

File layout:  b"N2B1" | u32 header length | header JSON | tensor data
Matrices are stored as signed integers with one float scale per output row (weight = int * scale);
`--bits 4` packs two values per byte. Everything else is float32. The harness converts to float32 at load.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

from .model import Config, N2B


def quantize_rows(w: torch.Tensor, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row quantisation. Returns (int8 values in [-qmax, qmax], float32 scale per row)."""
    qmax = 2 ** (bits - 1) - 1
    w = w.detach().float().cpu()
    scale = w.abs().amax(dim=1).clamp_min(1e-12) / qmax
    q = torch.round(w / scale[:, None]).clamp(-qmax, qmax).to(torch.int8)
    return q.numpy(), scale.numpy().astype(np.float32)


def dequantize_state(state: dict, bits: int) -> dict:
    """What the harness will actually compute with: every matrix replaced by its quantised value."""
    out = {}
    for k, v in state.items():
        if v.ndim == 2 and "loop" not in k:
            q, s = quantize_rows(v, bits)
            out[k] = torch.from_numpy(q.astype(np.float32) * s[:, None]).to(v.dtype)
        else:
            out[k] = v
    return out


def export(ckpt: Path, out: Path, bits: int = 8) -> dict:
    ck = torch.load(ckpt, map_location="cpu")
    cfg = Config.from_dict(ck["cfg"])
    tensors, blobs, offset = [], [], 0
    for name, v in ck["state"].items():
        v = v.detach().float().cpu()
        if v.ndim == 2 and "loop" not in name:
            q, s = quantize_rows(v, bits)
            if bits == 4:
                flat = (q.reshape(-1).astype(np.int16) + 8).astype(np.uint8)
                if flat.size % 2:
                    flat = np.append(flat, np.uint8(8))
                data = (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8).tobytes()
            else:
                data = q.tobytes()
            blob = s.tobytes() + data
            dtype = f"i{bits}"
        else:
            blob = v.numpy().astype(np.float32).tobytes()
            dtype = "f32"
        tensors.append({"name": name, "shape": list(v.shape), "dtype": dtype, "offset": offset, "bytes": len(blob)})
        blobs.append(blob)
        offset += len(blob)
    header = json.dumps({"cfg": cfg.to_dict(), "bits": bits, "tensors": tensors}).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(b"N2B1" + struct.pack("<I", len(header)) + header)
        for b in blobs:
            f.write(b)
    return {"file": str(out), "bytes": out.stat().st_size, "params": sum(int(np.prod(t["shape"])) for t in tensors), "bits": bits}


def load_reference(ckpt: Path, bits: int) -> N2B:
    """PyTorch model carrying exactly the weights the exported file encodes (for parity tests and quantised eval)."""
    ck = torch.load(ckpt, map_location="cpu")
    m = N2B(Config.from_dict(ck["cfg"]))
    m.load_state_dict(dequantize_state(ck["state"], bits))
    return m.eval()


if __name__ == "__main__":
    bits = int(sys.argv[sys.argv.index("--bits") + 1]) if "--bits" in sys.argv else 8
    print(json.dumps(export(Path(sys.argv[1]), Path(sys.argv[2]), bits)))
