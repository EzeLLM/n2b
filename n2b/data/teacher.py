"""Async client for the local teacher model (OpenAI-compatible, served by `serve-llm`).

Jobs are dicts {"id": str, "system": str, "user": str}. Results are appended to a JSONL
file as {"id", "out"} (parsed JSON) or {"id", "err"}; a rerun skips ids already present,
so a generation run can be stopped and resumed at any time.

Settings come from the environment so the tuned server profile can be plugged in:
  N2B_TEACHER_URL   (default http://127.0.0.1:8000/v1)
  N2B_TEACHER_MODEL (default qwen4)
  N2B_TEACHER_CONC  (default 32)        concurrent requests
  N2B_TEACHER_EXTRA (default '{}')      JSON merged into every request body
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Iterable

import httpx

URL = os.environ.get("N2B_TEACHER_URL", "http://127.0.0.1:8000/v1")
MODEL = os.environ.get("N2B_TEACHER_MODEL", "qwen4")
CONC = int(os.environ.get("N2B_TEACHER_CONC", "32"))
EXTRA = json.loads(os.environ.get("N2B_TEACHER_EXTRA", "{}"))

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)


def parse_json(text: str):
    """Parse the model's reply as JSON, tolerating code fences and leading chatter."""
    t = _FENCE.sub("", text.strip())
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find("{"), t.rfind("}")
        if i >= 0 and j > i:
            return json.loads(t[i:j + 1])
        raise


def done_ids(path: Path) -> set[str]:
    ids = set()
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if "out" in r:
                        ids.add(r["id"])
                except json.JSONDecodeError:
                    pass
    return ids


async def _one(client: httpx.AsyncClient, job: dict, max_tokens: int, temperature: float) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": job["system"]}, {"role": "user", "content": job["user"]}],
        "max_tokens": max_tokens, "temperature": temperature, "top_p": 0.95,
        "response_format": {"type": "json_object"},
        **EXTRA,
    }
    last = ""
    for attempt in range(3):
        try:
            r = await client.post(f"{URL}/chat/completions", json=body)
            r.raise_for_status()
            d = r.json()
            text = d["choices"][0]["message"].get("content") or ""
            return {"id": job["id"], "out": parse_json(text), "tok": d.get("usage", {}).get("completion_tokens", 0)}
        except (httpx.HTTPError, json.JSONDecodeError, KeyError, ValueError) as e:
            last = f"{type(e).__name__}: {str(e)[:200]}"
            await asyncio.sleep(1 + attempt)
    return {"id": job["id"], "err": last}


async def run_jobs(jobs: Iterable[dict], out_path: Path, *, max_tokens: int = 900, temperature: float = 0.8,
                   concurrency: int | None = None, label: str = "") -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(out_path)
    todo = [j for j in jobs if j["id"] not in skip]
    stats = {"total": len(todo), "ok": 0, "err": 0, "tok": 0, "skipped": len(skip)}
    if not todo:
        return stats
    sem = asyncio.Semaphore(concurrency or CONC)
    t0 = time.time()
    limits = httpx.Limits(max_connections=(concurrency or CONC) + 8)
    async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=10), limits=limits) as client:
        with open(out_path, "a") as f:
            async def worker(job):
                async with sem:
                    res = await _one(client, job, max_tokens, temperature)
                # a lone surrogate in an answer cannot be written as UTF-8 (Mon 00:36: it ended a session); replace it
                f.write((json.dumps(res, ensure_ascii=False) + "\n").encode("utf-8", "replace").decode("utf-8"))
                f.flush()  # every result is on disk the moment it arrives
                stats["ok" if "out" in res else "err"] += 1
                stats["tok"] += res.get("tok", 0)
                n = stats["ok"] + stats["err"]
                if n % 200 == 0:
                    f.flush()
                    dt = time.time() - t0
                    print(f"[{label}] {n}/{len(todo)} ok={stats['ok']} err={stats['err']} "
                          f"{stats['tok'] / dt:.0f} tok/s {n / dt:.1f} req/s eta {(len(todo) - n) / (n / dt) / 60:.0f} min",
                          file=sys.stderr, flush=True)
            await asyncio.gather(*(worker(j) for j in todo))
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


def read_results(path: Path) -> dict[str, object]:
    out = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "out" in r:
                    out[r["id"]] = r["out"]
    return out
