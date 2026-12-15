"""Seed pairs from existing sources, filtered hard. Each record: {src, nl, cmd}.

    python -m n2b.data.sources          # counts per source after filtering
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from . import inventory as inv
from .sandbox import syntax_ok

RAW = Path(__file__).resolve().parents[2] / "data/raw"

_BAD_CHARS = re.compile(r"[“”‘’…\t]")
_VAR = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)")
_KNOWN_VARS = {"HOME", "USER", "PATH", "PWD", "SHELL", "HOSTNAME", "RANDOM", "OLDPWD", "EDITOR", "LANG"}


def acceptable(cmd: str, *, max_len: int = 160) -> bool:
    """Structural filter: one line, parses, only core utilities, no stray variables."""
    cmd = cmd.strip()
    if not cmd or len(cmd) > max_len or "\n" in cmd or _BAD_CHARS.search(cmd) or not cmd.isascii():
        return False
    if cmd.endswith("\\") or cmd.startswith("`"):
        return False
    core = set(inv.CORE)
    names = inv.first_tokens(cmd)
    if not names or any(n not in core for n in names):
        return False
    defined = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)=", cmd)) | set(re.findall(r"\b(?:for|read)\s+(\w+)", cmd))
    if any(v not in _KNOWN_VARS and v not in defined for v in _VAR.findall(cmd.replace("\\$", ""))):
        if "awk" not in names and "sed" not in names:  # $1, $NF etc. belong to awk/sed programs
            return False
    return syntax_ok(cmd)


def nl2bash() -> Iterator[dict]:
    nls = (RAW / "nl2bash/all.nl").read_text(encoding="utf-8").splitlines()
    cms = (RAW / "nl2bash/all.cm").read_text(encoding="utf-8").splitlines()
    for nl, cm in zip(nls, cms):
        yield {"src": "nl2bash", "nl": nl.strip(), "cmd": cm.strip()}


def bash_instruct() -> Iterator[dict]:
    seen_groups = Counter()
    with open(RAW / "bash-instruct/bash_dataset.jsonl") as f:
        for line in f:
            d = json.loads(line)
            if d["category"] == "script":
                continue
            seen_groups[d["variant_group"]] += 1
            if seen_groups[d["variant_group"]] > 1:  # one row per template family variant group
                continue
            m = d["messages"]
            yield {"src": "bash-instruct", "nl": m[1]["content"].strip(), "cmd": m[2]["content"].strip()}


def cheatsheets() -> Iterator[dict]:
    for p in sorted((RAW / "cheatsheets/cheatsheets-master").iterdir()):
        if not p.is_file() or p.name not in inv.CORE:
            continue
        desc = None
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("# "):
                desc = line[2:].strip().rstrip(":")
                desc = re.sub(r"^To ", "", desc)
            elif line.strip() and desc and not line.startswith(("---", "tags:", "syntax:")):
                yield {"src": "cheat", "nl": desc, "cmd": line.strip()}
                desc = None


def tldr() -> Iterator[dict]:
    for c in inv.inventory():
        for page in inv.pages_for(c):
            sub = page.name.split()[-1] if " " in page.name else None
            if c == "git" and sub and sub not in inv.GIT_SUB:
                continue
            for d, cmd in page.examples:
                yield {"src": "tldr", "nl": d, "cmd": cmd}


def seeds(find_cap: float = 0.15) -> list[dict]:
    """All filtered seeds, exact-deduplicated, with `find` capped to a share of each source."""
    out, seen = [], set()
    for gen in (nl2bash, bash_instruct, cheatsheets):
        rows = [r for r in gen() if acceptable(r["cmd"]) and 8 <= len(r["nl"]) <= 200]
        finds = [r for r in rows if inv.first_tokens(r["cmd"])[0] == "find"]
        rest = [r for r in rows if inv.first_tokens(r["cmd"])[0] != "find"]
        keep = rest + finds[: int(find_cap * len(rest) / (1 - find_cap))]
        for r in keep:
            k = (r["nl"].lower(), r["cmd"])
            if k not in seen:
                seen.add(k)
                out.append(r)
    return out


if __name__ == "__main__":
    s = seeds()
    print("seeds after filtering:", Counter(r["src"] for r in s), "total", len(s))
    print("top utilities:", Counter(inv.first_tokens(r["cmd"])[0] for r in s).most_common(25))
    print("tldr templates in core:", sum(1 for _ in tldr()))
    import random
    for r in random.Random(0).sample(s, 12):
        print(f"  [{r['src']}] {r['nl']!r} -> {r['cmd']!r}")
