"""The bundled manual behind the `man` tool: every usable tldr example, found by tool name or by keywords.

    <|man|> tar <|end|>   -> the page called "tar": its summary and the examples that fit the request best
    (no page of that name -> keyword search over all examples, with the given words)

Keyword search ranks single examples (description + tool summary + tool name), not whole pages, so a request
such as "pull the sound out of a video" can surface the one fitting ffmpeg line. Scoring uses integers only
and a term-weight table written into the bundle, so the Rust harness reproduces it exactly.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path

from .. import protocol as PR
from . import inventory as inv

STOP = set("""a an the of to in on at for from with by and or as is are be it its this that these those into onto
using use via all any each every given specific one new current show display print list get set make create
file files directory directories folder folders path command commands output input e g etc how do i my me can you
u pls plz please want need would like could hey hi thanks thank there here what which where so just some also then
have has will should im id ive called named name""".split())
W_DESC, W_SUMMARY, W_NAME = 3, 1, 3
N_EXAMPLES = 4
_WORD = re.compile(r"[a-z0-9]+")


def stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def tokens(text: str) -> list[str]:
    return [stem(w) for w in _WORD.findall(text.lower()) if w not in STOP]


class Index:
    def __init__(self, pages: dict[str, inv.Page]):
        self.keys = sorted(pages)
        self.pages = pages
        self.lower = {k.lower(): k for k in self.keys}
        self.ex: list[tuple[int, int]] = []                 # (page index, example index), in page order
        self.first: list[int] = []                           # page index -> id of its first example
        self.post: dict[str, list[tuple[int, int]]] = {}     # term -> [(example id, weight)]
        df: dict[str, int] = {}
        for pi, k in enumerate(self.keys):
            p = pages[k]
            self.first.append(len(self.ex))
            name_t, sum_t = set(tokens(k.replace("-", " "))), set(tokens(p.summary))
            for ei, (d, _) in enumerate(p.examples):
                eid = len(self.ex)
                self.ex.append((pi, ei))
                desc_t = set(tokens(d))
                for t in desc_t | name_t | sum_t:
                    w = W_DESC * (t in desc_t) + W_SUMMARY * (t in sum_t) + W_NAME * (t in name_t)
                    self.post.setdefault(t, []).append((eid, w))
                    df[t] = df.get(t, 0) + 1
        n = len(self.ex)
        self.idf = {t: max(1, round(100 * math.log((n - c + 0.5) / (c + 0.5) + 1))) for t, c in df.items()}

    def by_name(self, arg: str) -> str | None:
        return self.lower.get("-".join(arg.lower().split()))

    def search(self, query: str, k: int = N_EXAMPLES) -> list[tuple[str, int]]:
        """Best examples for the words of a query: [(page key, example index)], best first (ties: page order)."""
        score: dict[int, int] = {}
        for t in dict.fromkeys(tokens(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for eid, w in self.post[t]:
                score[eid] = score.get(eid, 0) + idf * w
        top = sorted(score, key=lambda e: (-score[e], e))[:k]
        return [(self.keys[self.ex[e][0]], self.ex[e][1]) for e in top]

    def page_examples(self, key: str, request: str, k: int = N_EXAMPLES) -> list[tuple[str, int]]:
        """The examples of one page that fit the request best (ties: page order)."""
        qt = set(tokens(request))
        scored = sorted((-sum(self.idf.get(t, 0) for t in set(tokens(d)) if t in qt), n)
                        for n, (d, _) in enumerate(self.pages[key].examples))
        return [(key, n) for _, n in scored[:k]]

    def hits(self, arg: str, request: str) -> list[tuple[str, int]]:
        """What <|man|> arg returns: the named tool's examples that fit the request; if no tool has that
        name, a keyword search over the whole manual with arg (or the request when arg is empty)."""
        arg = arg.strip()
        key = self.by_name(arg) if arg else None
        if key:
            return self.page_examples(key, request)
        return self.search(arg or request)

    def render(self, hits: list[tuple[str, int]]) -> str:
        if not hits:
            return "no entry"
        lines = []
        if len({k for k, _ in hits}) == 1:                 # one tool: lead with what it is
            p = self.pages[hits[0][0]]
            lines.append(f"{p.name}: {p.summary[:120]}")
        for k, n in hits:
            d, c = self.pages[k].examples[n]
            lines.append(f"{d}: {c}")
        return PR.clip_obs("\n".join(lines))

    def lookup(self, arg: str, request: str = "") -> str:
        return self.render(self.hits(arg, request))


@lru_cache(maxsize=1)
def index() -> Index:
    return Index(inv.all_pages())


def write_bundle(path: Path) -> dict:
    """The docs file shipped with the harness. Lines:
        H <W_DESC> <W_SUMMARY> <W_NAME> <N_EXAMPLES>
        S <stop word> ...
        T <term> <idf>
        P <key> <TAB> <name> <TAB> <summary> <TAB> <description> \\x1f <command> <TAB> ...    (one per page)
    The harness rebuilds the postings from the text with the same tokenizer; idf comes from the T lines."""
    ix = index()
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"H {W_DESC} {W_SUMMARY} {W_NAME} {N_EXAMPLES}\n")
        f.write("S " + " ".join(sorted(STOP)) + "\n")
        for t in sorted(ix.idf):
            f.write(f"T {t} {ix.idf[t]}\n")
        for k in ix.keys:
            p = ix.pages[k]
            cells = [p.name, p.summary] + [f"{d}\x1f{c}" for d, c in p.examples]
            f.write(f"P {k}\t" + "\t".join(x.replace("\t", " ") for x in cells) + "\n")
    return {"pages": len(ix.keys), "examples": len(ix.ex), "terms": len(ix.idf), "bytes": path.stat().st_size}


if __name__ == "__main__":
    import sys
    ix = index()
    print(len(ix.keys), "pages,", len(ix.ex), "examples,", len(ix.idf), "terms")
    for q in sys.argv[1:] or ["extract audio from video", "print the lines of a file in reverse order", "make this image smaller",
                              "hey can u pull the sound out of holiday.mp4 and save it as an mp3", "print prime factors of 9999",
                              "convert report.pdf to plain text", "shuffle the lines of names.txt randomly",
                              "number the lines of notes.txt", "merge lines of two files side by side", "how long has the machine been up"]:
        print(f"\n### {q!r}\n{ix.lookup('', q)}")
