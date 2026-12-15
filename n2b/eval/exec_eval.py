"""Closed-loop evaluation: the model acts, tools are really answered, the final command is really run.

    python -m n2b.eval.exec_eval --model experiments/base/model.pt --data data/final/v1 --split dev [--limit 2000]

Primary metric `exec_match`: the model's final command and the reference, each run in a fresh copy of the
same world, print the same thing and leave the same files. For commands that cannot run in the sandbox
(packages, network, services) the metric falls back to exact match after whitespace normalisation.
"""
from __future__ import annotations

import argparse
import functools
import json
import re
import shlex
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

from .. import protocol as PR
from ..data import build, docs, inventory as inv, sandbox, verify
from ..model.model import Config, N2B
from ..tok.tokenizer import Tok
from . import repair

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "data/fixtures"
ORDER_WORDS = re.compile(r"\b(sort|head|tail|shuf)\b")


def load_model(path: Path, device) -> N2B:
    ck = torch.load(path, map_location=device)
    m = N2B(Config.from_dict(ck["cfg"])).to(device)
    m.load_state_dict(ck["state"])
    return m.eval()


@torch.no_grad()
def greedy_batch(model: N2B, ctxs: list[list[int]], end_id: int, pad_id: int, max_new: int = 80, bs: int = 256) -> list[list[int]]:
    """Greedy continuation for many contexts at once (no KV cache: sequences are short and the model tiny)."""
    dev = next(model.parameters()).device
    outs: list[list[int]] = [[] for _ in ctxs]
    order = sorted(range(len(ctxs)), key=lambda i: len(ctxs[i]))
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        seqs = [list(ctxs[i]) for i in idx]
        n_ctx = torch.tensor([len(x) for x in seqs], device=dev)
        alive = [len(x) < model.cfg.max_len for x in seqs]
        for _ in range(max_new):
            if not any(alive):
                break
            T = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), T), pad_id, dtype=torch.int32, device=dev)
            for r, x in enumerate(seqs):
                ids[r, :len(x)] = torch.tensor(x, dtype=torch.int32)
            lengths = torch.tensor([len(x) for x in seqs], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                hdn = model.hidden(ids, lengths, n_ctx)
            last = hdn[torch.arange(len(seqs), device=dev), lengths - 1].float()
            nxt = F.linear(last, model.emb.weight.float()).argmax(-1).tolist()
            for r, t in enumerate(nxt):
                if alive[r]:
                    seqs[r].append(t)
                    outs[idx[r]].append(t)
                    if t == end_id or len(seqs[r]) >= model.cfg.max_len:
                        alive[r] = False
    return outs


@torch.no_grad()
def beam(model: N2B, ctx: list[int], end_id: int, width: int = 4, max_new: int = 80) -> list[tuple[float, list[int]]]:
    """Beam search for one context: finished continuations [(log-probability, tokens incl. end)], best first."""
    dev = next(model.parameters()).device
    scale = float(model.out_scale) * model.cfg.d ** -0.5 * 16
    live, done = [(0.0, [])], []
    n_ctx = torch.tensor([len(ctx)], device=dev)
    for _ in range(max_new):
        if not live or len(ctx) + len(live[0][1]) >= model.cfg.max_len:
            break
        ids = torch.tensor([ctx + t for _, t in live], dtype=torch.int32, device=dev)
        lengths = torch.full((len(live),), ids.size(1), device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            hdn = model.hidden(ids, lengths, n_ctx.expand(len(live)))
        logp = torch.log_softmax(F.linear(hdn[:, -1].float(), model.emb.weight.float()) * scale, -1)
        top = torch.topk(logp, width, dim=-1)
        cand = sorted(((lp + float(v), toks + [int(i)]) for (lp, toks), vs, is_ in zip(live, top.values.tolist(), top.indices.tolist())
                       for v, i in zip(vs, is_)), key=lambda x: -x[0])[:width]
        live = []
        for lp, toks in cand:
            (done if toks[-1] == end_id else live).append((lp, toks))
        if len(done) >= width and (not live or done[0][0] >= live[0][0]):
            break
        done.sort(key=lambda x: -x[0])
    return sorted(done, key=lambda x: -x[0])[:width]


def command_ok(cmd: str) -> bool:
    """The check the harness can make without running anything: the line parses and every program on it exists."""
    return bool(cmd.strip()) and sandbox.syntax_ok(cmd) and verify.structural(cmd, allow_held_out=True) is None


def tool_reply(kind: str, arg: str, world: int | None, q: str = "") -> str:
    if kind == "man":
        return docs.index().lookup(arg, q)
    if kind == "look":
        if world is None:
            return "not available"
        return build.probe_reply(world, arg.strip())
    return ""


_PLAIN = re.compile(r"(look|man|ask|run|chg): ?")


def run_fails(cmd: str, world: int | None) -> bool:
    """What the harness sees after running a read-only command: it exited with an error. (Commands that cannot run in
    the sandbox, such as sudo or network ones, are never counted as failed here.)"""
    if world is None or not command_ok(cmd) or verify.needs_syntax_tier(cmd):
        return not command_ok(cmd)
    return _outcome(cmd, world)[0] not in (0, None)


def rollout(model: N2B, tok: Tok, examples: list[dict], max_steps: int = PR.MAX_STEPS, beam_width: int = 0, check: bool = True,
            retry: bool = False, fix_paths: bool = False) -> list[dict]:
    """Returns per example: {"actions": [(kind, arg)], "final": (kind, cmd) | None}.
    beam_width > 1 with check (the shipped design): greedy decoding, and only when the final command does not pass
    `command_ok` the best beam candidate that passes takes its place. Without check: plain beam search for final
    commands; res["beams"] keeps the candidates, to measure what a perfect chooser could gain."""
    kinds = {tok.id(v): k for k, v in PR.ACTIONS.items()}
    ctx = [[tok.id(PR.Q)] + tok.encode_plain(ex["q"]) for ex in examples]
    res = [{"actions": [], "final": None} for _ in examples]
    active = list(range(len(examples)))
    for _ in range(max_steps):
        if not active:
            break
        gen = greedy_batch(model, [ctx[i] for i in active], tok.end_id, tok.pad_id)
        text = lambda t: tok.decode([x for x in t[1:] if x < tok.vocab - len(tok.special)])
        if beam_width > 1 and retry:
            # retry mode: a read-only command is run; if it exits with an error, the next read-only candidate of the
            # beam that runs cleanly takes its place (the harness can do exactly this, since `run` commands are executed anyway)
            for n, i in enumerate(active):
                g, w = gen[n], examples[i]["world"]
                if not g or kinds.get(g[0]) != "run" or not run_fails(text(g), w):
                    continue
                finals = [t for _, t in beam(model, ctx[i], tok.end_id, beam_width) if kinds.get(t[0]) == "run"]
                res[i]["retried"] = True
                gen[n] = next((t for t in finals if t != g and not run_fails(text(t), w)), g)
        elif beam_width > 1:
            for n, i in enumerate(active):
                g = gen[n]
                is_final = bool(g) and kinds.get(g[0]) in PR.FINAL
                if check and not (is_final and not command_ok(text(g))):
                    continue                      # fallback mode: the beam is consulted only when the greedy command fails the check
                finals = [t for _, t in beam(model, ctx[i], tok.end_id, beam_width) if kinds.get(t[0]) in PR.FINAL]
                res[i]["beams"] = [(kinds[t[0]], text(t)) for t in finals]
                if check:
                    gen[n] = next((t for t in finals if command_ok(text(t))), g)
                elif finals and is_final:
                    gen[n] = finals[0]            # plain beam search (for comparison and for the oracle number)
        todo = []
        for i, g in zip(active, gen):
            if tok.plain_actions:   # ablation: the action is ordinary text, "look: ls -p"
                text = tok.decode([t for t in g if t < tok.vocab - len(tok.special)])
                pm = _PLAIN.match(text)
                kind, arg = (pm.group(1), text[pm.end():]) if pm else (None, "")
            else:
                kind = kinds.get(g[0]) if g else None
                body = g[1:-1] if g and g[-1] == tok.end_id else g[1:]
                arg = tok.decode([t for t in body if t < tok.vocab - len(tok.special)]) if g else ""
            if kind is None:
                continue  # malformed: no action token
            if fix_paths and kind in ("look", "run", "chg") and examples[i]["world"] is not None and not tok.plain_actions:
                fixed = repair.repair(arg, FIX / f"w{examples[i]['world']:02d}", examples[i]["q"])   # what the harness does before running
                if fixed != arg:
                    res[i]["repaired"] = res[i].get("repaired", 0) + 1
                    arg, g = fixed, [g[0]] + tok.encode_plain(fixed) + [tok.end_id]   # the model sees the corrected line from here on
            res[i]["actions"].append((kind, arg))
            if kind in PR.FINAL:
                res[i]["final"] = (kind, arg)
            elif kind in ("look", "man"):
                todo.append((i, kind, arg, g))
            elif kind == "ask":
                # the simulated user answers only where the example has an answer; elsewhere a question ends the episode
                ans = next((s_.get("obs") for s_ in examples[i]["steps"] if s_["t"] == "ask"), None)
                if ans is not None and sum(k == "ask" for k, _ in res[i]["actions"]) == 1:
                    todo.append((i, kind, arg, g))
        with ThreadPoolExecutor(max_workers=12) as pool:
            replies = list(pool.map(lambda t: next(s_["obs"] for s_ in examples[t[0]]["steps"] if s_["t"] == "ask") if t[1] == "ask"
                                    else tool_reply(t[1], t[2], examples[t[0]]["world"], examples[t[0]]["q"]), todo))
        active = []
        for (i, kind, arg, g), rep in zip(todo, replies):
            ctx[i] = ctx[i] + g + [tok.id(PR.REPLY[kind])] + tok.encode_plain(rep)
            if len(ctx[i]) < model.cfg.max_len - 8:
                active.append(i)
    return res


def norm(cmd: str) -> str:
    """Text of a command with quoting and spacing differences removed ('admin' == admin, a  b == a b)."""
    try:
        return " ".join(shlex.quote(t) for t in shlex.split(cmd))
    except ValueError:
        return " ".join(cmd.split())


_SAME = [  # spellings that do the same thing; used only where no execution can settle it (kinds head and repo)
    (re.compile(r"\bgit switch -c\b"), "git checkout -b"), (re.compile(r"\bgit switch\b"), "git checkout"),
    (re.compile(r"\bgit checkout -- "), "git checkout "), (re.compile(r"\bgit restore (?=[^-])"), "git checkout "),
    (re.compile(r"\bgit restore --staged\b"), "git reset HEAD"), (re.compile(r"\bgit reset HEAD -- "), "git reset HEAD "),
    (re.compile(r"\bgit clone --branch\b"), "git clone -b"), (re.compile(r"(\bgit log\b.*?) -n ?(\d+)"), r"\1 -\2"),
    (re.compile(r"\bgit push --set-upstream\b"), "git push -u"), (re.compile(r"\bgit branch --delete\b"), "git branch -d"),
    (re.compile(r"\bgit commit --message\b"), "git commit -m"), (re.compile(r"\bgit add --all\b"), "git add -A"),
    (re.compile(r"^(echo \$USER|id -un)$"), "whoami"), (re.compile(r"^who$"), "w"), (re.compile(r"^echo \$PWD$"), "pwd"),
    (re.compile(r"^ls -al$"), "ls -la"), (re.compile(r"^(sudo )?apt-get\b"), r"\1apt"),
]


def same_spelling(a: str, b: str) -> bool:
    def canon(c: str) -> str:
        c = " ".join(c.split())
        for rx, to in _SAME:
            c = rx.sub(to, c)
        return norm(c)
    return canon(a) == canon(b)


ARCHIVE = re.compile(r"\.(tar|gz|tgz|zip|bz2|xz|zst|7z|rar)$")
_GIT_DIR = re.compile(r"(^|/)\.git/.*$")


_CWD_MARK = "\x1fcwd "


def _outcome(cmd: str, world: int):
    """(exit code or None on timeout, stdout, {path: signature}) of one run in a fresh copy of the world.
    The folder the shell ends up in counts as state, so `cd somewhere` is comparable."""
    wrapped = cmd + "\n__rc=$?; printf '\\n\\037cwd %s\\n' \"$PWD\"; exit $__rc"
    r = sandbox.run(wrapped, FIX / f"w{world:02d}", timeout=5)
    out, _, cwd = r.stdout.rpartition("\n" + _CWD_MARK)
    if not _:
        out, cwd = r.stdout, ""
    diff = verify._real_diff(r.fs_diff)
    state: dict[str, str] = {"<cwd>": cwd.strip()}
    for p in set(diff["added"]) | set(diff["changed"]):
        if _GIT_DIR.search(p):  # object names depend on the clock: record only that this repository changed
            state[_GIT_DIR.sub(r"\1.git", p)] = "git"
        else:
            state[p] = r.fs_after.get(p, "")
    for p in diff["removed"]:
        state[_GIT_DIR.sub(r"\1.git", p) if _GIT_DIR.search(p) else p] = "git" if _GIT_DIR.search(p) else "removed"
    return (None if r.timed_out else r.exit_code), out.strip(), state


@functools.lru_cache(maxsize=400_000)
def _ref_outcome(ref: str, world: int):
    """The reference is run twice: anything that differs between the two runs (time, pids, random) is volatile."""
    a, b = _outcome(ref, world), _outcome(ref, world)
    volatile = frozenset(p for p in a[2] if a[2][p] != b[2].get(p))
    return a, a[1] != b[1], volatile


def same_result(pred: str, ref: str, world: int) -> bool:
    (code_r, out_r, st_r), out_volatile, volatile = _ref_outcome(ref, world)
    code_p, out_p, st_p = _outcome(pred, world)
    if code_p is None or code_p != code_r:
        return False
    if set(st_r) != set(st_p):  # must create, change and remove exactly the same paths
        return False
    for p, sig in st_r.items():  # ... with the same content, except archives (embedded timestamps) and volatile files
        if st_p[p] != sig and p not in volatile and not ARCHIVE.search(p):
            return False
    if out_r == out_p:
        return True
    if out_volatile:  # output depends on time or pids: fall back to the text of the command
        return norm(pred) == norm(ref) or verify.template(pred) == verify.template(ref)
    if not ORDER_WORDS.search(pred + ref) and sorted(out_r.splitlines()) == sorted(out_p.splitlines()):
        return True
    return False


USER_SETS = {"user": (ROOT / "evalsets/user_w24.tsv", 24), "user2": (ROOT / "evalsets/user_w204.tsv", 204)}


def load_examples(data: Path, split: str, limit: int = 0) -> list[dict]:
    """Evaluation examples of a dataset split, or a hand-written set ("user": first-generation world 24,
    "user2": second-generation test world 204, whose layout and names never occur in training)."""
    if split in USER_SETS:
        path, world = USER_SETS[split]
        exs = []
        for line in open(path):
            if not line.strip() or line.startswith("#"):
                continue
            q, ref, *alts = line.rstrip("\n").split("\t")
            v = verify.verify(ref, world)
            exs.append({"id": f"{split}-{build.h(q) % 10**10}", "q": q, "world": world, "kind": split, "tier": v["tier"],
                        "util": (inv.first_tokens(ref) or ["?"])[0], "tpl_seen": True, "held_out": False, "alts": alts,
                        "steps": [{"t": "chg" if v["mutating"] else "run", "arg": ref}]})
        return exs
    exs = [json.loads(l) for l in open(data / f"eval_{split}.jsonl")]
    exs.sort(key=lambda e: build.h(e["id"]))
    return exs[:limit] if limit else exs


def score(examples: list[dict], results: list[dict]) -> dict:
    def judge(pair):
        ex, r = pair
        ref_kind, ref = ex["steps"][-1]["t"], ex["steps"][-1]["arg"]
        m = {"final": r["final"] is not None, "exact": False, "match": False, "kind_ok": False, "syntax": False,
             "looked": any(k == "look" for k, _ in r["actions"]), "manned": any(k == "man" for k, _ in r["actions"]),
             "ref_look": any(s["t"] == "look" for s in ex["steps"]),
             "asked": any(k == "ask" for k, _ in r["actions"]), "ref_ask": any(s["t"] == "ask" for s in ex["steps"])}
        if ref_kind == "ask":   # not a task: the whole right answer is the question
            m["match"] = bool(r["actions"]) and r["actions"][0][0] == "ask" and r["final"] is None
            m["exact"] = m["match"] and norm(r["actions"][0][1]) == norm(ref)
            return m
        if r["final"]:
            kind, cmd = r["final"]
            m["kind_ok"] = kind == ref_kind
            refs = [ref] + list(ex.get("alts", []))  # hand-written sets may list several accepted commands
            m["exact"] = any(norm(cmd) == norm(x) for x in refs)
            if not m["exact"] and ex["kind"] in ("head", "repo", "task"):
                m["exact"] = any(same_spelling(cmd, x) for x in refs)
            m["syntax"] = sandbox.syntax_ok(cmd)
            if m["exact"]:
                m["match"] = True
            elif ex["tier"] == "exec" and ex["world"] is not None and m["syntax"] and verify.structural(cmd, allow_held_out=True) is None:
                m["match"] = any(same_result(cmd, x, ex["world"]) for x in refs)
        if m["ref_ask"]:  # the right behaviour is to ask first and then, given the user's answer, produce the command
            m["match"] = m["match"] and m["asked"]
        return m

    with ThreadPoolExecutor(max_workers=12) as pool:
        ms = list(pool.map(judge, zip(examples, results), chunksize=8))
    n = len(ms)
    agg = {"n": n}
    for k in ("match", "exact", "final", "syntax", "kind_ok", "looked", "manned"):
        agg[k] = round(sum(m[k] for m in ms) / max(1, n), 4)
    need = [m for m in ms if m["ref_look"]]
    agg["look_recall"] = round(sum(m["looked"] for m in need) / max(1, len(need)), 4)
    asks = [m for m in ms if m["ref_ask"]]
    agg["ask_recall"] = round(sum(m["asked"] for m in asks) / max(1, len(asks)), 4)
    agg["ask_false"] = round(sum(m["asked"] for m in ms if not m["ref_ask"]) / max(1, n - len(asks)), 4)
    agg["look_false"] = round(sum(m["looked"] for m in ms if not m["ref_look"]) / max(1, n - len(need)), 4)
    for field in ("kind", "tier"):
        groups = Counter(ex[field] for ex in examples)
        agg[f"by_{field}"] = {g: round(sum(m["match"] for ex, m in zip(examples, ms) if ex[field] == g) / c, 4) for g, c in groups.items()}
    agg["grounded"] = round(sum(m["match"] for m in need) / max(1, len(need)), 4)
    agg["tpl_seen"] = round(sum(m["match"] for ex, m in zip(examples, ms) if ex.get("tpl_seen")) / max(1, sum(bool(ex.get("tpl_seen")) for ex in examples)), 4)
    agg["tpl_unseen"] = round(sum(m["match"] for ex, m in zip(examples, ms) if not ex.get("tpl_seen")) / max(1, sum(not ex.get("tpl_seen") for ex in examples)), 4)
    return agg, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/final/v1"))
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--dump", default="")
    ap.add_argument("--beam", type=int, default=0, help="beam width for every action (0 = greedy)")
    ap.add_argument("--no-check", action="store_true", help="with --beam: take the most probable command even if it does not parse")
    ap.add_argument("--repair", action="store_true", help="correct misspelt or wrongly-cased existing path parts before running (as the harness does)")
    ap.add_argument("--retry", action="store_true", help="with --beam: when a read-only command exits with an error, try the next beam candidate")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tok(Path(a.data) / "tok")
    model = load_model(Path(a.model), dev)
    exs = load_examples(Path(a.data), a.split, a.limit)
    res = rollout(model, tok, exs, beam_width=a.beam, check=not a.no_check, retry=a.retry, fix_paths=a.repair)
    agg, ms = score(exs, res)
    if a.repair:
        agg["repaired"] = sum(bool(r.get("repaired")) for r in res)
        agg["repaired_match"] = sum(bool(r.get("repaired")) and m["match"] for r, m in zip(res, ms))
    if a.retry:
        agg["retried"] = sum(bool(r.get("retried")) for r in res)
        agg["retried_match"] = sum(bool(r.get("retried")) and m["match"] for r, m in zip(res, ms))
    if a.beam > 1 and not a.retry:   # what a perfect chooser among the beam's final commands would reach
        alt = [{**r, "final": b} for r in res for b in [None]]
        best = [m["match"] for m in ms]
        for k in range(a.beam):
            alt = [{"actions": r["actions"], "final": (r.get("beams") or [None] * a.beam)[k] if k < len(r.get("beams") or []) else None} for r in res]
            _, mk = score(exs, alt)
            best = [b or (m["match"] and not ex_has_ask) for b, m, ex_has_ask in zip(best, mk, [any(s_["t"] == "ask" for s_ in e["steps"]) for e in exs])]
        agg["oracle_in_beam"] = round(sum(best) / max(1, len(best)), 4)
    print(json.dumps({"model": a.model, "split": a.split, "beam": a.beam, **agg}))
    if a.dump:
        with open(a.dump, "w") as f:
            for ex, r, m in zip(exs, res, ms):
                f.write(json.dumps({"q": ex["q"], "ref": ex["steps"][-1]["arg"], "world": ex["world"], "actions": r["actions"],
                                    "match": m["match"], "kind": ex["kind"], "util": ex["util"]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
