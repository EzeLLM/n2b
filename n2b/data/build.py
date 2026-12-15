"""Assemble verified commands + judged requests into trajectories, split them, tokenize, pack.

    python -m n2b.data.build --waves w1 --out data/final/v1 [--vocab 8192] [--no-judge]

Outputs in <out>/: examples.jsonl (all trajectories with split), eval_<split>.jsonl, corpus.txt, tok/,
train.pt, dev.pt, meta.json, report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shlex
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .. import protocol as PR
from ..tok import tokenizer as T
from ..train import data_gpu
from . import fixtures as fx
from . import inventory as inv
from . import docs, head, sandbox, teacher, verify, wave

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "data/fixtures"
PROBE_OK = set("ls find file stat wc head tail cat du df git which pwd tree grep basename dirname readlink sort".split())
GIT_READ = set("status log branch diff remote show tag".split())


def h(s: str) -> int:
    return int(hashlib.blake2b(s.encode(), digest_size=8).hexdigest(), 16)


def mentioned(name: str, q: str) -> bool:
    """Is this exact name written in the request (as its own word, same case)?"""
    return re.search(r"(?<![A-Za-z0-9_-])" + re.escape(name) + r"(?![A-Za-z0-9_-])", q) is not None


def name_words(name: str) -> tuple[list[str], str]:
    """(words of a file or folder name, its extension): "aligning-final.orig" -> (["aligning", "final"], "orig")."""
    stem, ext = os.path.splitext(name)
    if not stem or not re.fullmatch(r"\.[A-Za-z0-9]{1,5}", ext or ".x"):
        stem, ext = name, ""
    words = [w.lower() for w in re.findall(r"[A-Za-z]+|\d+", re.sub(r"([a-z])([A-Z])", r"\1 \2", stem))]
    return words, ext[1:].lower()


def spoken_pattern(name: str, q: str) -> str | None:
    """If the request says this name loosely ("aligning final orig" for aligning-final.orig, "my contract file" for
    contract-2026.txt), the `find -iname` pattern made of the words it says, in the order they have in the name:
    '*aligning*final*orig*', '*contract*'. None if it says none of the name's words, or only numbers and short words."""
    words, ext = name_words(name)
    said = set(re.findall(r"[a-z]+|\d+", re.sub(r"([a-z])([A-Z])", r"\1 \2", q).lower()))
    hit = [w for w in words if w in said]
    if not hit or not (len(hit) == len(words) and sum(map(len, hit)) >= 3 or any(w.isalpha() and len(w) >= 4 for w in hit)):
        return None
    return "*" + "*".join(hit + ([ext] if ext and ext in said and hit[-1] == words[-1] else [])) + "*"


def fully_spoken(name: str, q: str) -> bool:
    """Every word and number of the name (extension included) is in the request."""
    said = set(re.findall(r"[a-z]+|\d+", re.sub(r"([a-z])([A-Z])", r"\1 \2", q).lower()))
    words = re.findall(r"[a-z]+|\d+", re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower())
    return bool(words) and all(w in said for w in words)


_SYS_ROOTS = ("/dev", "/mnt", "/media", "/etc", "/var", "/usr", "/tmp", "/proc", "/sys", "/opt", "/home", "/srv", "/boot", "/bin", "/run", "/lib", "/sbin", "/root")
_FILE_LIKE = re.compile(r"^[^-=][^=]*\.[A-Za-z][A-Za-z0-9]{0,4}$")


def file_names_stated(cmd: str, q: str) -> bool:
    """For a command with no home folder to check against (tasks about the computer itself): every file, host or
    address it names must be written in the request. Nothing can be looked up, so a name that is only hinted at
    ("that shipping label") would teach the model to make names up."""
    try:
        toks = shlex.split(cmd)
    except ValueError:
        return False
    for t in toks:
        for part in re.split(r"[@:=,]", t):          # user@host:path, key=value
            part = part.strip("'\"")
            if not part or part.startswith(_SYS_ROOTS) or part in ("~", ".", "..", "/"):
                continue
            base = part.rstrip("/").rsplit("/", 1)[-1]
            if ("/" in part or _FILE_LIKE.match(part)) and base not in ("~", "", ".", "..") and not base.startswith(("$", "*")):
                if not mentioned(base, q):
                    return False
    return True


_GIT_C = re.compile(r"""\bgit\s+-C\s+("[^"]*"|'[^']*'|\S+)""")


def needed_paths(cmd: str, world: int) -> list[str]:
    """Existing files/folders the command refers to, as paths from the home folder (for globs: the folder the glob
    lives in). After `cd folder &&` the following names are taken relative to that folder."""
    root = FIX / f"w{world:02d}"
    try:
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        toks = list(lex)
    except ValueError:
        return []
    out, cwd, stack, first, prev = [], "", [], True, ""
    for t in toks:
        if t in ("&&", ";", "||", "|", "&"):
            first, prev = True, ""
            continue
        is_cmd, first = first, False
        if is_cmd:
            prev = t
            if t == "popd" and stack:
                cwd = stack.pop()
            if t in ("cd", "pushd", "popd"):
                continue
        t = t.split("=", 1)[-1] if t.startswith("--") else t
        t = t.rstrip("/")
        if t.startswith("~/"):          # the commands start in the home folder: ~/x is x
            t = t[2:]
        if not t or t.startswith(("-", "/", "~")) or t in (".",):
            continue
        if any(c in t for c in "*?["):
            t = os.path.dirname(t.split("*")[0].split("?")[0].split("[")[0] + "x")
            if not t:
                continue
        t = os.path.normpath(os.path.join(cwd, t))
        if t.startswith(".."):
            continue
        if not is_cmd and prev in ("cd", "pushd") and (root / t).is_dir():
            if prev == "pushd":
                stack.append(cwd)
            cwd, prev = ("" if t == "." else t), ""
        if t != "." and (root / t).exists() and t not in out:
            out.append(t)
    return out


_probe_cache: dict[tuple[int, str], str | None] = {}
_probe_empty: set = set()


def run_probe(world: int, probe: str) -> str | None:
    """Output of a read-only probe in the world, or None if it is not allowed / fails / changes anything."""
    key = (world, probe)
    if key in _probe_cache:
        return _probe_cache[key]
    ok = verify.structural(probe, max_len=120) is None and ">" not in probe and "-delete" not in probe and "-exec" not in probe
    names = verify.utilities(probe) if ok else []
    ok = ok and all(n in PROBE_OK for n in names)
    if ok and "git" in names:
        ok = any(s in probe.split() for s in GIT_READ)
    res = None
    if ok:
        r = sandbox.run(probe, FIX / f"w{world:02d}", timeout=4)
        if r.exit_code == 0 and not r.timed_out and not any(verify._real_diff(r.fs_diff).values()):
            if r.stdout.strip():
                res = PR.clip_obs(r.stdout)
            else:
                _probe_empty.add(key)
    _probe_cache[key] = res
    return res


def probe_reply(world: int, probe: str) -> str:
    """What the harness answers to this probe: its output, "nothing found", or "error" (closed-loop evaluation)."""
    out = run_probe(world, probe)
    if out is not None:
        return out
    return PR.NOTHING if (world, probe) in _probe_empty else PR.PROBE_FAILED


_GIT_LIT = set("""origin upstream main master develop dev HEAD -- stash pop apply list show drop clear push save add remove rename
set-url get-url prune update clone config true false always never auto simple""".split())
_GIT_WORD_OK = re.compile(r"HEAD[~^@]?\{?\d*\}?|[a-z]+\.[A-Za-z.]+|\d+|stash@\{\d+\}|[<>&|]+|\d*>>?")


def git_args_stated(cmd: str, known: str, every: bool = False) -> bool:
    """For git operations accepted without running them (verify.git_stub): every argument that is not an option or a
    standard word (origin, main, HEAD~2, user.name ...) must be written in the request. The world cannot vouch for a
    branch, tag, address or message, so the user has to have said it."""
    if every:   # commands typed inside a project and never run by us: every git part is checked
        rests = [m.group(2) for m in verify._GIT_ANY.finditer(cmd)]
    else:
        rests = [m.group(3) for m in verify._GIT_SEG.finditer(cmd)] + [m.group(1) for m in verify._GIT_NO_REPO.finditer(cmd)]
    for rest in rests:
        try:
            words = shlex.split(rest)
        except ValueError:
            return False
        for w in words:
            if w.startswith("-") or w in _GIT_LIT or _GIT_WORD_OK.fullmatch(w) or mentioned(w, known):
                continue
            parts = [x for x in re.split(r"\.\.\.?|[/:]", w) if x]
            if not all(x in _GIT_LIT or _GIT_WORD_OK.fullmatch(x) or mentioned(x, known) for x in parts):
                return False
    return True


def look_steps(q: str, cmd: str, world: int, teacher_probe: str | None, rng: random.Random) -> list[dict] | None:
    """The look steps needed before `cmd` can be written from `q`. [] if none needed, None if unreachable."""
    paths = needed_paths(cmd, world)
    missing = {p: [c for c in p.split("/") if not mentioned(c, q)] for p in paths}
    missing = {p: m for p, m in missing.items() if m}
    if not missing:
        return []
    # fallback plan, per path, walking it from the home folder:
    #  - a name the request spells out, under folders it spells out: known, nothing to do
    #  - a name the request spells out, under a folder it does not: `find <known part> ... -name <name> -print` (must give one line)
    #  - names the request never spells out: list the folder that holds them
    # After these steps every part of every path has been either said by the user or shown by a tool.
    plan: list[tuple[str, str]] = []   # (probe, text that must appear in its output)
    revealed: set[str] = set()            # paths an earlier probe of this plan reveals
    dead = False

    def reveal(path: str):
        parts = path.split("/")
        revealed.update("/".join(parts[:k + 1]) for k in range(len(parts)))

    for p in missing:
        comps = p.split("/")
        i = 0
        while i < len(comps) and not dead:
            if mentioned(comps[i], q) or "/".join(comps[:i + 1]) in revealed:
                i += 1
                continue
            parent = "/".join(comps[:i])
            later = next((j for j in range(i + 1, len(comps)) if mentioned(comps[j], q)), None)
            if later is not None:
                found = "/".join(comps[:later + 1])
                # hidden folders are skipped: on a real machine they hold caches and copies that would drown the answer
                plan.append((f"find {shlex.quote(parent) if parent else '.'} -path '*/.*' -prune -o -name {shlex.quote(comps[later])} -print",
                             found if parent else "./" + found))
                reveal(found)
                i = later + 1
                continue
            if i == len(comps) - 1 or spoken_pattern(comps[i], q):
                # the last name, or a folder the request names loosely ("my downloads"): the listing of its parent settles it
                plan.append(("ls -p" if not parent else "ls -p " + shlex.quote(parent), comps[i]))
                reveal("/".join(comps[:i + 1]))
                i += 1
                continue
            # a folder the request does not name at all. Listing its parent would not say which folder to open next (the
            # old trajectories did that, and "knew" the answer). If a later part is named loosely, search for those words.
            loose = next(((j, pat) for j in range(i + 1, len(comps)) if (pat := spoken_pattern(comps[j], q))), None)
            if loose is None:
                dead = True
                break
            j, pat = loose
            found = "/".join(comps[:j + 1])
            plan.append((f"find {shlex.quote(parent) if parent else '.'} -path '*/.*' -prune -o -iname {shlex.quote(pat)} -print",
                         found if parent else "./" + found))
            reveal(found)
            i = j + 1
    fallback, seen_probe = [], {}
    if dead:
        fallback, plan = None, []
    for probe, must in plan:
        if probe not in seen_probe:
            obs = run_probe(world, probe)
            if obs is None:
                fallback = None
                break
            seen_probe[probe] = obs
            fallback.append({"t": "look", "arg": probe, "obs": obs})
        obs = seen_probe[probe]
        if probe.startswith("find "):
            lines = obs.strip().splitlines()
            # several hits settle nothing, except for a loose search where exactly one hit is, word for word, what the
            # user said ("the cron log": cron.log, not cron.log.1)
            if lines != [must] and not (" -iname " in probe and must in lines and len(lines) <= 6
                                        and [x for x in lines if fully_spoken(os.path.basename(x), q)] == [must]):
                fallback = None
                break
        elif must not in [x.rstrip("/") for x in obs.splitlines()]:
            fallback = None
            break
    # the teacher's own probe: valid if its path arguments are known and its output shows the full paths
    tp = None
    if teacher_probe:
        args_known = all(all(mentioned(c, q) for c in p.split("/")) for p in needed_paths(teacher_probe, world))
        obs = run_probe(world, teacher_probe) if args_known else None
        if obs is not None:
            def shown(p):
                if p in obs:
                    return True
                comps = p.split("/")
                return all(mentioned(c, q) or c in teacher_probe for c in comps[:-1]) and comps[-1] in obs
            if all(shown(p) for p in missing):
                tp = [{"t": "look", "arg": teacher_probe, "obs": obs}]
    if tp and (fallback is None or len(fallback) > 1 or rng.random() < 0.5):
        return tp
    if fallback is not None and len(fallback) <= 2:
        return fallback
    return None


def man_step(cmd: str, q: str) -> dict | None:
    """Open the manual page of the command's tool (git: the subcommand's page); the reply depends on the request."""
    names = verify.utilities(cmd)
    if not names:
        return None
    u = names[0]
    ix = docs.index()
    key = u
    if u == "git":
        sub = next((t for t in cmd.split() if t in inv.GIT_SUB), None)
        key = f"git-{sub}" if sub and f"git-{sub}" in ix.pages else "git"
    if key not in ix.pages:
        return None
    name = ix.pages[key].name
    return {"t": "man", "arg": name, "obs": ix.lookup(name, q)}


def docs_examples(wname: str, report: Counter) -> list[dict]:
    """Manual-page wave: man <tool> -> page -> the command, kept only when the page shown contains the source example."""
    path = ROOT / "data/interim" / wname / "docs_verified.jsonl"
    out = []
    if not path.exists():
        return out
    ix = docs.index()
    for r in map(json.loads, open(path)):
        page = ix.pages[r["page"]]
        tpl = page.examples[r["n"]][1]
        for q in r["requests"]:
            report["docs_requests"] += 1
            hits = ix.hits(page.name, q)
            obs = ix.render(hits)
            if (r["page"], r["n"]) not in hits or tpl not in obs:
                report["drop_docs_example_not_shown"] += 1
                continue
            out.append({"id": f"{r['id']}:{h(q) % 10**8}", "q": q, "voice": "docs", "world": None, "kind": "docs",
                        "util": page.name.split()[0], "template": f"docs:{r['page']}#{r['n']}", "tier": "syntax", "held_out": False,
                        "page": r["page"],
                        # commands outside the executed core were never run by us: the harness always asks before running them
                        "steps": [{"t": "man", "arg": page.name, "obs": obs}, {"t": "chg", "arg": r["cmd"]}]})
    return out


def oos_examples(wname: str, report: Counter) -> list[dict]:
    """Things people type that are not tasks: the model answers with one fixed question (head.NOT_A_TASK)."""
    path = ROOT / "data/interim" / wname / "oos_raw.jsonl"
    if not path.exists():
        return []
    out, seen = [], set()
    for o in teacher.read_results(path).values():
        for q in (o.get("items") if isinstance(o, dict) else None) or []:
            if not isinstance(q, str):
                continue
            q = " ".join(q.split())
            if not q or len(q) > 160 or not q.isascii() or q.lower() in seen:
                continue
            seen.add(q.lower())
            out.append({"id": f"oos:{h(q) % 10**10}", "q": q, "voice": "oos", "world": None, "kind": "oos", "util": "ask",
                        "template": f"oos:{h(q) % 64}", "tier": "syntax", "held_out": False,
                        "steps": [{"t": "ask", "arg": head.NOT_A_TASK}]})
    report["oos_utterances"] += len(out)
    return out


def load_wave(wname: str, use_judge: bool):
    d = ROOT / "data/interim" / wname
    cands = {r["id"]: r for r in map(json.loads, open(d / "cand_verified.jsonl")) if r["ok"]}
    phr = wave.phrase_items(d)
    verdicts = {}
    if use_judge and (d / "judge_raw.jsonl").exists():
        for cid, o in teacher.read_results(d / "judge_raw.jsonl").items():
            vs = o.get("verdicts") if isinstance(o, dict) else None
            if isinstance(vs, list):
                verdicts[cid] = {int(v["n"]): bool(v.get("ok")) for v in vs if isinstance(v, dict) and str(v.get("n", "")).isdigit()}
    ask = {}
    if (d / "judge_ambig_raw.jsonl").exists():
        for cid, o in teacher.read_results(d / "judge_ambig_raw.jsonl").items():
            if isinstance(o, dict) and o.get("question_ok") is True and o.get("command_ok") is True and isinstance(o.get("verdicts"), list):
                ask[cid] = {int(v["n"]) for v in o["verdicts"] if isinstance(v, dict) and str(v.get("n", "")).isdigit() and v.get("ok") is True}
    return cands, phr, verdicts, ask


def assemble(waves: list[str], use_judge: bool, seed: int = 0, core_man: str = "rare", cap: int = 1000, rename_aug: float = 0.5, notfound: float = 0.06) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    report = Counter()
    raw, extra = [], []
    for wname in waves:
        cands, phr, verdicts, ask_ok = load_wave(wname, use_judge)
        extra += docs_examples(wname, report)
        extra += oos_examples(wname, report)
        report["verified_commands"] += len(cands)
        for cid, c in cands.items():
            items = list(phr.get(cid, []))
            if c["kind"] == "ambiguous":
                items = [{"q": " ".join(x.split()), "voice": "ambiguous", "probe": None} for x in c.get("requests", [])]
            if c.get("request"):
                items.append({"q": " ".join(c["request"].split()), "voice": "seed", "probe": None})
            vd = verdicts.get(cid)
            for n, it in enumerate(items):
                report["requests"] += 1
                if use_judge and it["voice"] == "ambiguous" and (n + 1) not in ask_ok.get(cid, ()):
                    report["drop_judge_ask"] += 1   # a question was not really needed, or question/command were off
                    continue
                if use_judge and it["voice"] not in ("seed", "ambiguous"):
                    if vd is None or not vd.get(n + 1, False):
                        report["drop_judge"] += 1
                        continue
                raw.append((c, it))
    common = inv.EVERYDAY   # everyday tools are answered by heart, the rest of the core through the manual
    world_files: dict[int, set[str]] = {}

    def names_a_file(text: str, world: int) -> bool:
        """Does a question mention a file of this world by name? (The assistant has not looked when it asks.)"""
        if world not in world_files:
            root = FIX / f"w{world:02d}"
            world_files[world] = {f.lower() for _, _, fs in os.walk(root) for f in fs if len(f) >= 5 and "." in f}
        t = text.lower()
        return any(f in t for f in world_files[world])

    def one(pair):
        c, it = pair
        r = random.Random(h(c["id"] + it["q"]))
        steps = []
        known = it["q"]
        if c["kind"] == "ambiguous":
            if c["world"] is not None and names_a_file(c["question"], c["world"]):
                return None, "drop_ask_names_unseen_file"
            steps.append({"t": "ask", "arg": c["question"], "obs": c["answer"]})
            known = it["q"] + " " + c["answer"]
        if (c.get("grounded") and not git_args_stated(c["cmd"], known)) or (c["kind"] == "repo" and not git_args_stated(c["cmd"], known, every=True)):
            return None, "drop_git_arg_not_in_request"
        if c["kind"] == "task" and c["world"] is None and not file_names_stated(c["cmd"], known):
            return None, "drop_task_name_not_in_request"
        if c["world"] is not None:   # also for commands that were never executed (sudo, network): the files they name are real
            looks = look_steps(known, c["cmd"], c["world"], it["probe"], r)
            if looks is None:
                return None, "drop_unreachable_names"
            steps += looks
        u = verify.utilities(c["cmd"])[0]
        # deterministic, so the model can learn when to open the manual: never for everyday tools, always for rare ones
        use_man = c["held_out"] or (core_man == "rare" and c["kind"] not in ("ambiguous", "compound", "task") and u not in common)
        if use_man:
            m = man_step(c["cmd"], it["q"])
            if m:
                steps.insert(0, m)
        changes = c["mutating"]
        if c["tier"] == "syntax" and not c.get("grounded") and c["kind"] not in ("head", "repo"):
            # current rule, also for rows verified under an older one; for everyday tasks the teacher's own label counts too
            changes = bool(verify._MUTATING_WORDS.search(c["cmd"])) or ("git " in c["cmd"] and verify.git_changes(_GIT_C.sub("git", c["cmd"])))
            if c["kind"] == "task" and c.get("changes_said") is not None:
                # the teacher's label decides, except where the word list is certain (a redirect, sudo, a copy from elsewhere)
                changes = c["changes_said"] or (changes and bool(re.search(r">|\b(sudo|scp|rsync|wget)\b", c["cmd"])))
        if c["kind"] == "repo":
            changes = verify.git_changes(c["cmd"])
        steps.append({"t": "chg" if changes else "run", "arg": c["cmd"]})
        if len(steps) > PR.MAX_STEPS:
            return None, "drop_too_many_steps"
        return {"id": f"{c['id']}:{h(it['q']) % 10**8}", "q": it["q"], "voice": it["voice"], "steps": steps, "world": c["world"],
                "kind": c["kind"], "util": u, "template": c["template"], "tier": c["tier"], "held_out": c["held_out"],
                "_split": c.get("split")}, None

    examples = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for ex, why in pool.map(one, raw, chunksize=64):
            if ex is None:
                report[why] += 1
            else:
                examples.append(ex)
    examples += extra
    # ---- splits
    test_worlds = set(fx.TEST_WORLDS)
    protected = {ex["template"] for ex in examples if ex["kind"] in ("head", "repo", "basic", "task")}   # never held out as a whole
    for ex in examples:
        tpl_bucket = h(ex["template"]) % 100
        if ex["kind"] == "oos":
            ex["split"] = "dev_oos" if h(ex["q"].lower()) % 10 == 0 else "train"
        elif ex["kind"] in ("head", "repo"):   # the most common commands: all in training, a twelfth of their wordings held out
            ex["split"] = "dev_head" if h(ex["q"].lower()) % 12 == 0 else "train"
        elif ex["kind"] == "task" and ex["world"] is None:   # tasks about the computer itself: a fifteenth of their wordings held out
            ex["split"] = "dev_task" if h(ex["q"].lower()) % 15 == 0 else "train"
        elif ex["kind"] == "docs":   # 4% of tools never seen in training; of the rest, 6% of their examples held out
            ex["split"] = "test_docs_unseen" if h(ex["page"]) % 100 < 4 else "test_docs" if h(ex["template"] + "d") % 100 < 6 else "train"
        elif ex["held_out"]:
            ex["split"] = "test_heldout"
        elif ex["world"] in fx.V3_TEST:   # working-folder test worlds: requests about files in the current folder
            ex["split"] = "dev_here"
        elif ex["world"] in fx.V2_TEST:   # second-generation test worlds: layouts and names never seen in training
            ex["split"] = "dev_v2" if h(ex["template"] + "s") % 2 == 0 else "test_v2"
        elif (ex["world"] in test_worlds) or ex.pop("_split", None) == "test":
            ex["split"] = "dev" if h(ex["template"] + "s") % 2 == 0 else "test"
        elif tpl_bucket < 3 and ex["template"] not in protected:
            ex["split"] = "test_tpl"
        else:
            ex["split"] = "train"
        ex.pop("_split", None)
    # ---- dedupe and leakage guards
    seen, out = set(), []
    eval_q = {ex["q"].lower() for ex in examples if ex["split"] != "train"}
    per_tpl = Counter()
    rng.shuffle(examples)
    for ex in examples:
        key = (ex["q"].lower(), ex["steps"][-1]["arg"])
        if key in seen:
            report["drop_duplicate"] += 1
            continue
        seen.add(key)
        if ex["split"] == "train":
            if ex["q"].lower() in eval_q:
                report["drop_request_in_eval"] += 1
                continue
            tkey = (ex["template"], ex["steps"][0]["t"] == "ask")
            per_tpl[tkey] += 1
            if per_tpl[tkey] > cap:
                report["drop_template_cap"] += 1
                continue
        out.append(ex)
    if rename_aug > 0:   # first-generation worlds only: the second generation already has diverse names
        n_ren = 0
        for i, ex in enumerate(out):
            if ex["split"] == "train" and ex["world"] is not None and ex["world"] < 100 and h(ex["id"] + "ren") % 1000 < rename_aug * 1000:
                v = rename_variant(ex, random.Random(h(ex["id"])))
                if v:
                    out[i] = v
                    n_ren += 1
        report["renamed_train_examples"] = n_ren
    if notfound > 0:   # a share of the examples that search by name, in training and in the dev/test splits alike
        n_nf = 0
        for i, ex in enumerate(out):
            if h(ex["id"] + "nf") % 1000 < notfound * 1000 and any(s["t"] == "look" and s["arg"].startswith("find ") for s in ex["steps"]):
                v = notfound_variant(ex, random.Random(h(ex["id"] + "nf2")))
                if v:
                    v["split"] = ex["split"]
                    out[i] = v
                    n_nf += 1
        report["notfound_examples"] = n_nf
    # half of the not-a-task training examples continue: the user answers the question with a real request, and the
    # steps of that request follow. This teaches that the conversation goes on after the question.
    pool = [ex for ex in out if ex["split"] == "train" and ex["kind"] not in ("oos", "docs") and len(ex["steps"]) + 1 <= PR.MAX_STEPS
            and not any(s["t"] == "ask" for s in ex["steps"])]
    n_cont = 0
    for i, ex in enumerate(out):
        if ex["kind"] == "oos" and ex["split"] == "train" and h(ex["id"]) % 2 == 0 and pool:
            nxt = random.Random(h(ex["id"] + "c")).choice(pool)
            out[i] = {**ex, "world": nxt["world"], "tier": nxt["tier"], "id": ex["id"] + ":c",
                      "steps": [{"t": "ask", "arg": head.NOT_A_TASK, "obs": nxt["q"]}] + json.loads(json.dumps(nxt["steps"]))}
            n_cont += 1
    report["oos_with_followup"] = n_cont
    held_tpl = {ex["template"] for ex in out if ex["split"] in ("test_tpl", "test_docs")}
    unseen_pages = {ex["page"] for ex in out if ex["split"] == "test_docs_unseen"}
    assert not any(ex.get("page") in unseen_pages for ex in out if ex["split"] == "train"), "page leak"
    assert not any(ex["template"] in held_tpl for ex in out if ex["split"] == "train"), "template leak"
    train_tpl = {ex["template"] for ex in out if ex["split"] == "train"}
    for ex in out:
        ex["tpl_seen"] = ex["template"] in train_tpl
    report.update({f"split_{k}": v for k, v in Counter(ex["split"] for ex in out).items()})
    report["with_look"] = sum(any(s["t"] == "look" for s in ex["steps"]) for ex in out)
    report["with_man"] = sum(any(s["t"] == "man" for s in ex["steps"]) for ex in out)
    report["mutating"] = sum(ex["steps"][-1]["t"] == "chg" for ex in out)
    report["compound"] = sum(ex["kind"] == "compound" for ex in out)
    report["with_ask"] = sum(any(s["t"] == "ask" for s in ex["steps"]) for ex in out)
    return out, dict(report)


_GENERIC = re.compile(r"^[A-Za-z]+$")   # plain words (Documents, logs, data) keep their meaning; they are not renamed


def _like(old: str, new: str) -> str:
    return new.upper() if old.isupper() and len(old) > 1 else new.title() if old[0].isupper() else new


def _loose_renames(ex: dict, literal: list[str], words: list[str], text: str, rng: random.Random) -> dict | None:
    q = ex["q"]
    shown = "\n".join(s.get("obs", "") for s in ex["steps"] if s["t"] == "look")
    if any(s["t"] == "look" and " -iname " in s["arg"] and len(s["obs"].strip().splitlines()) != 1 for s in ex["steps"]):
        return None            # other hits in the reply would no longer fit the pattern
    out, changed = json.loads(text), False
    for p_ in needed_paths(ex["steps"][-1]["arg"], ex["world"]):
        for c in p_.split("/"):
            if c in literal or mentioned(c, q) or c.startswith(".") or not re.search(r"(?<![A-Za-z0-9_-])" + re.escape(c) + r"(?![A-Za-z0-9_-])", shown):
                continue
            ws, _ext = name_words(c)
            pat = spoken_pattern(c, q)
            if pat is None or any(w not in pat.split("*") for w in ws):
                continue           # only names said in full
            swap = {}
            for w in ws:
                if w.isalpha() and len(w) >= 4 and len(re.findall(r"(?<![A-Za-z])" + w + r"(?![a-z])", re.sub(r"([a-z])([A-Z])", r"\1 \2", out["q"]), re.I)) == 1 \
                        and len(re.findall(w, out["q"], re.I)) == 1:
                    new = rng.choice(words).lower()
                    if not new.isalpha() or new in text.lower() or new in swap.values():
                        continue
                    swap[w] = new
            if not swap:
                continue

            def rep(t: str) -> str:
                for w, new in swap.items():
                    t = re.sub(w, lambda m: _like(m.group(0), new), t, flags=re.I)
                return t

            new_name, new_q = rep(c), rep(out["q"])
            new_pat = spoken_pattern(new_name, new_q)
            if new_pat is None or new_name in text or len(new_pat.split("*")) != len(pat.split("*")):
                continue
            out["q"] = new_q
            for st in out["steps"]:
                if st["t"] == "man":
                    continue
                for k in ("arg", "obs"):
                    if k in st:
                        st[k] = re.sub(r"(?<![A-Za-z0-9_-])" + re.escape(c) + r"(?![A-Za-z0-9_-])", lambda m: new_name, st[k])
                if st["t"] == "look":
                    st["arg"] = st["arg"].replace(shlex.quote(pat), shlex.quote(new_pat))
            changed = True
    return out if changed else None


def rename_variant(ex: dict, rng: random.Random) -> dict | None:
    """The same example with every file or folder name that is spelled out in the request replaced by a fresh
    name, consistently in the request, the tool replies and the commands. Names are opaque labels, so the example
    stays correct without being run again; it stops the model from learning the small set of fixture names by heart.
    Only names written literally in the request (or in the user's answer) are touched."""
    if ex["world"] is None or ex["tier"] != "exec":
        return None
    known = ex["q"] + " " + " ".join(s.get("obs", "") for s in ex["steps"] if s["t"] == "ask")
    comps = []
    for p_ in needed_paths(ex["steps"][-1]["arg"], ex["world"]):
        for c in p_.split("/"):
            if c not in comps and len(c) >= 5 and not _GENERIC.match(c) and not c.startswith(".") and mentioned(c, known):
                comps.append(c)
    words = fx._dict_words()[0]
    text = json.dumps(ex)
    # names the request says loosely ("my thesis code project" for thesis-code) and a tool then shows: their words are
    # replaced in the request, in the name and in the search pattern, so the name has to be copied from the tool's reply
    loose = _loose_renames(ex, comps, words, text, rng)
    if not comps and not loose:
        return None
    if loose:
        ex = loose
        text = json.dumps(ex)
    mapping = {}
    for c in sorted(comps, key=len, reverse=True):
        stem, dot, ext = c.partition(".")
        a, b = rng.choice(words), rng.choice(words)
        new = rng.choice([a, f"{a}-{b}", f"{a}_{b}", f"{a}{rng.randint(1, 99)}", f"{a}-{rng.choice([2023, 2024, 2025, 2026])}",
                          f"{a}-v{rng.randint(1, 9)}", f"{a.title()}{b.title()}", f"{a}-{rng.choice(['final', 'draft', 'old', 'new'])}"]) + dot + ext
        if new in text or new in mapping.values():
            return None
        mapping[c] = new
    out = json.loads(text)

    def sub(t: str) -> str:
        for old, new in mapping.items():
            t = re.sub(r"(?<![A-Za-z0-9_-])" + re.escape(old) + r"(?![A-Za-z0-9_-])", lambda m: new, t)
        return t

    out["q"] = sub(out["q"])
    for st in out["steps"]:
        if st["t"] != "man":
            st["arg"] = sub(st["arg"])
            if "obs" in st:
                st["obs"] = sub(st["obs"])
    out["id"] += ":r"
    out["renamed"] = True
    return out


_EXT_SWAP = {"txt": ["md", "text"], "md": ["txt"], "jpg": ["jpeg", "png"], "jpeg": ["jpg"], "png": ["jpg"], "log": ["txt"],
             "csv": ["xlsx", "tsv"], "pdf": ["docx", "doc"], "docx": ["pdf", "doc"], "json": ["yaml"], "yaml": ["yml"],
             "yml": ["yaml"], "py": ["sh"], "sh": ["py"], "zip": ["tar.gz"], "html": ["htm"]}
_ASK_ANSWERS = ["{p}", "it's {p}", "sorry, I meant {p}", "the right one is {p}", "oops, {n} in {d}", "it is called {n} and it's in {d}",
                "{n}, in the {d} folder", "my mistake, it's {n} inside {d}", "look in {d}, the name is {n}"]


def misspell(name: str, rng: random.Random) -> str | None:
    """A plausible wrong version of a file name: other case, a dropped or swapped letter, another ending, - for _."""
    stem, ext = (name.rsplit(".", 1) + [""])[:2] if "." in name[1:] else (name, "")
    dot = "." if ext else ""
    opts = []
    if stem.lower() != stem:
        opts.append(stem.lower() + dot + ext)
    if stem[:1].islower():
        opts.append(stem[0].upper() + stem[1:] + dot + ext)
    if len(stem) >= 5:
        i = rng.randrange(1, len(stem) - 1)
        opts.append(stem[:i] + stem[i + 1:] + dot + ext)
        if stem[i] != stem[i + 1]:
            opts.append(stem[:i] + stem[i + 1] + stem[i] + stem[i + 2:] + dot + ext)
    if ext in _EXT_SWAP:
        opts.append(stem + "." + rng.choice(_EXT_SWAP[ext]))
    if "-" in stem:
        opts.append(stem.replace("-", "_") + dot + ext)
    if "_" in stem:
        opts.append(stem.replace("_", "-") + dot + ext)
    opts = [o for o in opts if o != name]
    return rng.choice(opts) if opts else None


def notfound_variant(ex: dict, rng: random.Random) -> dict | None:
    """The same example with a misspelt file name in the request: the search finds nothing, the model says so and asks,
    the user gives the right place, and the command is the original one. Teaches asking instead of inventing a path."""
    steps = ex["steps"]
    if ex["world"] is None or ex["tier"] != "exec" or len(steps) + 1 > PR.MAX_STEPS or any(s["t"] == "ask" for s in steps):
        return None
    i = next((k for k, s in enumerate(steps) if s["t"] == "look" and s["arg"].startswith("find ") and " -name " in s["arg"]), None)
    if i is None:
        return None
    probe = steps[i]["arg"]
    words = shlex.split(probe)
    name = words[words.index("-name") + 1]
    path = steps[i]["obs"].strip().removeprefix("./")
    wrong = misspell(name, rng)
    if not wrong or "\n" in path or not path.endswith(name) or not mentioned(name, ex["q"]) or mentioned(wrong, json.dumps(ex)):
        return None
    probe2 = probe[:probe.rindex(" -name ")] + f" -name {shlex.quote(wrong)}" + (" -print" if probe.endswith(" -print") else "")
    if not ex.get("renamed"):   # the misspelt name must really not exist (replaced names never exist in the world)
        r = sandbox.run(probe2, FIX / f"w{ex['world']:02d}", timeout=4)
        if r.exit_code != 0 or r.timed_out or r.stdout.strip():
            return None
    folder = path[:-len(name)].rstrip("/")
    forms = [f for f in _ASK_ANSWERS if folder or "{d}" not in f]
    out = json.loads(json.dumps(ex))
    out["q"] = re.sub(r"(?<![A-Za-z0-9_-])" + re.escape(name) + r"(?![A-Za-z0-9_-])", lambda m: wrong, ex["q"])
    out["steps"][i:i + 1] = [{"t": "look", "arg": probe2, "obs": PR.NOTHING},
                             {"t": "ask", "arg": f"I can't find {wrong}. What is its exact name, or which folder is it in?",
                              "obs": rng.choice(forms).format(p=path, n=name, d=folder)}]
    out["id"] += ":nf"
    out["kind"] = "notfound"
    return out


def encode_traj(tok: T.Tok, q: str, steps: list[dict], plain_actions: bool = False) -> list[tuple[list[int], list[int]]]:
    """(context ids, target ids) per model action. Free text is encoded as plain text, never as protocol tokens.
    plain_actions (ablation only): the action is written as ordinary text, "look: ls -p", instead of one reserved token."""
    ctx = [tok.id(PR.Q)] + tok.encode_plain(q)
    out = []
    for s in steps:
        tgt = (tok.encode_plain(f"{s['t']}: {s['arg']}") if plain_actions else [tok.id(PR.ACTIONS[s["t"]])] + tok.encode_plain(s["arg"])) + [tok.end_id]
        out.append((list(ctx), tgt))
        ctx += tgt
        if s["t"] in PR.REPLY:
            ctx += [tok.id(PR.REPLY[s["t"]])] + tok.encode_plain(PR.clip_obs(s.get("obs", "")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--waves", nargs="+", default=["w1"])
    ap.add_argument("--out", default=str(ROOT / "data/final/v1"))
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--pre", default="gpt4+digits", help="how text is cut into pieces before BPE: gpt4+digits, or iso / trail (see n2b/tok/tokenizer.py)")
    ap.add_argument("--tok-from", default=None, help="reuse the tokenizer folder of another build instead of training one")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--core-man", choices=["rare", "none"], default="rare", help="open the manual first for rare core tools (ablation: none)")
    ap.add_argument("--cap", type=int, default=1000, help="most training requests per command template")
    ap.add_argument("--notfound", type=float, default=0.06, help="share of search-by-name examples turned into: nothing found, ask, then the command")
    ap.add_argument("--rename-aug", type=float, default=0.5, help="share of first-generation training examples whose spelled-out names get replaced by fresh ones")
    ap.add_argument("--head-repeat", type=int, default=3, help="times each example of the most common commands (kinds head, repo) occurs in the training tensors")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    examples, report = assemble(a.waves, not a.no_judge, core_man=a.core_man, cap=a.cap, rename_aug=a.rename_aug, notfound=a.notfound)
    with open(out / "examples.jsonl", "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    by_split = defaultdict(list)
    for ex in examples:
        by_split[ex["split"]].append(ex)
    for s, rows in by_split.items():
        if s != "train":
            with open(out / f"eval_{s}.jsonl", "w") as f:
                for ex in rows:
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    # tokenizer corpus: training text only, one segment per line, plus the bundled docs (all pages in the inventory)
    with open(out / "corpus.txt", "w") as f:
        for ex in by_split["train"]:
            f.write(ex["q"] + "\n")
            for s in ex["steps"]:
                f.write(s["arg"] + "\n")
                for line in PR.clip_obs(s.get("obs", "")).splitlines():
                    f.write(line + "\n")
        for page in docs.index().pages.values():   # the whole manual: any page can show up as a tool reply
            f.write(page.render(8) + "\n")
    if a.tok_from:      # same tokenizer as another build: models of the two datasets can be scored on the same evaluation files
        shutil.copytree(Path(a.tok_from), out / "tok", dirs_exist_ok=True)
    else:
        T.train(out / "corpus.txt", out / "tok", a.vocab, pre=a.pre)
    tok = T.Tok(out / "tok")
    lens = Counter()
    for split, name in (("train", "train.pt"), ("dev", "dev.pt")):
        pairs = []
        for ex in by_split[split]:
            rep = a.head_repeat if split == "train" and ex["kind"] in ("head", "repo") else 1
            for c, t in encode_traj(tok, ex["q"], ex["steps"]):
                if len(c) + len(t) <= a.max_len:
                    pairs += [(c, t)] * rep
                    if ex["kind"] in ("head", "repo"):
                        report[f"pairs_head_{split}"] = report.get(f"pairs_head_{split}", 0) + rep
                    if split == "train":
                        lens[min(512, 1 << (len(c) + len(t) - 1).bit_length())] += 1
                else:
                    report[f"drop_too_long_{split}"] = report.get(f"drop_too_long_{split}", 0) + 1
        torch.save(data_gpu.pack(pairs), out / name)
        report[f"pairs_{split}"] = len(pairs)
        report[f"tokens_{split}"] = sum(len(c) + len(t) for c, t in pairs)
    report["length_histogram"] = dict(sorted(lens.items()))
    (out / "meta.json").write_text(json.dumps({"vocab": tok.vocab, "pad_id": tok.pad_id, "end_id": tok.end_id,
                                                "specials": tok.special, "waves": a.waves}, indent=1))
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
