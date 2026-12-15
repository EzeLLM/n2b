"""Generation driver. Every stage appends to JSONL under data/interim/<wave>/ and can be rerun.

    python -m n2b.data.wave cand   --wave w1 [--scale 1.0]   # teacher writes candidate commands
    python -m n2b.data.wave verify --wave w1                 # sandbox keeps the ones that really work
    python -m n2b.data.wave phrase --wave w1                 # teacher writes the requests for kept commands
    python -m n2b.data.wave all    --wave w1                 # the three in order
    python -m n2b.data.wave stats  --wave w1
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import shlex
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import docs, fixtures as fx, head
from . import inventory as inv
from . import prompts as P
from . import sandbox, sources, teacher, verify

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "data/fixtures"
TRAIN_WORLDS = [i for i in range(fx.N_WORLDS) if i not in fx.TEST_WORLDS]
TEST_WORLDS = list(fx.TEST_WORLDS)

# rounds of invention per (page, world); everyday commands get more
EVERYDAY = set("""ls cd mkdir rm cp mv touch find du df cat head tail wc grep sort uniq chmod tar zip unzip gzip
git diff sed awk cut ln stat file echo date ps free""".split())
# never the *main* command of an invention job (they appear inside pipelines and compound tasks anyway)
NOT_MAIN = set("sudo exit read source clear time nohup xargs tee su".split())
CONTEXTS = ["a home laptop user", "a student on a shared university machine", "a developer on a workstation",
            "someone running a small web server", "a hobbyist with a Raspberry Pi", "an office admin looking after a few PCs",
            "a data analyst on a remote server", "a new Linux user who just installed Ubuntu"]


def _id(*parts) -> str:
    return hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).hexdigest()


def _tree(world: int) -> str:
    return fx.tree(FIX / f"w{world:02d}")


def _page_text(page: inv.Page, rng: random.Random, k: int = 8) -> str:
    ex = list(page.examples)
    rng.shuffle(ex)
    return inv.Page(page.name, page.summary, ex).render(k)


def _pages(cmd: str) -> list[inv.Page]:
    out = []
    for p in inv.pages_for(cmd):
        sub = p.name.split()[-1] if " " in p.name else None
        if cmd == "git" and sub and sub not in inv.GIT_SUB:
            continue
        if cmd in ("tmux", "ip", "systemctl", "pip", "apt", "apt-get") and sub:
            continue
        out.append(p)
    return out


def cand_jobs(scale: float) -> list[dict]:
    rng, jobs = random.Random(7), []
    trees = {w: _tree(w) for w in range(fx.N_WORLDS)}
    core = [c for c in inv.inventory() if c not in NOT_MAIN]
    exec_cmds = [c for c in core if inv.available(c) and c not in inv.NO_EXEC]
    sys_cmds = [c for c in core if c not in exec_cmds]

    def add(kind, world, key, system, user, meta):
        jobs.append({"id": _id(kind, world, key), "system": system, "user": user,
                     "meta": {"kind": kind, "world": world, **meta}})

    # 1. invent: one command's documentation + a world
    for c in exec_cmds:
        for page in _pages(c):
            rounds = max(1, round((4 if c in EVERYDAY else 2) * scale))
            for w in range(fx.N_WORLDS):
                for r in range(rounds if w in TRAIN_WORLDS else 1):
                    user = (P.listing_block(trees[w]) + f"\nCOMMAND DOCUMENTATION:\n{_page_text(page, rng)}\n\n"
                            f"Invent 6 tasks for this user that use `{page.name}`.")
                    add("invent", w, f"{page.name}/{r}", P.INVENT_SYS, user, {"util": c, "page": page.name})
    # 1b. held-out commands: test worlds only (they never enter training)
    for c in inv.HELD_OUT:
        for page in _pages(c):
            for w in TEST_WORLDS:
                for r in range(2):
                    user = (P.listing_block(trees[w]) + f"\nCOMMAND DOCUMENTATION:\n{_page_text(page, rng)}\n\n"
                            f"Invent 6 tasks for this user that use `{page.name}`.")
                    add("invent", w, f"{page.name}/{r}", P.INVENT_SYS, user, {"util": c, "page": page.name, "held_out": True})
    # 2. compound: two or three steps
    for w in range(fx.N_WORLDS):
        for r in range(round(120 * scale) if w in TRAIN_WORLDS else 30):
            hints = ", ".join(rng.sample(exec_cmds, 2))
            user = P.listing_block(trees[w]) + f"\nHint words: {hints}\n\nInvent 5 multi-step tasks for this user."
            add("compound", w, r, P.COMPOUND_SYS, user, {"util": "compound"})
    # 2b. ambiguous: requests that should make the assistant ask first
    for w in range(fx.N_WORLDS):
        for r in range(round(60 * scale) if w in TRAIN_WORLDS else 12):
            user = P.listing_block(trees[w]) + "\nInvent 4 ambiguous requests for this user."
            add("ambiguous", w, r, P.AMBIG_SYS, user, {"util": "ask"})
    # 3. system: commands that cannot run in the sandbox
    for c in sys_cmds:
        for page in _pages(c):
            for r in range(max(1, round((24 if c in ("apt", "systemctl", "ssh", "curl", "ping", "ip", "kill", "sudo") else 12) * scale))):
                user = (f"COMMAND DOCUMENTATION:\n{_page_text(page, rng)}\n\nThe user is {rng.choice(CONTEXTS)}.\n"
                        f"Invent 6 tasks that use `{page.name}`.")
                add("system", None, f"{page.name}/{r}", P.SYSTEM_SYS, user, {"util": c, "page": page.name, "split": "test" if r % 8 == 7 else "train"})
    # 4. ground: adapt human-written seed pairs to a world
    by_util = defaultdict(list)
    for s in sources.seeds():
        by_util[inv.first_tokens(s["cmd"])[0]].append(s)
    seeds = []
    for u, rows in sorted(by_util.items()):
        rng.shuffle(rows)
        human = [r for r in rows if r["src"] != "bash-instruct"]
        synth = [r for r in rows if r["src"] == "bash-instruct"]
        seeds += (human[: round(150 * scale)] + synth[: round(60 * scale)])
    rng.shuffle(seeds)
    for i in range(0, len(seeds), 5):
        batch = seeds[i:i + 5]
        w = rng.choice(TRAIN_WORLDS if (i // 5) % 10 else TEST_WORLDS)
        pairs = "\n".join(f"{n + 1}. request: {s['nl']}\n   command: {s['cmd']}" for n, s in enumerate(batch))
        add("ground", w, i, P.GROUND_SYS, P.listing_block(trees[w]) + f"\nPAIRS TO ADAPT:\n{pairs}", {"util": "seed"})
    return jobs


def cand_jobs_v2(scale: float) -> list[dict]:
    """Jobs on the second-generation worlds (varied layouts, dictionary names; test worlds use unseen words)."""
    rng, jobs = random.Random(11), []
    train, test = list(fx.V2_TRAIN), list(fx.V2_TEST)
    trees = {w: _tree(w) for w in train + test}
    core = [c for c in inv.inventory() if c not in NOT_MAIN]
    exec_cmds = [c for c in core if inv.available(c) and c not in inv.NO_EXEC]

    def add(kind, world, key, system, user, meta):
        jobs.append({"id": _id("v2", kind, world, key), "system": system, "user": user, "meta": {"kind": kind, "world": world, **meta}})

    def invent(c, page, w, r, held=False):
        user = (P.listing_block(trees[w]) + f"\nCOMMAND DOCUMENTATION:\n{_page_text(page, rng)}\n\n"
                f"Invent 6 tasks for this user that use `{page.name}`.")
        add("invent", w, f"{page.name}/{r}", P.INVENT_SYS, user, {"util": c, "page": page.name, **({"held_out": True} if held else {})})

    for c in exec_cmds:
        for page in _pages(c):
            n = max(2, round((60 if c in EVERYDAY else 24) * scale))
            for r in range(n):
                invent(c, page, rng.choice(train), r)
            for w in rng.sample(test, 4):
                invent(c, page, w, 0)
    for c in inv.HELD_OUT:
        for page in _pages(c):
            for w in rng.sample(test, 6):
                invent(c, page, w, 0, held=True)
    for w in train + test:
        for r in range(round(30 * scale) if w in train else 8):
            hints = ", ".join(rng.sample(exec_cmds, 2))
            add("compound", w, r, P.COMPOUND_SYS, P.listing_block(trees[w]) + f"\nHint words: {hints}\n\nInvent 5 multi-step tasks for this user.", {"util": "compound"})
        for r in range(round(10 * scale) if w in train else 3):
            add("ambiguous", w, r, P.AMBIG_SYS, P.listing_block(trees[w]) + "\nInvent 4 ambiguous requests for this user.", {"util": "ask"})
    by_util = defaultdict(list)
    for sd in sources.seeds():
        by_util[inv.first_tokens(sd["cmd"])[0]].append(sd)
    seeds = []
    for u, rows in sorted(by_util.items()):
        rng.shuffle(rows)
        seeds += [r for r in rows if r["src"] != "bash-instruct"][: round(150 * scale)] + [r for r in rows if r["src"] == "bash-instruct"][: round(40 * scale)]
    rng.shuffle(seeds)
    for i in range(0, len(seeds), 5):
        w = rng.choice(train if (i // 5) % 10 else test)
        pairs = "\n".join(f"{n + 1}. request: {x['nl']}\n   command: {x['cmd']}" for n, x in enumerate(seeds[i:i + 5]))
        add("ground", w, i, P.GROUND_SYS, P.listing_block(trees[w]) + f"\nPAIRS TO ADAPT:\n{pairs}", {"util": "seed"})
    return jobs


def _wave_dir(wave: str) -> Path:
    d = ROOT / "data/interim" / wave
    d.mkdir(parents=True, exist_ok=True)
    return d


def stage_cand(wave: str, scale: float, limit: int = 0, worlds: str = "v1"):
    d = _wave_dir(wave)
    jobs = head.here_jobs() if worlds == "here" else head.contrast_jobs() if worlds == "contrast" else head.task_jobs() if worlds == "task" else head.cand_jobs() if worlds == "head" else head.sys_jobs() if worlds == "sys" else cand_jobs_v2(scale) if worlds == "v2" else cand_jobs(scale)
    if limit:  # dry run: a few jobs of every kind
        rng, by = random.Random(1), defaultdict(list)
        for j in jobs:
            by[j["meta"]["kind"] + ("-held" if j["meta"].get("held_out") else "") + "-" + j["meta"].get("context", "")].append(j)
        jobs = [j for k in by for j in rng.sample(by[k], min(limit, len(by[k])))]
    jobs.sort(key=lambda j: (j["meta"]["world"] is None, j["meta"]["world"] or 0))  # keep prefix-cache hits together
    with open(d / "cand_jobs.jsonl", "w") as f:
        for j in jobs:
            f.write(json.dumps({"id": j["id"], **j["meta"]}) + "\n")
    print("candidate jobs:", Counter(j["meta"]["kind"] for j in jobs), "total", len(jobs))
    print(asyncio.run(teacher.run_jobs(jobs, d / "cand_raw.jsonl", max_tokens=900, temperature=0.9, label="cand")))


def _load_meta(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, open(path))}


def stage_verify(wave: str):
    d = _wave_dir(wave)
    meta = _load_meta(d / "cand_jobs.jsonl")
    done = set()
    out_path = d / "cand_verified.jsonl"
    if out_path.exists():
        done = {json.loads(l)["id"] for l in open(out_path)}
    todo = []
    for jid, out in teacher.read_results(d / "cand_raw.jsonl").items():
        if jid not in meta:
            continue
        items = out.get("items") if isinstance(out, dict) else None
        for k, it in enumerate(items or []):
            if f"{jid}-{k}" in done:
                continue
            if isinstance(it, dict) and isinstance(it.get("command"), str) and isinstance(it.get("intent"), str):
                extra = {}
                if isinstance(it.get("request"), str) and it["request"].strip():
                    extra["request"] = it["request"].strip()
                if isinstance(it.get("changes"), bool):
                    extra["changes_said"] = it["changes"]
                if meta[jid]["kind"] == "ambiguous":
                    reqs = [x.strip() for x in it.get("requests", []) if isinstance(x, str) and x.strip()] if isinstance(it.get("requests"), list) else []
                    if not reqs or not isinstance(it.get("question"), str) or not isinstance(it.get("answer"), str):
                        continue
                    extra.update(requests=reqs[:3], question=it["question"].strip(), answer=it["answer"].strip())
                todo.append((jid, k, it["intent"].strip(), it["command"].strip(), extra))
    print("candidates to verify:", len(todo))

    def work(t):
        jid, k, intent, cmd, extra = t
        m = meta[jid]
        try:
            v = verify.verify(cmd, m["world"], allow_held_out=bool(m.get("held_out")))
        except Exception as e:  # one pathological command must not stop the run
            v = {"ok": False, "why": f"sandbox-error:{type(e).__name__}", "tier": "exec", "mutating": False, "template": ""}
        if m["kind"] == "task" and not v["ok"] and v["why"] == "placeholder" and re.search(r"/dev/sd[a-z]\b", cmd):
            # "write the image to /dev/sdb" is a real everyday task: a whole disk is a value here, not a stand-in
            try:
                v2 = verify.verify(re.sub(r"(/dev/sd[a-z])\b", r"\g<1>9", cmd), m["world"])
                if v2["ok"]:
                    v = {**v2, "mutating": True}
            except Exception:
                pass
        if m["kind"] == "repo" and v["ok"]:   # typed inside a git project: git only, and no moving elsewhere
            if not cmd.startswith("git ") or " -C " in cmd or verify.utilities(cmd) != ["git"] * len(verify.utilities(cmd)):
                v.update(ok=False, why="not-plain-git")
            else:
                v["mutating"] = verify.git_changes(cmd)
        if m["kind"] == "sys" and not v["ok"]:   # outside the home folder the sandbox sees less: three harmless reasons to fail
            why = v["why"]
            if (why == "no-effect"                                                            # writes outside the home, or finds nothing on this machine
                    or (why.startswith("exit-") and verify.missing_system_file_only(cmd, m["world"]))  # this machine lacks the file
                    or (why == "exit-1" and verify.no_match_only(cmd, m["world"]))):              # grep found nothing on this machine
                v.update(ok=True, why="", tier="syntax", first_why=why, mutating=bool(verify._MUTATING_WORDS.search(cmd)))
        if m.get("context"):
            extra = {**extra, "context": m["context"]}
        return {"id": f"{jid}-{k}", "job": jid, "kind": m["kind"], "world": m["world"], "util": m["util"],
                "held_out": bool(m.get("held_out")), "split": m.get("split"), "intent": intent, "cmd": cmd, **extra, **v}

    stats = Counter()
    # errors="replace": a command may create a file whose name is not valid UTF-8; that must not stop the run
    with ThreadPoolExecutor(max_workers=12) as pool, open(out_path, "a", errors="replace") as f:
        for i, rec in enumerate(pool.map(work, todo, chunksize=16)):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            stats["ok" if rec["ok"] else rec["why"].split(":")[0]] += 1
            if (i + 1) % 5000 == 0:
                print(f"  verified {i + 1}/{len(todo)} {dict(stats.most_common(6))}", flush=True)
    print("verify:", dict(stats.most_common(12)))


def stage_regit(wave: str):
    """Check rejected git candidates again with the current rules (git operations the homes cannot perform are accepted
    when the repository location is right). Rewrites cand_verified.jsonl atomically; run it only while no other
    stage of this wave is writing that file. Phrasing and judging afterwards pick up the newly accepted commands."""
    d = _wave_dir(wave)
    rows = [json.loads(l) for l in open(d / "cand_verified.jsonl")]
    todo = [i for i, r in enumerate(rows) if not r["ok"] and r["world"] is not None and "git" in r["cmd"]
            and (r["why"].startswith(("exit-", "stderr:")) or r["why"] == "no-effect")]
    print(f"rejected git candidates to check again: {len(todo)} of {len(rows)}")

    def work(i):
        r = rows[i]
        try:
            return i, verify.verify(r["cmd"], r["world"], allow_held_out=bool(r.get("held_out")))
        except Exception as e:
            return i, {"ok": False, "why": f"sandbox-error:{type(e).__name__}"}

    stats = Counter()
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, v in pool.map(work, todo, chunksize=16):
            if v["ok"]:
                rows[i].update(v)
                stats["accepted"] += 1
                stats["accepted " + (verify.git_stub(rows[i]["cmd"]) and verify._GIT_SEG.search(rows[i]["cmd"]) and verify._GIT_SEG.search(rows[i]["cmd"]).group(2) or "clone/config")] += 1
            else:
                stats["still rejected"] += 1
    tmp = d / "cand_verified.tmp"
    with open(tmp, "w", errors="replace") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(d / "cand_verified.jsonl")
    print("regit:", dict(stats.most_common()))


def stage_oos(wave: str):
    """Things people type that are not tasks (head.OOS_SYS). Raw answers go to oos_raw.jsonl; the builder filters."""
    d = _wave_dir(wave)
    jobs = head.oos_jobs()
    print("not-a-task jobs:", len(jobs))
    print(asyncio.run(teacher.run_jobs(jobs, d / "oos_raw.jsonl", max_tokens=900, temperature=1.0, label="oos")))


def stage_head_fixed(wave: str):
    """Append the hand-written head commands (head.FIXED) as verified candidates; skips those already there."""
    d = _wave_dir(wave)
    path = d / "cand_verified.jsonl"
    have = {json.loads(l)["id"] for l in open(path)} if path.exists() else set()
    rows = [r for r in head.fixed_rows() if r["id"] not in have]
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"head: {len(rows)} fixed rows added ({len({r['cmd'] for r in head.fixed_rows()})} commands)")


def relevant_listing(cmd: str, world: int | None, cap: int = 30) -> str:
    """`ls -p` of the home folder and of every folder the command touches."""
    if world is None:
        return ""
    root = FIX / f"w{world:02d}"
    try:
        toks = shlex.split(cmd)
    except ValueError:
        toks = cmd.split()
    dirs = ["."]
    for t in toks:
        t = t.split("=")[-1].rstrip("/")
        for cand in (t, os.path.dirname(t)):
            if cand and not cand.startswith(("/", "-", "~")) and "*" not in cand and (root / cand).is_dir() and cand not in dirs:
                dirs.append(cand)
        if "*" in t and os.path.dirname(t) and (root / os.path.dirname(t)).is_dir() and os.path.dirname(t) not in dirs:
            dirs.append(os.path.dirname(t))
    blocks = []
    for dname in dirs[:5]:
        entries = sorted(os.listdir(root / dname))
        names = [e + ("/" if (root / dname / e).is_dir() else "") for e in entries if e != ".git"]
        more = f"  (+{len(names) - cap} more)" if len(names) > cap else ""
        blocks.append(f"{'~' if dname == '.' else dname}/: " + "  ".join(names[:cap]) + more)
    return "\n".join(blocks)


def stage_phrase(wave: str, n: int = 8):
    d = _wave_dir(wave)
    rows = [r for r in map(json.loads, open(d / "cand_verified.jsonl")) if r["ok"]]
    # one phrasing job per distinct (world, command)
    # optional limit (file phrase_max_per_template.txt in the wave folder): once a command template has that many
    # phrased commands, further commands of the same template are skipped. Already-phrased commands always stay.
    lim_file = d / "phrase_max_per_template.txt"
    limit = int(lim_file.read_text().strip()) if lim_file.exists() else 0
    done = teacher.done_ids(d / "phrase_raw.jsonl") if limit else set()
    per_tpl = Counter(r["template"] for r in rows if r["id"] in done)
    seen, jobs, repeats = set(), [], Counter()
    for r in rows:
        if r["kind"] == "ambiguous":  # these already carry their own requests
            continue
        style = r.get("style")
        if r["kind"] == "task" and r["world"] is None:
            # a task the teacher wrote in several batches is a common one: each further occurrence gets its own
            # phrasing job leaning to another way of speaking (up to all six), so common tasks get more wordings
            k = repeats[r["cmd"]]
            repeats[r["cmd"]] += 1
            if k >= len(head.STYLES):
                continue
            style = head.STYLES[k] if k else None
        key = (r["world"], r["cmd"], style)
        if key in seen:
            continue
        seen.add(key)
        if limit and r["id"] not in done:
            if per_tpl[r["template"]] >= limit:
                continue
            per_tpl[r["template"]] += 1
        listing = relevant_listing(r["cmd"], r["world"])
        user = f"COMMAND: {r['cmd']}\nWHAT IT DOES: {r['intent']}\n"
        if listing:
            user += f"FOLDER CONTENTS:\n{listing}\n"
        if r.get("context"):
            user += head.CONTEXT[r["context"]] + "\n"
        user += f"\nWrite {n} requests."
        if style:   # several jobs for one very common command, each leaning to another way of speaking
            user += f" Other batches cover other wordings of this same command; in this batch lean towards: {style}."
        jobs.append({"id": r["id"], "system": P.PHRASE_SYS, "user": user})
    print("phrasing jobs:", len(jobs), "from", len(rows), "verified candidates")
    print(asyncio.run(teacher.run_jobs(jobs, d / "phrase_raw.jsonl", max_tokens=1100, temperature=1.0, label="phrase")))


def phrase_items(d: Path) -> dict[str, list[dict]]:
    """Cleaned phrasing results: candidate id -> [{"q", "voice", "probe"}]."""
    out = {}
    for cid, o in teacher.read_results(d / "phrase_raw.jsonl").items():
        items = o.get("items") if isinstance(o, dict) else None
        good = []
        for it in items or []:
            if isinstance(it, dict) and isinstance(it.get("q"), str) and 3 <= len(it["q"].strip()) <= 300:
                probe = it.get("probe")
                good.append({"q": " ".join(it["q"].split()), "voice": str(it.get("voice", ""))[:12],
                             "probe": probe.strip() if isinstance(probe, str) and probe.strip() else None})
        if good:
            out[cid] = good
    return out


def stage_judge(wave: str):
    d = _wave_dir(wave)
    cands = {r["id"]: r for r in map(json.loads, open(d / "cand_verified.jsonl")) if r["ok"]}
    jobs = []
    for cid, items in phrase_items(d).items():
        r = cands.get(cid)
        if not r:
            continue
        user = f"COMMAND: {r['cmd']}\n"
        listing = relevant_listing(r["cmd"], r["world"])
        if listing:
            user += f"FOLDER CONTENTS:\n{listing}\n"
        if r.get("stdout"):
            user += f"IT PRINTED:\n{r['stdout'][:400]}\n"
        if r.get("diff") and any(r["diff"].values()):
            user += f"IT CHANGED: {json.dumps(r['diff'])[:300]}\n"
        if r.get("context"):
            user += (head.CONTEXT[r["context"]] + "\n" if r["context"] == "sys" else
                     head.CONTEXT[r["context"]].replace("The requests must not", "Requests are fine if they do not") + " (So the command is NOT started in the home folder here.)\n")
        user += "REQUESTS:\n" + "\n".join(f"{i + 1}. {it['q']}" for i, it in enumerate(items))
        jobs.append({"id": cid, "system": P.JUDGE_SYS, "user": user})
    print("judge jobs:", len(jobs))
    print(asyncio.run(teacher.run_jobs(jobs, d / "judge_raw.jsonl", max_tokens=500, temperature=0.0, label="judge")))
    stage_judge_ambig(wave)


def stage_judge_ambig(wave: str):
    """Ask-examples get their own check: was a question really needed, is it a fair question, is the command right."""
    d = _wave_dir(wave)
    jobs = []
    for r in map(json.loads, open(d / "cand_verified.jsonl")):
        if not r["ok"] or r["kind"] != "ambiguous":
            continue
        user = "REQUEST WORDINGS:\n" + "\n".join(f"{i + 1}. {q}" for i, q in enumerate(r.get("requests", [])))
        user += f"\nQUESTION THE ASSISTANT ASKS: {r['question']}\nUSER'S ANSWER: {r['answer']}\nFINAL COMMAND: {r['cmd']}\n"
        user += f"FOLDER CONTENTS:\n{_tree(r['world'])}\n"
        jobs.append({"id": r["id"], "system": P.AMBIG_JUDGE_SYS, "user": user})
    print("ask-example judge jobs:", len(jobs))
    print(asyncio.run(teacher.run_jobs(jobs, d / "judge_ambig_raw.jsonl", max_tokens=400, temperature=0.0, label="judge-ask")))


# ---------------------------------------------------------------------------------------------- manual-page wave
_PLACEHOLDER = re.compile(r"\{\{(.*?)\}\}")
_KEYPRESS = re.compile(r"<[A-Za-z][A-Za-z0-9 +_-]*>")


def docs_pages() -> list[str]:
    """Manual pages outside the executed core: their tools are taught through `man` + adapting an example."""
    core = set(inv.CORE) | set(inv.HELD_OUT)
    ix = docs.index()
    out = []
    for k in ix.keys:
        p = ix.pages[k]
        if p.name.split()[0] in core or k in core:
            continue
        if any(usable_example(c) for _, c in p.examples):
            out.append(k)
    return out


def usable_example(c: str) -> bool:
    return len(c) <= 170 and not _KEYPRESS.search(_PLACEHOLDER.sub("", c)) and c.isascii()


def template_regex(c: str) -> re.Pattern:
    parts, pos = [], 0
    for m in _PLACEHOLDER.finditer(c):
        parts.append(r"\s+".join(re.escape(x) for x in re.split(r"\s+", c[pos:m.start()])))
        parts.append("(.+?)")
        pos = m.end()
    parts.append(r"\s+".join(re.escape(x) for x in re.split(r"\s+", c[pos:])))
    return re.compile("".join(parts))


def _values_stated(values: list[str], q: str) -> bool:
    ql = q.lower()
    for v in values:
        for tok in v.replace('"', " ").replace("'", " ").split():
            for piece in tok.split("/"):
                piece = piece.strip(".,;:()[]{}=").lower()
                if piece and piece not in ("~", "..", "http:", "https:") and piece not in ql:
                    return False
    return True


def stage_docs(wave: str, limit: int = 0):
    """One teacher job per manual page; every returned command must be an exact filling of its template."""
    d = _wave_dir(wave)
    ix = docs.index()
    keys = docs_pages()
    if limit:
        keys = sorted(keys, key=lambda k: _id("docs", k))[:limit]
    jobs = []
    for k in keys:
        p = ix.pages[k]
        lines = [f"TOOL: {p.name}", f"SUMMARY: {p.summary}", "EXAMPLES:"]
        lines += [f"{n + 1}. {dsc}\n   {c}" for n, (dsc, c) in enumerate(p.examples) if usable_example(c)]
        jobs.append({"id": _id("docs", k), "system": P.DOCS_SYS, "user": "\n".join(lines), "meta": {"page": k}})
    print("manual-page jobs:", len(jobs))
    print(asyncio.run(teacher.run_jobs(jobs, d / "docs_raw.jsonl", max_tokens=1800, temperature=0.9, label="docs")))
    res = teacher.read_results(d / "docs_raw.jsonl")
    stats = Counter()
    with open(d / "docs_verified.tmp", "w") as f:
        for j in jobs:
            o = res.get(j["id"])
            k = j["meta"]["page"]
            p = ix.pages[k]
            for it in (o.get("items") if isinstance(o, dict) else None) or []:
                stats["items"] += 1
                if not (isinstance(it, dict) and isinstance(it.get("command"), str) and isinstance(it.get("requests"), list)
                        and str(it.get("n", "")).isdigit() and 1 <= int(it["n"]) <= len(p.examples)):
                    stats["malformed"] += 1
                    continue
                n = int(it["n"]) - 1
                tpl, cmd = p.examples[n][1], " ".join(it["command"].split())
                m = template_regex(tpl).fullmatch(cmd)
                why = ("not-usable" if not usable_example(tpl) else "not-a-filling" if not m else "placeholder" if "{{" in cmd or "}}" in cmd
                       else "non-ascii" if not cmd.isascii() else "length" if len(cmd) > 200 else "syntax" if not sandbox.syntax_ok(cmd) else "")
                if why:
                    stats[why] += 1
                    continue
                reqs = []
                for q in it["requests"]:
                    if isinstance(q, str) and 8 <= len(q.strip()) <= 300 and q.isascii():
                        if _values_stated(list(m.groups()), q):
                            reqs.append(" ".join(q.split()))
                        else:
                            stats["request-missing-value"] += 1
                if not reqs:
                    stats["no-request"] += 1
                    continue
                stats["ok"] += 1
                stats["requests"] += len(reqs)
                f.write(json.dumps({"id": f"{j['id']}-{n}", "page": k, "n": n, "cmd": cmd, "requests": reqs}, ensure_ascii=False) + "\n")
    (d / "docs_verified.tmp").replace(d / "docs_verified.jsonl")
    print("manual-page wave:", dict(stats))




def stage_stats(wave: str):
    d = _wave_dir(wave)
    p = d / "cand_verified.jsonl"
    if p.exists():
        rows = [json.loads(l) for l in open(p)]
        ok = [r for r in rows if r["ok"]]
        print(f"candidates {len(rows)}, kept {len(ok)} ({100 * len(ok) / max(1, len(rows)):.0f}%)")
        print(" by kind:", {k: f"{sum(r['ok'] for r in rows if r['kind'] == k)}/{sum(r['kind'] == k for r in rows)}"
                            for k in sorted({r['kind'] for r in rows})})
        print(" rejected because:", Counter(r["why"].split(":")[0] for r in rows if not r["ok"]).most_common(10))
        print(" distinct commands:", len({r["cmd"] for r in ok}), "distinct templates:", len({r["template"] for r in ok}))
        print(" tier:", Counter(r["tier"] for r in ok), "mutating:", sum(r["mutating"] for r in ok))
        print(" top utilities:", Counter(verify.utilities(r["cmd"])[0] for r in ok).most_common(20))
    q = d / "phrase_raw.jsonl"
    if q.exists():
        res = teacher.read_results(q)
        n = sum(len(o.get("items", [])) for o in res.values() if isinstance(o, dict))
        print(f"phrasing jobs done {len(res)}, requests written {n}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cand", "verify", "regit", "head-fixed", "oos", "phrase", "judge", "judge-ask", "docs", "all", "stats", "count"])
    ap.add_argument("--wave", default="w1")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0, help="dry run: this many jobs per kind")
    ap.add_argument("--worlds", choices=["v1", "v2", "head", "sys", "task", "contrast", "here"], default="v1", help="which fixture worlds the candidate jobs use")
    a = ap.parse_args()
    if a.stage == "count":
        jobs = cand_jobs_v2(a.scale) if a.worlds == "v2" else cand_jobs(a.scale)
        print(Counter(j["meta"]["kind"] for j in jobs), "total", len(jobs))
        print("avg prompt chars:", sum(len(j["system"]) + len(j["user"]) for j in jobs) // len(jobs))
        sys.exit()
    if a.stage in ("cand", "all"):
        stage_cand(a.wave, a.scale, a.limit, a.worlds)
    if a.stage in ("verify", "all"):
        stage_verify(a.wave)
    if a.stage == "oos":
        stage_oos(a.wave)
    if a.stage == "head-fixed":
        stage_head_fixed(a.wave)
    if a.stage == "regit":
        stage_regit(a.wave)
    if a.stage in ("phrase", "all"):
        stage_phrase(a.wave)
    if a.stage in ("judge", "all"):
        stage_judge(a.wave)
    if a.stage == "judge-ask":
        stage_judge_ambig(a.wave)
    if a.stage == "docs":
        stage_docs(a.wave, a.limit)
    if a.stage in ("stats", "all"):
        stage_stats(a.wave)
