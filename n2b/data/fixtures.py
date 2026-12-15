"""Deterministic fake home directories ("worlds") used to ground and verify commands.

Each world is built from a seed: same seed, same tree. Worlds mix a persona's folders
(documents, photos, a code project with git history, logs, data files, archives) with the
awkward cases real users hit: names with spaces, hidden files, symlinks, empty folders,
duplicates, odd permissions, old and new modification times.

    python -m n2b.data.fixtures build data/fixtures --n 30
"""
from __future__ import annotations

import io
import json
import os
import random
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

N_WORLDS = 30
TEST_WORLDS = range(24, 30)  # never used to build training examples

WORDS = ("alpha river stone maple cloud ember harbor violet copper meadow falcon tundra lantern "
         "orchid summit canyon breeze quartz willow marble pepper anchor saffron glacier thistle "
         "walnut comet delta echo fjord garnet hazel indigo jasper kelp lotus mango nectar onyx "
         "prairie quill raven sage tulip umber vapor wren yarrow zephyr").split()
NAMES = "anna ben chloe dmitri elif farid grace hugo ines jonas kira leo maya nico olga pavel".split()
DOC_TOPICS = ("budget invoice meeting-notes report resume thesis recipe todo travel-plan lease "
              "contract syllabus minutes proposal summary letter checklist ideas journal").split()
PHOTO_EVENTS = "birthday beach hiking wedding graduation roadtrip concert picnic skiing family".split()
PROJECTS = "webapp scraper blog notes-cli weather-bot inventory game-jam api-server dotfiles thesis-code".split()
SERVICES = "nginx app backup cron auth sync mail db worker deploy".split()
LEVELS = ["INFO"] * 6 + ["WARNING"] * 2 + ["ERROR", "DEBUG"]
LOREM = ("the quick brown fox jumps over the lazy dog while the river keeps moving toward the sea "
         "and nobody remembers who planted the old maple at the edge of the meadow").split()
PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
                    "0000000a49444154789c6300010000050001a5f645400000000049454e44ae426082")


def _text(rng: random.Random, lines: int) -> str:
    return "".join(" ".join(rng.choices(LOREM, k=rng.randint(4, 12))).capitalize() + ".\n"
                   for _ in range(lines))


def _csv(rng: random.Random, rows: int) -> str:
    kind = rng.choice(["sales", "people", "sensors"])
    if kind == "sales":
        head = "date,region,product,units,price"
        gen = lambda: (f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d},"
                       f"{rng.choice(['north', 'south', 'east', 'west'])},{rng.choice(WORDS)},"
                       f"{rng.randint(1, 90)},{rng.randint(2, 400)}.{rng.randint(0, 99):02d}")
    elif kind == "people":
        head = "id,name,email,city,age"
        gen = lambda: (f"{rng.randint(1000, 9999)},{rng.choice(NAMES)},{rng.choice(NAMES)}@example.com,"
                       f"{rng.choice(['berlin', 'izmir', 'lyon', 'porto', 'oslo'])},{rng.randint(18, 80)}")
    else:
        head = "timestamp,sensor,temperature,humidity"
        gen = lambda: (f"{1765000000 + rng.randint(0, 900000)},s{rng.randint(1, 8)},"
                       f"{rng.uniform(-5, 38):.1f},{rng.randint(20, 95)}")
    return head + "\n" + "".join(gen() + "\n" for _ in range(rows))


def _log(rng: random.Random, lines: int, svc: str) -> str:
    out, t = [], 1765000000 + rng.randint(0, 500000)
    for _ in range(lines):
        t += rng.randint(1, 600)
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t))
        lvl = rng.choice(LEVELS)
        msg = rng.choice(["request served", "connection reset by peer", "user login", "disk usage high",
                          "job finished", "timeout waiting for upstream", "cache miss", "retrying",
                          "permission denied", "config reloaded"])
        out.append(f"{ts} {svc}[{rng.randint(100, 9999)}] {lvl} {msg} "
                   f"ip=10.0.{rng.randint(0, 9)}.{rng.randint(1, 254)} ms={rng.randint(1, 3000)}\n")
    return "".join(out)


def _code(rng: random.Random, ext: str) -> str:
    fn = rng.choice(WORDS)
    if ext == "py":
        return (f"#!/usr/bin/env python3\nimport sys\n\n\ndef {fn}(n):\n    # TODO: handle negatives\n"
                f"    return [i * {rng.randint(2, 9)} for i in range(n)]\n\n\n"
                f"if __name__ == '__main__':\n    print({fn}(int(sys.argv[1]) if len(sys.argv) > 1 else 5))\n")
    if ext == "sh":
        return f"#!/bin/bash\nset -e\necho \"running {fn}\"\nfor f in *.txt; do\n  wc -l \"$f\"\ndone\n"
    if ext == "js":
        return f"// TODO: add tests\nfunction {fn}(a, b) {{\n  return a + b * {rng.randint(2, 9)};\n}}\nmodule.exports = {{ {fn} }};\n"
    if ext == "c":
        return f"#include <stdio.h>\n\nint main(void) {{\n    printf(\"{fn} %d\\n\", {rng.randint(1, 99)});\n    return 0;\n}}\n"
    return _text(rng, 6)


class World:
    def __init__(self, root: Path, seed: int):
        self.root, self.rng, self.seed = root, random.Random(seed), seed
        self.now = time.time()

    def w(self, rel: str, data: str | bytes, *, mode: int | None = None, age_days: float | None = None):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data.encode() if isinstance(data, str) else data)
        if mode is not None:
            p.chmod(mode)
        age = self.rng.choice([0.1, 1, 3, 6, 12, 40, 90, 400]) if age_days is None else age_days
        t = self.now - age * 86400
        os.utime(p, (t, t))
        return p

    def build(self):
        rng, w = self.rng, self.w
        pick = lambda seq, k: rng.sample(list(seq), k)
        # documents
        docs = "Documents" if rng.random() < 0.7 else "docs"
        for topic in pick(DOC_TOPICS, rng.randint(5, 9)):
            ext = rng.choice(["txt", "txt", "md", "md", "pdf", "docx"])
            name = f"{topic}-{rng.choice(['2024', '2025', '2026', 'final', 'draft', 'v2'])}.{ext}"
            if rng.random() < 0.2:
                name = name.replace("-", " ").title().replace(f".{ext.title()}", f".{ext}")
            body = _text(rng, rng.randint(3, 60)) if ext in ("txt", "md") else os.urandom(rng.randint(200, 4000))
            w(f"{docs}/{rng.choice(['', 'work/', 'personal/', 'old/'])}{name}", body)
        w(f"{docs}/notes.txt", "buy milk\ncall the landlord\nTODO renew passport\n" + _text(rng, 5))
        # duplicates and an empty file
        dup = _text(rng, 12)
        w(f"{docs}/copy-of-report.txt", dup)
        w(f"{docs}/old/report-backup.txt", dup)
        w(f"{docs}/empty.txt", "")
        # photos
        pics = rng.choice(["Pictures", "Photos", "pics"])
        for ev in pick(PHOTO_EVENTS, rng.randint(2, 4)):
            year = rng.choice([2023, 2024, 2025, 2026])
            for i in range(rng.randint(3, 8)):
                ext = rng.choice(["jpg", "jpg", "jpg", "png", "JPG", "heic"])
                w(f"{pics}/{ev}-{year}/IMG_{rng.randint(1000, 9999)}.{ext}", PNG + os.urandom(rng.randint(100, 30000)))
        w(f"{pics}/screenshot 2026-11-0{rng.randint(1, 9)}.png", PNG)
        # downloads: archives, installers, leftovers
        dl = "Downloads"
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for i in range(rng.randint(2, 5)):
                data = _text(rng, 8).encode()
                ti = tarfile.TarInfo(f"{rng.choice(WORDS)}/file{i}.txt"); ti.size = len(data); ti.mtime = 1700000000
                tf.addfile(ti, io.BytesIO(data))
        self.tarname = f"{rng.choice(['backup', 'archive', 'export', 'site', 'data'])}-{rng.choice(WORDS)}.tar.gz"
        w(f"{dl}/{self.tarname}", buf.getvalue())
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for i in range(rng.randint(2, 4)):
                zf.writestr(zipfile.ZipInfo(f"{rng.choice(WORDS)}{i}.csv", (2025, 1, 1, 0, 0, 0)), _csv(rng, 10))
        w(f"{dl}/{rng.choice(['photos', 'invoices', 'dataset', 'slides'])}.zip", buf.getvalue())
        w(f"{dl}/installer-{rng.randint(1, 9)}.{rng.randint(0, 20)}.deb", os.urandom(rng.randint(20_000, 60_000)))
        w(f"{dl}/video-{rng.choice(WORDS)}.mp4", os.urandom(rng.randint(150_000, 300_000)))
        w(f"{dl}/{rng.choice(WORDS)}.iso", os.urandom(rng.randint(80_000, 140_000)), age_days=500)
        for i in range(rng.randint(1, 3)):
            w(f"{dl}/{rng.choice(DOC_TOPICS)} ({i + 1}).pdf", os.urandom(3000))
        # data
        for i in range(rng.randint(2, 4)):
            w(f"data/{rng.choice(WORDS)}_{rng.choice(['2025', '2026', 'q1', 'q3'])}.csv", _csv(rng, rng.randint(15, 300)))
        w("data/config.json", json.dumps({"name": rng.choice(WORDS), "port": rng.randint(1024, 9999),
                                           "debug": rng.random() < 0.5, "hosts": pick(NAMES, 3)}, indent=2) + "\n")
        w("data/words.txt", "".join(x + "\n" for x in rng.choices(WORDS, k=120)))
        w("data/numbers.txt", "".join(f"{rng.randint(1, 500)}\n" for _ in range(80)))
        # logs
        for svc in pick(SERVICES, rng.randint(3, 5)):
            w(f"logs/{svc}.log", _log(rng, rng.randint(40, 400), svc), age_days=rng.choice([0.05, 0.5, 2]))
            if rng.random() < 0.6:
                w(f"logs/{svc}.log.1", _log(rng, 60, svc), age_days=9)
            if rng.random() < 0.3:
                w(f"logs/old/{svc}-2025.log", _log(rng, 30, svc), age_days=380)
        # scripts and odd permissions
        w("bin/backup.sh", _code(rng, "sh"), mode=0o755)
        w("bin/cleanup.sh", _code(rng, "sh"), mode=0o644)
        w(f"{docs}/secret-{rng.choice(WORDS)}.txt", "pin 4821\n", mode=0o600)
        w("data/readonly.csv", _csv(rng, 5), mode=0o444)
        # hidden files, tmp junk, empty dirs, symlink
        w(".bashrc", "alias ll='ls -la'\nexport EDITOR=nano\n")
        w(".config/app/settings.ini", f"[main]\ntheme={rng.choice(['dark', 'light'])}\nlang=en\n")
        for i in range(rng.randint(1, 4)):
            w(f"{rng.choice([docs, dl, 'data'])}/{rng.choice(WORDS)}.tmp", "junk\n")
            w(f"{rng.choice([docs, 'data'])}/{rng.choice(WORDS)}.bak", "old\n", age_days=200)
        (self.root / "empty-folder").mkdir(exist_ok=True)
        (self.root / "Desktop").mkdir(exist_ok=True)
        os.symlink(f"{docs}/notes.txt", self.root / "notes-link")
        # a code project with git history
        self.project = f"projects/{rng.choice(PROJECTS)}"
        pr = self.project
        exts = pick(["py", "sh", "js", "c"], 2)
        for i in range(rng.randint(4, 9)):
            e = rng.choice(exts)
            w(f"{pr}/{rng.choice(['src/', 'src/', 'lib/', 'tests/', ''])}{rng.choice(WORDS)}.{e}", _code(rng, e))
        w(f"{pr}/README.md", f"# {pr.split('/')[1]}\n\n" + _text(rng, 4))
        w(f"{pr}/.gitignore", "*.tmp\nbuild/\n__pycache__/\n")
        w(f"{pr}/Makefile", "all:\n\techo build\n\nclean:\n\trm -rf build\n")
        w(f"{pr}/build/output.o", os.urandom(2000))
        self._git(pr)
        return self

    def _git(self, pr: str):
        cwd, rng = self.root / pr, self.rng
        env = {"PATH": os.environ["PATH"], "HOME": str(self.root), "GIT_CONFIG_GLOBAL": "/dev/null",
               "GIT_CONFIG_SYSTEM": "/dev/null", "GIT_AUTHOR_NAME": rng.choice(NAMES), "GIT_AUTHOR_EMAIL": "dev@example.com",
               "GIT_COMMITTER_NAME": "dev", "GIT_COMMITTER_EMAIL": "dev@example.com"}

        def g(*a, date=None):
            e = dict(env)
            if date:
                e["GIT_AUTHOR_DATE"] = e["GIT_COMMITTER_DATE"] = date
            subprocess.run(["git", "-c", "init.defaultBranch=main", "-c", "commit.gpgsign=false", *a], cwd=cwd,
                           env=e, check=True, capture_output=True)

        g("init", "-q")
        g("add", "-A")
        g("commit", "-qm", "initial commit", date="2026-09-01T10:00:00Z")
        for i, msg in enumerate(rng.sample(["fix typo in readme", "add logging", "refactor helpers", "bump version",
                                            "handle empty input", "update docs"], rng.randint(2, 4))):
            with open(cwd / "README.md", "a") as f:
                f.write(f"\n- {msg}\n")
            g("commit", "-qam", msg, date=f"2026-1{i % 2}-{10 + i:02d}T12:00:00Z")
        if rng.random() < 0.6:
            g("branch", rng.choice(["feature/login", "dev", "bugfix-42", "experiment"]))
        # leave the tree dirty: one modified and one untracked file
        with open(cwd / "README.md", "a") as f:
            f.write("\nwork in progress\n")
        (cwd / "scratch.txt").write_text("untracked notes\n")


# ------------------------------------------------------------------------------------------- second generation
# Worlds 100+ ("v2"): no fixed skeleton. Folder names, depth, file names and file types all vary, and names come
# from a dictionary of ~50k words split into a training part and a test part, so that test worlds contain names
# (and whole layouts) never seen in training. This is what forces the model to copy names instead of recalling them.
V2_TRAIN = range(100, 200)
V2_TEST = range(200, 220)
DICT = Path("/usr/share/dict/american-english")
FOLDER_POOL = {
    "docs": ["Documents", "documents", "docs", "Docs", "papers", "paperwork", "office", "writing"],
    "dl": ["Downloads", "downloads", "incoming", "Inbox"],
    "pics": ["Pictures", "Photos", "photos", "pics", "images", "camera", "Screenshots"],
    "media": ["Music", "music", "Videos", "videos", "Movies", "podcasts", "recordings"],
    "code": ["projects", "Projects", "code", "dev", "src", "repos", "workspace", "git"],
    "data": ["data", "datasets", "exports", "reports", "spreadsheets", "stats"],
    "logs": ["logs", "log", "var-log", "server-logs"],
    "misc": ["Desktop", "tmp", "scratch", "backup", "backups", "Backups", "archive", "old", "notes", "Notes", "school", "uni",
             "courses", "work", "Work", "finance", "taxes", "recipes", "books", "scripts", "bin", "tools", "shared", "todo"],
}
EXT_TEXT = ["txt", "txt", "md", "md", "log", "csv", "csv", "json", "yaml", "ini", "html", "tex", "py", "sh", "js", "c", "conf", "xml", "tsv"]
EXT_BIN = ["pdf", "pdf", "docx", "xlsx", "pptx", "jpg", "jpg", "png", "gif", "mp3", "mp4", "mkv", "wav", "iso", "deb", "bin", "odt", "epub"]


@__import__("functools").lru_cache(maxsize=1)
def _dict_words() -> tuple[list[str], list[str], list[str], list[str]]:
    """(train words, test words, common train words, common test words); the split is by a hash of the word."""
    import hashlib
    words = sorted(w for w in DICT.read_text().split() if 4 <= len(w) <= 8 and w.isascii() and w.isalpha() and w.islower())
    common = set((Path(__file__).parent / "common_words.txt").read_text().split())
    is_test = lambda w: hashlib.blake2b(w.encode(), digest_size=2).digest()[0] % 8 == 0
    tr, te = [w for w in words if not is_test(w)], [w for w in words if is_test(w)]
    return tr, te, [w for w in tr if w in common], [w for w in te if w in common]


class World2(World):
    def __init__(self, root: Path, seed: int, test: bool):
        super().__init__(root, seed)
        d = _dict_words()
        self.words, self.common = d[1 if test else 0], d[3 if test else 2]

    def word(self) -> str:
        """Half everyday words, half anything from the dictionary."""
        return self.rng.choice(self.common if self.rng.random() < 0.5 else self.words)

    def name(self) -> str:
        """A file stem in one of the styles people actually use."""
        r, a, b = self.rng, self.word(), self.word()
        year = r.choice([2019, 2021, 2022, 2023, 2024, 2025, 2026])
        return r.choice([
            lambda: a, lambda: a, lambda: a, lambda: f"{a}-{b}", lambda: f"{a}-{b}", lambda: f"{a}_{b}", lambda: f"{a.title()}{b.title()}",
            lambda: f"{a} {b}", lambda: f"{a.title()} {b}", lambda: f"{a}{r.randint(1, 99)}", lambda: f"{a}-v{r.randint(1, 9)}",
            lambda: f"{a}_{year}", lambda: f"{a}-{year}", lambda: f"{year}-{r.randint(1, 12):02d}-{a}",
            lambda: f"{a}-{r.choice(['final', 'draft', 'old', 'new', 'copy', 'backup'])}", lambda: f"{a} ({r.randint(1, 3)})",
        ])()

    def folder_name(self) -> str:
        r, a, b = self.rng, self.word(), self.word()
        return r.choice([lambda: a, lambda: a, lambda: a, lambda: a.title(), lambda: f"{a}-{b}", lambda: f"{a}_{b}", lambda: f"{a.title()} {b.title()}",
                         lambda: f"{a}-{r.choice([2023, 2024, 2025, 2026])}", lambda: f"{a} {b}",
                         lambda: r.choice(['old', 'new', 'tmp', 'misc', 'archive', '2025', '2026', 'backup', 'drafts', 'final'])])()

    def text_body(self, ext: str) -> str:
        r = self.rng
        sent = lambda: " ".join(r.choices(self.words, k=r.randint(3, 11))).capitalize() + "."
        if ext in ("csv", "tsv"):
            sep, cols = ("," if ext == "csv" else "\t"), r.sample(self.words, r.randint(3, 6))
            rows = [sep.join(r.choice([str(r.randint(0, 999)), self.word(), f"{r.uniform(0, 100):.2f}", f"2026-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}"])
                             for _ in cols) for _ in range(r.randint(5, 200))]
            return sep.join(cols) + "\n" + "\n".join(rows) + "\n"
        if ext == "json":
            return json.dumps({self.word(): r.choice([r.randint(1, 9999), self.word(), True, [self.word(), self.word()]]) for _ in range(r.randint(2, 7))}, indent=2) + "\n"
        if ext in ("ini", "conf", "yaml"):
            eq = ": " if ext == "yaml" else "="
            return ("" if ext == "yaml" else f"[{self.word()}]\n") + "".join(f"{self.word()}{eq}{r.choice([self.word(), r.randint(0, 9000), 'true', 'false'])}\n" for _ in range(r.randint(3, 12)))
        if ext == "log":
            lvl = ["INFO", "INFO", "INFO", "WARN", "ERROR", "DEBUG", "CRITICAL"]
            t0, out = 1765000000 + r.randint(0, 900000), []
            fmt = r.randint(0, 2)
            for i in range(r.randint(20, 300)):
                t0 += r.randint(1, 900)
                ts = time.strftime(["%Y-%m-%d %H:%M:%S", "%b %d %H:%M:%S", "%Y-%m-%dT%H:%M:%SZ"][fmt], time.gmtime(t0))
                out.append(f"{ts} {r.choice(lvl)} {self.word()}: {' '.join(r.choices(self.words, k=r.randint(2, 6)))} id={r.randint(1, 9999)}\n")
            return "".join(out)
        if ext in ("py", "sh", "js", "c"):
            return _code(r, ext).replace("alpha", self.word())
        if ext in ("html", "xml"):
            return f"<html><body>\n<h1>{self.word()}</h1>\n" + "".join(f"<p>{sent()}</p>\n" for _ in range(r.randint(2, 9))) + "</body></html>\n"
        todo = "TODO " + sent() + "\n" if r.random() < 0.3 else ""
        return todo + "".join(sent() + "\n" for _ in range(r.randint(1, 70)))

    def add_file(self, folder: str, ext: str | None = None, stem: str | None = None) -> str:
        r = self.rng
        ext = ext or r.choice(EXT_TEXT if r.random() < 0.6 else EXT_BIN)
        if r.random() < 0.03:
            ext = ext.upper()
        if stem is None and ext.lower() in ("jpg", "png", "mp4") and r.random() < 0.4:   # camera and screenshot names
            stem = r.choice([f"IMG_{r.randint(1000, 9999)}", f"DSC{r.randint(10000, 99999)}", f"Screenshot 2026-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}",
                             f"VID_2025{r.randint(1, 12):02d}{r.randint(1, 28):02d}"])
        rel = f"{folder}/{stem or self.name()}.{ext}"
        body = self.text_body(ext.lower()) if ext.lower() in EXT_TEXT else (PNG if ext.lower() in ("png", "jpg", "gif") else b"") + os.urandom(r.randint(200, 20000))
        if ext.lower() == "zip":   # a file called .zip must really be one (own generator: the main sequence stays as it was)
            lr, buf = random.Random(f"{self.seed}/{rel}"), io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for _ in range(lr.randint(1, 5)):
                    zf.writestr(zipfile.ZipInfo(f"{lr.choice(self.words)}.{lr.choice(['txt', 'csv', 'md'])}", (2025, 1, 1, 0, 0, 0)),
                                "".join(" ".join(lr.choices(self.words, k=lr.randint(3, 9))) + "\n" for _ in range(lr.randint(2, 40))))
            body = buf.getvalue()
        self.w(rel, body, mode=r.choice([None] * 12 + [0o600, 0o444, 0o755]))
        return rel

    def add_archive(self, folder: str) -> str:
        r = self.rng
        kind = r.choice(["tar.gz", "tar.gz", "zip", "zip", "tgz", "tar", "tar.bz2", "tar.xz"])
        rel = f"{folder}/{self.name()}.{kind}"
        buf = io.BytesIO()
        members = [(f"{self.word()}/{self.word()}.{r.choice(['txt', 'csv', 'md', 'json'])}" if r.random() < 0.6 else f"{self.word()}.txt", self.text_body("txt").encode())
                   for _ in range(r.randint(1, 6))]
        if kind == "zip":
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for n, d in members:
                    zf.writestr(zipfile.ZipInfo(n, (2025, 1, 1, 0, 0, 0)), d)
        else:
            mode = {"tar.gz": "w:gz", "tgz": "w:gz", "tar": "w", "tar.bz2": "w:bz2", "tar.xz": "w:xz"}[kind]
            with tarfile.open(fileobj=buf, mode=mode) as tf:
                for n, d in members:
                    ti = tarfile.TarInfo(n); ti.size = len(d); ti.mtime = 1700000000
                    tf.addfile(ti, io.BytesIO(d))
        self.w(rel, buf.getvalue())
        return rel

    def build(self):
        r = self.rng
        kinds = ["docs", "dl"] + r.sample(["pics", "media", "code", "data", "logs", "misc", "misc", "misc"], r.randint(3, 6))
        tops, used = [], set()
        for k in kinds:
            n = r.choice([x for x in FOLDER_POOL[k] if x.lower() not in used] or [self.word()])
            used.add(n.lower())
            tops.append((k, n))
        if r.random() < 0.5:   # a folder named after nothing in particular
            tops.append(("misc", self.folder_name()))
        prefer = {"docs": ["txt", "md", "pdf", "docx", "odt", "tex", "xlsx"], "pics": ["jpg", "jpg", "png", "gif", "JPG"],
                  "media": ["mp3", "mp4", "wav", "mkv"], "data": ["csv", "csv", "json", "tsv", "xlsx"], "logs": ["log", "log", "log", "txt"],
                  "dl": ["pdf", "deb", "iso", "mp4", "zip", "jpg", "docx"]}
        files: list[str] = []
        for k, top in tops:
            (self.root / top).mkdir(parents=True, exist_ok=True)
            folders = [top]
            for _ in range(r.randint(0, 4)):     # subfolders, sometimes nested
                parent = r.choice(folders)
                if parent.count("/") < 3:
                    folders.append(f"{parent}/{self.folder_name()}")
            for f in folders:
                (self.root / f).mkdir(parents=True, exist_ok=True)
                for _ in range(r.randint(0 if f != top else 2, 7)):
                    ext = r.choice(prefer[k]) if k in prefer and r.random() < 0.75 else None
                    files.append(self.add_file(f, ext))
            if k in ("dl", "misc", "docs") and r.random() < 0.7:
                files.append(self.add_archive(r.choice(folders)))
            if k == "logs":
                for f in r.sample(files, min(2, len(files))):
                    if f.endswith(".log"):
                        self.w(f + ".1", self.text_body("log"), age_days=9)
            if k == "code":
                for _ in range(r.randint(1, 2)):
                    pr = f"{top}/{self.folder_name().replace(' ', '-')}"
                    exts = r.sample(["py", "sh", "js", "c"], 2)
                    for _ in range(r.randint(3, 8)):
                        self.add_file(pr + r.choice(["", "", "/src", "/lib", "/tests"]), r.choice(exts), self.word())
                    self.w(f"{pr}/README.md", f"# {pr.split('/')[-1]}\n\n" + self.text_body("txt"))
                    self.w(f"{pr}/.gitignore", "*.tmp\nbuild/\n")
                    self._git(pr)
        # the awkward cases
        tdirs = [t for _, t in tops]
        if r.random() < 0.8:
            self.w(f".{self.word()}rc", f"export {self.word().upper()}={self.word()}\nalias {self.word()[:3]}='ls -la'\n")
        if r.random() < 0.5:
            self.w(f".config/{self.word()}/{self.word()}.conf", self.text_body("conf"))
        for _ in range(r.randint(0, 3)):
            self.w(f"{r.choice(tdirs)}/{self.name()}.{r.choice(['tmp', 'bak', 'swp', 'old', 'orig'])}", "x\n", age_days=r.choice([1, 30, 300]))
        if r.random() < 0.7:
            (self.root / r.choice(tdirs) / self.folder_name()).mkdir(exist_ok=True)    # an empty folder
        if r.random() < 0.6:
            self.w(f"{r.choice(tdirs)}/{self.name()}.txt", "")                         # an empty file
        if files and r.random() < 0.6:                                                 # an exact duplicate
            src = r.choice(files)
            self.w(f"{r.choice(tdirs)}/{self.name()}.{src.rsplit('.', 1)[-1]}", (self.root / src).read_bytes())
        if files and r.random() < 0.5:
            try:
                os.symlink(r.choice(files), self.root / self.name().replace(" ", "-"))
            except OSError:
                pass
        for _ in range(r.randint(1, 4)):                                               # loose files in the home folder
            self.add_file(".", r.choice(["txt", "md", "pdf", "csv", "sh", "jpg"]))
        return self


V3_TRAIN = range(300, 340)
V3_TEST = range(340, 348)


class World3(World2):
    """A working folder (third generation): the files lie directly in the folder the terminal is in, as for a user who
    has gone into Downloads or a project. Several kinds of file occur exactly once, so that "the archive" or "the pdf"
    means one file and a look at the folder settles it; a few kinds occur two or three times."""

    KINDS = ["archive", "pdf", "csv", "log", "sh", "txt", "jpg", "md", "json", "py", "mp4", "docx", "deb", "iso", "png", "xlsx", "html", "mp3"]

    def build(self):
        r = self.rng
        once = (["archive"] if r.random() < 0.75 else []) + r.sample(["txt", "md", "log", "csv", "pdf", "sh"], 2)
        once += r.sample([k for k in self.KINDS if k not in once], r.randint(2, 5))
        many = r.sample([k for k in self.KINDS if k not in once], r.randint(0, 2))
        for k in once + [k for k in many for _ in range(r.randint(2, 3))]:
            if k == "archive":
                self.add_archive(".")
            else:
                self.add_file(".", k)
        for _ in range(r.randint(1, 3)):          # a few folders next to them
            f = self.folder_name()
            (self.root / f).mkdir(parents=True, exist_ok=True)
            for _ in range(r.randint(0, 4)):
                self.add_file(f)
        if r.random() < 0.3:
            self.w(f"{self.name()}.txt", "")      # an empty file
        if r.random() < 0.4:
            self.w(f".{self.word()}", "x\n")      # a hidden file
        return self


def build_world3(root: Path, i: int) -> World:
    root.mkdir(parents=True, exist_ok=False)
    return World3(root, 9000 + i, test=i in V3_TEST).build()


def is_test_world(i: int) -> bool:
    return i in TEST_WORLDS or i in V2_TEST or i in V3_TEST


def build_world(root: Path, seed: int) -> World:
    root.mkdir(parents=True, exist_ok=False)
    return World(root, seed).build()


def build_world2(root: Path, i: int) -> World:
    root.mkdir(parents=True, exist_ok=False)
    return World2(root, 5000 + i, test=i in V2_TEST).build()


def tree(root: Path, max_entries: int = 400) -> str:
    """Compact listing (relative paths, dirs end with /, sizes for files), .git internals skipped."""
    lines = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        rel = os.path.relpath(dirpath, root)
        if rel != ".":
            lines.append(rel + "/")
        for f in sorted(filenames):
            p = os.path.join(dirpath, f)
            size = os.lstat(p).st_size
            lines.append((f if rel == "." else f"{rel}/{f}") + f"  [{size}b]")
    return "\n".join(lines[:max_entries])


def world_dir(base: Path, i: int) -> Path:
    return base / f"w{i:02d}"


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "build2":
        base = Path(sys.argv[2])
        for i in list(V2_TRAIN) + list(V2_TEST):
            if not world_dir(base, i).exists():
                build_world2(world_dir(base, i), i)
        print(f"built {len(V2_TRAIN)} + {len(V2_TEST)} second-generation worlds in {base}")
    elif len(sys.argv) >= 3 and sys.argv[1] == "build3":
        base = Path(sys.argv[2])
        for i in list(V3_TRAIN) + list(V3_TEST):
            if not world_dir(base, i).exists():
                build_world3(world_dir(base, i), i)
        print(f"built {len(V3_TRAIN)} + {len(V3_TEST)} working-folder worlds in {base}")
    elif len(sys.argv) >= 3 and sys.argv[1] == "build":
        base = Path(sys.argv[2])
        n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else N_WORLDS
        for i in range(n):
            build_world(world_dir(base, i), seed=1000 + i)
        print(f"built {n} worlds in {base}")
    elif len(sys.argv) >= 3 and sys.argv[1] == "tree":
        print(tree(Path(sys.argv[2])))
    else:
        print(__doc__)
