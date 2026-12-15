"""Path repair ("did you mean"): what the harness does to a command or probe before it runs.

A small model miscopies rare names (`angiety-skimpy.log` for `anxiety-skimpy.log`) and keeps the user's letter case
(`downloads/` when the folder is `Downloads/`). Both are visible on disk: a path part that does not exist, next to
exactly one existing name that differs only in case or by one or two characters. Such a part is replaced by the
existing name. Rules that keep this from touching names the user wants to create:
- the first part that cannot be resolved ends the walk (everything after it is left alone);
- a name is corrected by spelling only if the user did not write that spelling in the request;
- destinations are left alone: after > or >>, arguments of mkdir/touch, the last argument of cp/mv/ln/rsync/scp,
  the archive name of tar -c / zip;
- search patterns are left alone (first argument of grep/sed/awk, values of find -name).
Two more cases, both only when the path as written does not exist:
- the user's own word wins: `dev/bind_inodeed.csv` when the request says `bind_exposed.csv`, that file is in `dev`,
  it has the same extension and is the only such name not already used in the command. Never for a last part
  without an extension (that may be a new folder);
- a name with spaces written without quotes: `cat Destruct Undoes/beat.c` -> `cat "Destruct Undoes/beat.c"`,
  when neither word exists alone and the joined path does.
The Rust harness implements the same rules (harness/src/repair.rs); tests/test_repair.py holds shared cases.
"""
from __future__ import annotations

import os
import re
import shlex
from pathlib import Path

_PATH_UTILS = set("ls cd cat head tail less more rm rmdir cp mv du wc stat file tree unzip tar zip gzip gunzip chmod chown chgrp nano vim vi "
                  "code xdg-open open sort uniq md5sum sha256sum diff cmp touch mkdir ln rsync scp bash sh python python3 source".split())
_PATTERN_FIRST = {"grep", "egrep", "fgrep", "zgrep", "sed", "awk", "echo", "printf"}
_DEST_LAST = {"cp", "mv", "ln", "rsync", "scp"}
_CREATE = {"mkdir", "touch"}
_OPS = {"&&", "||", "|", ";", "&"}
_NAME_PAD = re.compile(r"""(-i?name\s+)(['"])(\s+[^'"]*|[^'"]*\s+)\2""")
_ASSIGN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_EXT = re.compile(r"\.[A-Za-z0-9]{1,5}$")


def _dist(a: str, b: str, cap: int = 2) -> int:
    """Edit distance (insert, delete, substitute, swap of neighbours), cut off above `cap`."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            if prev2 is not None and i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > cap:
            return cap + 1
        prev2, prev = prev, cur
    return prev[-1]


def _standalone(text: str, name: str) -> bool:
    return bool(re.search(r"(?<![A-Za-z0-9_.-])" + re.escape(name) + r"(?![A-Za-z0-9_-])", text))


def _ext(name: str) -> str:
    m = _EXT.search(name)
    return m.group(0).lower() if m else ""


def _fix_part(part: str, folder: Path, request: str, spelling_ok: bool, used: frozenset = frozenset(), last: bool = False) -> str | None:
    """The existing name in `folder` that `part` must mean, or None."""
    try:
        names = os.listdir(folder)
    except OSError:
        return None
    same = [n for n in names if n.lower() == part.lower()]
    if len(same) == 1:
        return same[0]
    if same or not spelling_ok:
        return None
    if _standalone(request, part):
        return None                                  # the user wrote exactly this: it is a name of their own
    if len(part) >= 6:
        near = [n for n in names if _dist(part.lower(), n.lower()) <= (1 if len(part) < 9 else 2)]
        if len(near) == 1:
            return near[0]
    if last and not _ext(part):
        return None
    said = [n for n in names if len(n) >= 4 and n not in used and _ext(n) == _ext(part) and _standalone(request, n)]
    return said[0] if len(said) == 1 else None


def _resolve(tok: str, root: Path, home: Path) -> Path:
    return home / tok[2:] if tok.startswith("~/") else home if tok == "~" else Path(tok) if tok.startswith("/") else root / tok


def _fix_path(tok: str, root: Path, home: Path, request: str, final_ok: bool, used: frozenset = frozenset()) -> list[tuple[str, str]]:
    """[(wrong part, right part)] for one path argument."""
    if any(c in tok for c in "*?[]{}$`"):
        return []
    parts = tok.split("/")
    if tok.startswith("/"):
        cur, parts = Path("/"), parts[1:]
    elif parts[0] == "~":
        cur, parts = home, parts[1:]
    else:
        cur = root
    out = []
    parts = [p for p in parts if p]
    for i, p in enumerate(parts):
        if p in (".", ".."):
            cur = (cur / p)
            continue
        if (cur / p).exists() or (cur / p).is_symlink():
            cur = cur / p
            continue
        last = i == len(parts) - 1
        if last and not final_ok:
            break
        fixed = _fix_part(p, cur, request, True, used, last)
        if fixed is None:
            break
        out.append((p, fixed))
        cur = cur / fixed
    return out


def repair(cmd: str, root: Path, request: str = "", home: Path | None = None) -> str:
    """`cmd` with misspelt or wrongly-cased existing path parts corrected; unchanged if nothing is certain."""
    try:
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        toks = list(lex)
    except ValueError:
        return cmd
    home = home or root
    fixes: list[tuple[str, str]] = []
    seg: list[str] = []          # tokens of the current simple command
    cwd = root
    used = frozenset(p for t in toks for p in t.split("/"))

    def flush():
        nonlocal cwd
        if not seg:
            return
        words = [w for w in seg if w not in ("sudo", "time", "nice", "nohup")]
        util = os.path.basename(words[0]) if words else ""
        args = [(n, w) for n, w in enumerate(words[1:]) if not w.startswith("-")]
        redirect_next = False
        find_value = False
        rest, n = words[1:], 0
        while n < len(rest):           # a name with spaces, written without quotes
            for k in (3, 2):
                ws = rest[n:n + k]
                joined = " ".join(ws)
                if (len(ws) == k and not any(w.startswith("-") or w in (">", ">>", "<", "2>", "&>") for w in ws) and joined in cmd
                        and not any(c in joined for c in "\"$`\\!*?'") and not any(os.path.lexists(_resolve(w, cwd, home)) for w in ws)
                        and os.path.lexists(_resolve(joined, cwd, home))):
                    fixes.append((joined, '"' + joined + '"'))
                    n += k - 1
                    break
            n += 1
        for n, w in enumerate(words[1:]):
            if w in (">", ">>", "<", "2>", "&>"):
                redirect_next = w != "<"
                continue
            if redirect_next:
                redirect_next = False
                continue
            if w.startswith("-"):
                find_value = util == "find" and w in ("-name", "-iname", "-path", "-regex", "-newer", "-user", "-group", "-type", "-size", "-mtime", "-exec")
                continue
            if find_value:
                find_value = False
                continue
            if _ASSIGN.match(w):       # HOME=code/tmp: a setting, not a path argument
                continue
            pos = [i for i, (m, _) in enumerate(args) if m == n]
            pos = pos[0] if pos else 0
            if util in _PATTERN_FIRST and pos == 0:
                continue
            pathy = "/" in w or bool(_EXT.search(w)) or util in _PATH_UTILS
            if not pathy:
                continue
            final_ok = not (util in _CREATE or (util in _DEST_LAST and pos == len(args) - 1 and len(args) > 1)
                            or (util == "zip" and pos == 0) or (util == "tar" and pos == 0 and any("c" in o for o in words[1:2])))
            fixes.extend(_fix_path(w, cwd, home, request, final_ok, used))
        if util == "cd" and args:      # later commands of the line are relative to the new folder
            target = args[0][1]
            for a, b in _fix_path(target, cwd, home, request, True, used):
                target = target.replace(a, b, 1)
            nxt = (home / target[2:]) if target.startswith("~/") else home if target == "~" else Path(target) if target.startswith("/") else cwd / target
            if nxt.is_dir():
                cwd = nxt
        seg.clear()

    for t in toks:
        if t in _OPS:
            flush()
        else:
            seg.append(t)
    flush()
    # a name copied with the space that stood in front of it: find . -name ' notes.txt'
    out = _NAME_PAD.sub(lambda m: m.group(1) + m.group(2) + m.group(3).strip() + m.group(2), cmd)
    for wrong, right in dict(fixes).items():
        if wrong != right:
            out = re.sub(r"(?<![A-Za-z0-9_.-])" + re.escape(wrong) + r"(?![A-Za-z0-9_-])", lambda m: right, out)
    return out
