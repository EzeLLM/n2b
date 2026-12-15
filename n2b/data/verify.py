"""Decide whether a candidate command is kept, by really running it in its world.

verdict fields: ok, why, tier ("exec" | "syntax"), mutating, exit, stdout (truncated), diff, template
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path

from . import inventory as inv
from . import sandbox

FIXTURES = Path(__file__).resolve().parents[2] / "data/fixtures"

_BAD_CHARS = re.compile(r"[“”‘’…\t\n]")
_PLACEHOLDER = re.compile(r"path/to/|<[a-z_ ]+>|\{\{|your[_-]|/dev/sd[a-z]\b|example\.txt")
_STDERR_BAD = re.compile(r"command not found|No such file or directory|invalid option|unrecognized option|"
                         r"[Uu]sage:|Permission denied|not a git repository|Is a directory|cannot |syntax error|"
                         r"missing operand|unknown (option|primary|predicate)|ambiguous")
# may legitimately print nothing and change nothing
_SILENT_OK = {"cd", "export", "alias", "unalias", "unset", "source", "pushd", "popd", "sleep", "sync", "umask", "true"}
_EXIT1_OK = {"diff", "cmp"}
_GIT_NOISE = re.compile(r"(^|/)\.git/index$")
# syntax-tier heuristic: these verbs change the system
_MUTATING_RE = re.compile(
    r"\b(sudo|rm|mv|dd|kill|killall|pkill|shutdown|reboot|poweroff|useradd|userdel|usermod|adduser|deluser|groupadd|passwd|chown|chgrp|"
    r"chmod|mount(?=\s+[^|;&\s])|umount|crontab\s+-[er]|renice|tee|truncate|wget|scp|rsync)\b|>|"
    # words that change something only as the subcommand of a manager: `grep update notes.txt` is a search
    r"\b(apt|apt-get|dnf|yum|pacman|snap|pip|pip3|flatpak|dpkg|systemctl|service|npm|conda|make|python3?|docker|gem|cargo)\b[^|;&]*?"
    r"\b(install|remove|purge|upgrade|update|autoremove|uninstall|start|stop|restart|reload|enable|disable|mask|unmask|daemon-reload|"
    r"refresh|full-upgrade|dist-upgrade|clean|autoclean|poweroff|halt|suspend|hibernate|reboot|isolate|set-default)\b|"
    r"\bdpkg\s+-[a-zA-Z]*[irP]|\bpacman\s+-(S[yu]*|R[a-z]*|U[a-z]*)(?=\s)|"
    r"\bcurl\s+(\S+\s+)*-[a-zA-Z]*[oO]\b|\bgit\s+clone\b")
_PATH_TOKEN = re.compile(r"[^\s|;&>]*/[^\s|;&>]*")


class _MutatingWords:
    """Does a never-executed command look like it changes something? Words are looked for outside of paths:
    `cat /etc/passwd` reads a file whose name happens to be a command (found Sun 13 Dec: it was labelled as a change)."""

    @staticmethod
    def search(cmd: str):
        return _MUTATING_RE.search(_PATH_TOKEN.sub(" ", cmd))


_MUTATING_WORDS = _MutatingWords()
_FOLLOW = re.compile(r"(\btail\b[^|;&]*?)\s-[fF]\b")   # follows a file until interrupted: can only be checked without -f


# Git operations that the fixture homes cannot perform (no remotes, hardly any branches or tags, read-only global
# settings) or that are right even when they print nothing (`git tag` in a repository without tags). For these the
# place is still checked by execution: the git part is replaced by a test that we are inside a repository and the
# rest of the command line runs for real. The git arguments themselves are the teacher's (later read by the judge).
_GIT_TRUST = "push pull merge rebase switch checkout cherry-pick revert stash tag branch diff log remote"
_GIT_SEG = re.compile(r"\bgit((?: -C (?:'[^']*'|\"[^\"]*\"|[^\s|;&]+))?) (" + _GIT_TRUST.replace(" ", "|") + r")\b([^|;&]*)")
_GIT_NO_REPO = re.compile(r"\bgit (clone\b[^|;&]*(?:https?://|git@|ssh://)[^|;&]*|config --global\b[^|;&]*)")
_BRANCH_READ = re.compile(r"^(\s+(-a|-r|-v|-vv|-l|--all|--remotes|--list|--show-current|--merged|--no-merged|--sort=\S+|--format=\S+|--contains))*\s*$")


def _git_reads_only(sub: str, rest: str) -> bool:
    words = rest.split()
    if sub in ("diff", "log"):
        return True
    if sub == "stash":
        return bool(words) and words[0] in ("list", "show")
    if sub == "tag":
        return not words or words[0] in ("-l", "--list", "-n")
    if sub == "branch":
        return bool(_BRANCH_READ.match(rest))
    if sub == "remote":
        return not words or words[0] in ("-v", "show", "get-url")
    return False


_GIT_ANY = re.compile(r"\bgit ([a-z-]+)\b([^|;&]*)")
_GIT_READ_SUBS = set("status show blame shortlog describe reflog ls-files grep rev-parse fetch diff log whatchanged ls-remote help".split())


def git_changes(cmd: str) -> bool:
    """Does a git command line change anything (so that the harness should ask first)? Used where git cannot be run."""
    for m in _GIT_ANY.finditer(cmd):
        sub, rest = m.group(1), m.group(2)
        if sub in _GIT_READ_SUBS or (sub in ("stash", "tag", "branch", "remote") and _git_reads_only(sub, rest)):
            continue
        words = rest.split()
        writes = any(w in ("--unset", "--unset-all", "--add", "--replace-all", "--remove-section", "--rename-section", "-e", "--edit") for w in words)
        if sub == "config" and not writes and (any(w in ("--list", "-l", "--get", "--get-all") for w in words) or len([w for w in words if not w.startswith("-")]) == 1):
            continue
        return True
    return bool(re.search(r"(?<![0-9&])>(?!&)", cmd))


def git_stub(cmd: str) -> tuple[str, bool] | None:
    """(the command with its trusted git parts replaced by a repository check, whether those parts change anything);
    None if the command has no such part."""
    changes = False

    def seg(m):
        nonlocal changes
        changes |= not _git_reads_only(m.group(2), m.group(3))
        return f"git{m.group(1)} rev-parse --git-dir "

    def anywhere(m):
        nonlocal changes
        words = m.group(1).split()
        reads = words[0] == "config" and (any(w in ("--list", "-l", "--get", "--get-all") for w in words) or len(words) == 3)
        changes |= not reads
        return "true "

    stub = _GIT_SEG.sub(seg, _GIT_NO_REPO.sub(anywhere, cmd))
    return (stub, changes) if stub != cmd else None


def utilities(cmd: str) -> list[str]:
    return inv.first_tokens(cmd)


def template(cmd: str) -> str:
    """Command skeleton: utilities and option words kept, every other argument replaced by X."""
    try:
        toks = shlex.split(cmd, posix=True)
    except ValueError:
        toks = cmd.split()
    names, out, expect_cmd = set(inv.CORE) | set(inv.HELD_OUT), [], True
    for t in toks:
        if t in ("|", "&&", "||", ";", "&", ">", ">>", "<", "2>", "2>&1", "!", "(", ")", "{", "}", "\\;", "+"):
            out.append(t)
            expect_cmd = t in ("|", "&&", "||", ";", "&", "(", "{")
        elif expect_cmd and t in names:
            out.append(t)
            expect_cmd = t in ("sudo", "time", "nohup", "xargs", "timeout", "nice", "watch")
        elif t.startswith("-") and not re.fullmatch(r"-?\d+(\.\d+)?", t):
            out.append(re.sub(r"=.*", "=X", re.sub(r"\d+", "N", t)))
            expect_cmd = False
        elif t in names and out and out[-1] in ("xargs", "-exec", "-execdir", "sudo", "git"):
            out.append(t)
        elif t in inv.GIT_SUB and "git" in out and not any(o in inv.GIT_SUB for o in out[len(out) - out[::-1].index("git"):]):
            out.append(t)  # the git subcommand, also after options such as `-C dir`
        else:
            if not out or out[-1] != "X":
                out.append("X")
            expect_cmd = False
    return " ".join(out)


def structural(cmd: str, *, allow_held_out: bool = False, max_len: int = 200) -> str | None:
    """Return a rejection reason, or None if the command is structurally acceptable."""
    if not cmd or len(cmd) > max_len:
        return "length"
    if _BAD_CHARS.search(cmd) or not cmd.isascii():
        return "bad-chars"
    if _PLACEHOLDER.search(cmd):
        return "placeholder"
    names = utilities(cmd)
    allowed = set(inv.CORE) | (set(inv.HELD_OUT) if allow_held_out else set())
    if not names:
        return "no-utility"
    unknown = [n for n in names if n not in allowed]
    if unknown:
        return f"outside-inventory:{unknown[0]}"
    if not sandbox.syntax_ok(cmd):
        return "syntax"
    return None


def needs_syntax_tier(cmd: str) -> bool:
    names = utilities(cmd)
    return ("sudo" in cmd.split() or any(n in inv.NO_EXEC or not inv.available(n) for n in names))


def _real_diff(diff: dict) -> dict:
    changed = [p for p in diff["changed"] if not _GIT_NOISE.search(p)]
    return {"added": diff["added"], "removed": diff["removed"], "changed": changed}


def verify(cmd: str, world: int | None, *, allow_held_out: bool = False, timeout: float = 5.0) -> dict:
    cmd = cmd.strip()
    v = {"ok": False, "why": "", "tier": "exec", "mutating": False, "template": template(cmd)}
    why = structural(cmd, allow_held_out=allow_held_out)
    if why:
        v["why"] = why
        return v
    if world is None or needs_syntax_tier(cmd):
        v.update(ok=True, tier="syntax", mutating=bool(_MUTATING_WORDS.search(cmd)))
        return v
    r = sandbox.run(cmd, FIXTURES / f"w{world:02d}", timeout=timeout)
    diff = _real_diff(r.fs_diff)
    changed = any(diff.values())
    names = utilities(cmd)
    v.update(exit=r.exit_code, stdout=r.stdout[:1500], diff={k: x[:20] for k, x in diff.items()}, mutating=changed)
    if r.timed_out:
        v["why"] = "timeout"
    elif r.exit_code != 0 and not (r.exit_code == 1 and names[-1] in _EXIT1_OK):
        v["why"] = f"exit-{r.exit_code}"
    elif _STDERR_BAD.search(r.stderr):
        v["why"] = "stderr:" + r.stderr.strip().splitlines()[0][:80]
    elif not changed and not r.stdout.strip() and not all(n in _SILENT_OK for n in names):
        v["why"] = "no-effect"
    else:
        v["ok"] = True
    if v["why"] == "timeout" and _FOLLOW.search(cmd):
        r2 = sandbox.run(_FOLLOW.sub(r"\1", cmd), FIXTURES / f"w{world:02d}", timeout=timeout)
        if not r2.timed_out and r2.exit_code == 0 and not _STDERR_BAD.search(r2.stderr) and not any(_real_diff(r2.fs_diff).values()):
            v.update(ok=True, why="", tier="syntax", grounded=True, first_why="timeout", mutating=False)
    if not v["ok"] and (v["why"].startswith(("exit-", "stderr:")) or v["why"] == "no-effect"):
        stub = git_stub(cmd)
        if stub:
            r2 = sandbox.run(stub[0], FIXTURES / f"w{world:02d}", timeout=timeout)
            if not r2.timed_out and r2.exit_code == 0 and not _STDERR_BAD.search(r2.stderr):
                v.update(ok=True, why="", tier="syntax", grounded=True, first_why=v["why"],
                         mutating=stub[1] or any(_real_diff(r2.fs_diff).values()))
    return v


_MISSING = re.compile(r"(?:cannot (?:access|open|stat) )?['‘\"]?(/[^\s:'’\"]+)['’\"]?(?: for reading)?: No such file or directory")


def missing_system_file_only(cmd: str, world: int, timeout: float = 5.0) -> bool:
    """A command failed only because this machine lacks a system file it reads (/var/log/syslog on a host without
    rsyslog): every error line names an absolute path outside /home as missing. Such a command is fine on a machine
    that has the file, so it can be kept unexecuted."""
    r = sandbox.run(cmd, FIXTURES / f"w{world:02d}", timeout=timeout)
    lines = [l for l in r.stderr.strip().splitlines() if l.strip()]
    if r.timed_out or r.exit_code == 0 or not lines:
        return False
    for l in lines:
        m = _MISSING.search(l)
        if not m or m.group(1).startswith(("/home", "/root", "/tmp")):
            return False
    return True


def no_match_only(cmd: str, world: int, timeout: float = 5.0) -> bool:
    """The command is a search that ran cleanly and matched nothing (grep exits 1 without any message)."""
    names = utilities(cmd)
    if not names or names[-1] not in ("grep", "egrep", "fgrep", "zgrep"):
        return False
    r = sandbox.run(cmd, FIXTURES / f"w{world:02d}", timeout=timeout)
    return not r.timed_out and r.exit_code == 1 and not r.stderr.strip() and not r.stdout.strip()


if __name__ == "__main__":
    for c in ["ls -la Downloads", "find . -name '*.tmp' -delete", "grep -r TODO projects | wc -l", "cat nothing.txt",
              "git -C projects/* status --short", "sudo apt install htop", "tar -xzf Downloads/*.tar.gz -C /tmp",
              "mkdir blabla && cd blabla && git init", "find . -name '*.xyz'", "du -sh * | sort -h | tail -n 3"]:
        v = verify(c, 0)
        print(f"{c!r}\n   ok={v['ok']} {v['why']} tier={v['tier']} mut={v['mutating']} tpl={v['template']!r}")
