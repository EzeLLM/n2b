"""Run untrusted shell commands inside a throwaway bubblewrap sandbox.

Isolation model:
  - host / is mounted read-only (so the host's real binaries are used);
  - /home, /root, /tmp, /mnt, /media, /run, /var/tmp are replaced by empty tmpfs,
    so nothing of the user's is readable;
  - the fixture directory is copied to a scratch dir and bound read-write at
    /home/user, which is also $HOME and the working directory;
  - all namespaces are unshared (no network), capabilities dropped;
  - wall-clock timeout, plus ulimits on processes, file size and address space.

The scratch copy is what the caller inspects afterwards for the filesystem diff.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

SANDBOX_HOME = "/home/user"
HIDE = ["/home", "/root", "/tmp", "/mnt", "/media", "/run", "/var/tmp", "/srv", "/opt"]
MAX_OUT = 64_000  # bytes of stdout/stderr kept
SCRATCH_BASE = "/dev/shm" if os.path.isdir("/dev/shm") else None  # RAM-backed: fast, no SSD wear

# Applied inside the sandbox before the command: limits forks, file size, memory.
_PRELUDE = "ulimit -u 256 -f 262144 -v 4194304 2>/dev/null; "


@dataclass
class Result:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    fs_before: dict[str, str] = field(default_factory=dict)
    fs_after: dict[str, str] = field(default_factory=dict)

    @property
    def fs_diff(self) -> dict[str, list[str]]:
        b, a = self.fs_before, self.fs_after
        return {
            "added": sorted(k for k in a if k not in b),
            "removed": sorted(k for k in b if k not in a),
            "changed": sorted(k for k in a if k in b and a[k] != b[k]),
        }

    @property
    def destructive(self) -> bool:
        d = self.fs_diff
        return bool(d["removed"] or d["changed"])


MAX_DEPTH = 12       # deeper trees (a runaway `mkdir -p`) are recorded as one opaque entry
MAX_ENTRIES = 20000


def snapshot(root: Path) -> dict[str, str]:
    """Map of relative path -> content signature for every entry under root. Never raises on odd trees."""
    out: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=lambda e: None):
        rel_dir = os.path.relpath(dirpath, root)
        depth = 0 if rel_dir == "." else rel_dir.count(os.sep) + 1
        if depth >= MAX_DEPTH or len(out) > MAX_ENTRIES:
            out[os.path.normpath(rel_dir) + "/..."] = "too-deep"
            dirnames[:] = []
            continue
        for d in dirnames:
            p = os.path.join(dirpath, d)
            rel = os.path.normpath(os.path.join(rel_dir, d)) + "/"
            try:
                st = os.lstat(p)
                out[rel] = f"l:{os.readlink(p)}" if os.path.islink(p) else f"d:{st.st_mode & 0o7777:o}"
            except OSError:
                out[rel] = "unreadable"
        for f in filenames:
            p = os.path.join(dirpath, f)
            rel = os.path.normpath(os.path.join(rel_dir, f))
            try:
                st = os.lstat(p)
                if os.path.islink(p):
                    out[rel] = f"l:{os.readlink(p)}"
                elif not os.path.isfile(p):
                    out[rel] = "special"
                else:
                    h = hashlib.blake2b(digest_size=8)
                    with open(p, "rb") as fh:
                        h.update(fh.read(4_000_000))
                    out[rel] = f"f:{st.st_mode & 0o7777:o}:{st.st_size}:{h.hexdigest()}"
            except OSError:
                out[rel] = "unreadable"
    return out


def _bwrap_argv(scratch: Path, env: dict[str, str]) -> list[str]:
    argv = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
            "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    for h in HIDE:
        if os.path.isdir(h):
            argv += ["--tmpfs", h]
    argv += ["--bind", str(scratch), SANDBOX_HOME, "--chdir", SANDBOX_HOME,
             "--hostname", "box", "--clearenv"]
    for k, v in env.items():
        argv += ["--setenv", k, v]
    return argv


DEFAULT_ENV = {
    "HOME": SANDBOX_HOME, "USER": "user", "LOGNAME": "user", "SHELL": "/bin/bash",
    "PATH": "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
    "TERM": "dumb", "TZ": "UTC", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_PAGER": "cat", "PAGER": "cat",
    "GIT_AUTHOR_NAME": "user", "GIT_AUTHOR_EMAIL": "user@box", "GIT_COMMITTER_NAME": "user",
    "GIT_COMMITTER_EMAIL": "user@box",
}


def run(command: str, fixture: Path | None = None, *, timeout: float = 5.0, stdin: str = "",
        keep: bool = False, snapshot_fs: bool = True) -> Result:
    """Execute `command` with bash in a fresh sandbox seeded from `fixture`."""
    scratch = Path(tempfile.mkdtemp(prefix="n2b-sbx-", dir=SCRATCH_BASE))
    try:
        if fixture is not None:
            shutil.copytree(fixture, scratch, symlinks=True, dirs_exist_ok=True)
        before = snapshot(scratch) if snapshot_fs else {}
        argv = _bwrap_argv(scratch, DEFAULT_ENV) + ["/bin/bash", "-c", _PRELUDE + command]
        timed_out = False
        # Two guards against a command that never ends (Mon 14:51: `... | tee /dev/stderr | cat <(cat /dev/stderr ...)`
        # reads its own error pipe; an evaluation hung on it for 2.5 hours). `timeout` kills bwrap from outside, and
        # we kill the whole process group and stop waiting for pipes that grandchildren may still hold.
        argv = ["timeout", "--signal=KILL", str(int(timeout) + 3)] + argv
        p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            out, err = p.communicate(stdin.encode(), timeout=timeout)
            code = p.returncode
            if code == 137 or code == -9:
                timed_out, code = True, 124
        except subprocess.TimeoutExpired:
            timed_out, code = True, 124
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                out, err = p.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                out, err = b"", b""
                for f in (p.stdin, p.stdout, p.stderr):
                    try:
                        f.close()
                    except Exception:
                        pass
        after = snapshot(scratch) if snapshot_fs else {}
        return Result(code, out[:MAX_OUT].decode("utf-8", "replace"),
                      err[:MAX_OUT].decode("utf-8", "replace"), timed_out, before, after)
    finally:
        if not keep:
            # files created inside may be unreadable/unwritable; fix perms then remove
            subprocess.run(["chmod", "-R", "u+rwX", str(scratch)], capture_output=True)
            shutil.rmtree(scratch, ignore_errors=True)
            if scratch.exists():  # paths too long for Python: let rm walk them
                subprocess.run(["rm", "-rf", "--", str(scratch)], capture_output=True)


def syntax_ok(command: str) -> bool:
    """`bash -n` parse check (no execution)."""
    try:
        p = subprocess.run(["bash", "-n", "-c", command], capture_output=True, timeout=5)
    except subprocess.TimeoutExpired:
        return False
    return p.returncode == 0


if __name__ == "__main__":
    import sys
    r = run(" ".join(sys.argv[1:]) or "pwd; ls -la; id")
    print(r.exit_code, r.timed_out, r.fs_diff)
    print(r.stdout, r.stderr, sep="\n---\n")
