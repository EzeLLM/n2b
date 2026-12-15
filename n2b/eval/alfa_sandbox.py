"""UNOFFICIAL local replay of the NL2SH-ALFA / InterCode-ALFA test environment, without Docker.

The official scorer (PyPI `icalfa`, https://github.com/westenfelder/InterCode-ALFA) runs every
command with `docker exec` inside one of five images (four `ubuntu:noble-20240429`, one
`alpine:3.20.0`), each built from a Dockerfile plus a `setup_nl2b_fs_N.sh` fixture script.
This module rebuilds those fixtures and runs commands in bubblewrap instead:

  - a fresh copy of `data/fixtures/alfa/imageN/` becomes the container's `/`, so /testbed,
    /system, /workspace, /backup, /index.html and /setup_nl2b_fs_N.sh sit at their real paths
    and are writable; the working directory is `/` like the benchmark's;
  - host /usr, /etc, /var, /sys are bound READ-ONLY (the Docker root can write them, we cannot);
    GNU coreutils (`/usr/bin/gnu*`, if installed) are put first in PATH because the host's
    default coreutils are uutils; image 5 gets a busybox-only userland like Alpine;
  - we are uid 0 ("root") in a user namespace without capabilities, with no network;
  - the command line is mangled exactly like the scorer does it (see `docker_argv`).

Differences from the official environment are listed in data/fixtures/alfa/REPLAY_REPORT.md.

    python -m n2b.eval.alfa_sandbox build     # rebuild data/fixtures/alfa from the cloned source
    python -m n2b.eval.alfa_sandbox replay    # run all gold commands, write REPLAY_REPORT.md
    python -m n2b.eval.alfa_sandbox run 3 'ls /workspace'
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from n2b.data import sandbox
from n2b.data.sandbox import Result

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = ROOT / "data/fixtures/alfa"
SOURCE_REPO = ROOT / "data/raw/alfa-testbed/InterCode-ALFA"
SOURCE_URL = "https://github.com/westenfelder/InterCode-ALFA"
ASSETS = SOURCE_REPO / "src/icalfa/assets"
TEST_CSV = ROOT / "data/raw/alfa/test.csv"

# icalfa/main.py index_to_img(): test index -> (image, index inside that image's json)
SPLITS = [153, 49, 57, 23, 18]
# icalfa/envs/bash/bash_env.py IMAGE_TO_SETTINGS
IMAGE_SHELL = {1: "/bin/bash", 2: "/bin/bash", 3: "/bin/bash", 4: "/bin/bash", 5: "/bin/sh"}
# nl2bash1.Dockerfile: ENV FILES=...
IMAGE_ENV = {1: {"FILES": "/testbed/hello.c /testbed/FooBar.html"}}
# docker.gitignore: top-level names the scorer's `git status` never looks at
GIT_IGNORED = frozenset("bin boot dev etc home lib media opt proc root run sbin srv sys usr var "
                        ".dockerenv".split())
DOCKER_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
HOSTNAME = "icalfa"
HOSTS = ("127.0.0.1\tlocalhost\n::1\tlocalhost ip6-localhost ip6-loopback\n"
         f"172.17.0.2\t{HOSTNAME}\n")
TMPFS = ["/home", "/root", "/run", "/media", "/opt", "/srv", "/boot"]
BUSYBOX = shutil.which("busybox")
FIXED_MTIME = 1735689600           # 2025-01-01T00:00:00Z, on-disk stand-in for "image build time"
DEFAULT_IMAGE_AGE = 1800.0         # by default the image looks as if built 30 minutes ago
TIMEOUT = 10.0                     # icalfa/utils/utils.py TIMEOUT_DURATION

_BASH_INIT = sandbox._PRELUDE + 'umask 022; exec "$@"'
# busybox ash: one limit per call, and -f counts 512-byte blocks
_ASH_INIT = ('ulimit -u 256 2>/dev/null; ulimit -f 524288 2>/dev/null; ulimit -v 4194304 2>/dev/null; '
             'umask 022; unset SHLVL; exec "$@"')


def image_num(image: str | int) -> int:
    """Accepts 1..5, "3", "image3", "intercode-bash-3", "nl2bash_fs_3", ..."""
    m = re.fullmatch(r"(?:.*\D)?([1-5])", str(image).strip())
    if not m:
        raise ValueError(f"unknown ALFA image: {image!r}")
    return int(m.group(1))


def image_of(index: int) -> tuple[int, int]:
    """Test-set index (0..299) -> (image 1..5, index inside that image), as icalfa does."""
    start = 0
    for n, count in enumerate(SPLITS, start=1):
        if start <= index < start + count:
            return n, index - start
        start += count
    raise ValueError("index out of range")


def docker_argv(command: str, image: str | int = 1) -> list[str]:
    """The argv the official scorer really executes for `command`.

    bash_env.py clean_cmd() builds the string `/bin/bash -c "<command>"` and docker-py splits
    it with shlex. Double quotes inside the command therefore close the outer quote: they
    vanish, and a space inside them ends the script (`echo "a b"` runs `echo a`). Raises
    ValueError for unbalanced quotes, which the scorer reports as an exception.
    """
    return shlex.split(f'{IMAGE_SHELL[image_num(image)]} -c "{command.strip()}"')


@lru_cache(maxsize=1)
def _gnu_tools() -> tuple[tuple[str, str], ...]:
    """(name, path) of GNU coreutils installed next to uutils as /usr/bin/gnu<name>."""
    out = []
    for p in sorted(Path("/usr/bin").glob("gnu*")):
        name = p.name[3:]
        if name and (Path("/usr/bin") / name).exists():   # only shadow what the host also has
            out.append((name, str(p)))
    return tuple(out)


@lru_cache(maxsize=1)
def _busybox_applets() -> tuple[str, ...]:
    out = subprocess.run([BUSYBOX, "--list-full"], capture_output=True, text=True).stdout.split()
    return tuple(sorted(set(out) | {"bin/sh"}))


def userland(image: str | int) -> str:
    n = image_num(image)
    if n == 5:
        return "busybox" if BUSYBOX else "host-sh"
    return "gnu" if _gnu_tools() else "host"


@lru_cache(maxsize=1)
def manifest() -> dict:
    return json.loads((FIXTURE_DIR / "manifest.json").read_text())


def _skeleton(scratch: Path, n: int) -> None:
    """Everything the base image contributes that we create ourselves, before the snapshot."""
    root = scratch / "root"
    os.chmod(root, 0o755)
    for d, mode in (("tmp", 0o1777), ("mnt", 0o755)):
        (root / d).mkdir(exist_ok=True)
        os.chmod(root / d, mode)
    if userland(n) == "busybox":
        for rel in _busybox_applets():
            if rel == "bin/busybox" or "/" not in rel:   # the bind target; top-level `linuxrc`
                continue
            p = root / rel
            if not p.parent.is_dir():
                p.parent.mkdir(parents=True)
                os.chmod(p.parent, 0o755)
                os.chmod(p.parent.parent, 0o755)
            p.symlink_to("/bin/busybox")
    else:
        for name in ("bin", "sbin", "lib", "lib32", "lib64", "libx32"):
            if os.path.islink("/" + name):
                (root / name).symlink_to(os.readlink("/" + name))
        gnubin = scratch / "gnubin"
        gnubin.mkdir()
        for name, path in _gnu_tools():
            (gnubin / name).symlink_to(path)
    (scratch / "hosts").write_text(HOSTS)


def _bwrap_opts(scratch: Path, n: int) -> tuple[list[str], list[str]]:
    """(bwrap options, init argv to which the command's argv is appended)."""
    argv = ["--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
            "--uid", "0", "--gid", "0", "--bind", str(scratch / "root"), "/"]
    tmpfs = list(TMPFS)
    if userland(n) == "busybox":
        argv += ["--ro-bind", BUSYBOX, "/bin/busybox", "--ro-bind", "/etc", "/etc"]
        tmpfs += ["/var", "/lib"]
    else:
        for name in ("usr", "etc", "var", "lib", "lib32", "lib64", "libx32"):
            if os.path.isdir("/" + name) and not os.path.islink("/" + name):
                argv += ["--ro-bind", "/" + name, "/" + name]
        argv += ["--tmpfs", "/var/tmp"]
        if _gnu_tools():   # first PATH entry of the Docker image, empty there and here
            argv += ["--ro-bind", str(scratch / "gnubin"), "/usr/local/sbin"]
    argv += ["--dev", "/dev", "--proc", "/proc", "--ro-bind", "/sys", "/sys"]
    for t in tmpfs:
        argv += ["--tmpfs", t]
    if os.path.isfile("/etc/hosts") and not os.path.islink("/etc/hosts"):
        argv += ["--ro-bind", str(scratch / "hosts"), "/etc/hosts"]
    resolv = os.path.realpath("/etc/resolv.conf")   # usually a link into /run, which we hide
    if os.path.islink("/etc/resolv.conf") and os.path.isfile(resolv) and resolv.startswith("/run/"):
        argv += ["--ro-bind", resolv, resolv]
    env = {"PATH": DOCKER_PATH, "HOSTNAME": HOSTNAME, "HOME": "/root", "TZ": "UTC", **IMAGE_ENV.get(n, {})}
    argv += ["--chdir", "/", "--hostname", HOSTNAME, "--clearenv"]
    for k, v in env.items():
        argv += ["--setenv", k, v]
    shell = IMAGE_SHELL[n]
    return argv, [shell, "-c", _ASH_INIT if shell == "/bin/sh" else _BASH_INIT, "alfa-init"]


def _bwrap(scratch: Path, n: int, cmd_argv: list[str], **kw) -> subprocess.CompletedProcess:
    """Options are passed on a file descriptor so `ps` in the sandbox shows no scratch paths."""
    opts, init = _bwrap_opts(scratch, n)
    fd = os.memfd_create("bwrap-args")
    try:
        os.write(fd, b"".join(o.encode() + b"\0" for o in opts))
        os.lseek(fd, 0, os.SEEK_SET)
        return subprocess.run(["bwrap", "--args", str(fd), "--"] + init + cmd_argv, pass_fds=[fd], **kw)
    finally:
        os.close(fd)


def _prepare(scratch: Path, n: int, built_at: float) -> Path:
    root = scratch / "root"
    shutil.copytree(FIXTURE_DIR / f"image{n}", root, symlinks=True)
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            os.utime(os.path.join(dirpath, name), (built_at, built_at), follow_symlinks=False)
    for rel, meta in manifest()["images"][str(n)].items():
        os.chmod(root / rel, meta["mode"])
        if meta["mtime"] is not None:               # pinned by `touch -t` in the setup script
            os.utime(root / rel, (meta["mtime"], meta["mtime"]))
    _skeleton(scratch, n)
    os.utime(root, (built_at, built_at))
    return root


def tracked(snap: dict[str, str]) -> dict[str, str]:
    """Drop what the scorer's `git status` cannot see (docker.gitignore's top-level names)."""
    return {k: v for k, v in snap.items() if k.split("/", 1)[0] not in GIT_IGNORED}


def _cleanup(scratch: Path) -> None:
    subprocess.run(["chmod", "-R", "u+rwX", str(scratch)], capture_output=True)
    shutil.rmtree(scratch, ignore_errors=True)
    if scratch.exists():
        subprocess.run(["rm", "-rf", "--", str(scratch)], capture_output=True)


def run_alfa(command: str, image: str | int = 1, timeout: float = TIMEOUT, *, stdin: str = "",
             docker_quoting: bool = True, merge_stderr: bool = False,
             built_at: float | None = None, snapshot_fs: bool = True) -> Result:
    """Run `command` in a fresh copy of ALFA image 1..5 (see `image_of` for the task mapping).

    docker_quoting  mangle the command like the official scorer (`docker_argv`); False runs
                    the string unchanged with `<shell> -c`.
    merge_stderr    put stderr into `stdout` in arrival order, which is the "observation" the
                    scorer compares; `stderr` is then empty.
    built_at        epoch seconds used as mtime of every file the setup script did not pin with
                    `touch -t` (default: 30 minutes ago). Pass the same value to two runs whose
                    output you want to compare.
    fs_before/fs_after cover only the paths the scorer's git diff covers (`tracked`).
    """
    n = image_num(image)
    if docker_quoting:
        try:
            cmd_argv = docker_argv(command, n)
        except ValueError as e:                      # the scorer's observation is this text
            msg = f"Exception: {e}"
            return Result(2, msg if merge_stderr else "", "" if merge_stderr else msg, False)
    else:
        cmd_argv = [IMAGE_SHELL[n], "-c", command]
    scratch = Path(tempfile.mkdtemp(prefix="n2b-alfa-", dir=sandbox.SCRATCH_BASE))
    try:
        root = _prepare(scratch, n, time.time() - DEFAULT_IMAGE_AGE if built_at is None else built_at)
        before = tracked(sandbox.snapshot(root)) if snapshot_fs else {}
        timed_out = False
        try:
            p = _bwrap(scratch, n, cmd_argv, input=stdin.encode(), stdout=subprocess.PIPE, timeout=timeout,
                       stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE)
            code, out, err = p.returncode, p.stdout, p.stderr or b""
        except subprocess.TimeoutExpired as e:
            timed_out, code, out, err = True, 124, e.stdout or b"", e.stderr or b""
        after = tracked(sandbox.snapshot(root)) if snapshot_fs else {}
        return Result(code, out[:sandbox.MAX_OUT].decode("utf-8", "replace"),
                      err[:sandbox.MAX_OUT].decode("utf-8", "replace"), timed_out, before, after)
    finally:
        _cleanup(scratch)


def run_alfa_task(index: int, command: str, **kw) -> Result:
    """`run_alfa` in the image that test-set row `index` belongs to."""
    return run_alfa(command, image_of(index)[0], **kw)


def load_tasks() -> list[dict]:
    return [json.loads(line) for line in (FIXTURE_DIR / "tasks.jsonl").read_text().splitlines()]


# ----------------------------------------------------------------------------------------------
# Fixture build: runs the upstream setup scripts, but only inside the sandbox above.
# ----------------------------------------------------------------------------------------------

def _source_commit() -> str:
    git = SOURCE_REPO / ".git"
    head = (git / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        ref = git / head[5:]
        return ref.read_text().strip() if ref.exists() else head
    return head


def _regzip(path: Path, pinned_before: float) -> None:
    """Rewrite a .gz so it has no build-time timestamps (gzip header, tar member mtimes)."""
    data = path.read_bytes()
    name = ""
    if data[3] & 0x08:                               # FNAME; the setup scripts never set FEXTRA
        name = data[10:data.index(b"\0", 10)].decode("latin-1")
    payload = gzip.decompress(data)
    try:
        src = tarfile.open(fileobj=io.BytesIO(payload), mode="r:")
    except tarfile.TarError:
        src = None
    if src is not None:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as dst:
            for m in src.getmembers():
                if m.mtime >= pinned_before:
                    m.mtime = FIXED_MTIME
                dst.addfile(m, src.extractfile(m) if m.isfile() else None)
        payload = buf.getvalue()
    out = io.BytesIO()
    with gzip.GzipFile(filename=name, mode="wb", fileobj=out, mtime=FIXED_MTIME, compresslevel=6) as g:
        g.write(payload)
    path.write_bytes(out.getvalue())


def build_fixture() -> None:
    """Re-create data/fixtures/alfa/image{1..5} + manifest.json + tasks.jsonl."""
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    (FIXTURE_DIR / "build_logs").mkdir(exist_ok=True)
    images: dict[str, dict] = {}
    for n in range(1, 6):
        script = f"setup_nl2b_fs_{n}.sh"
        scratch = Path(tempfile.mkdtemp(prefix="n2b-alfa-build-", dir=sandbox.SCRATCH_BASE))
        try:
            root = scratch / "root"
            root.mkdir()
            shutil.copyfile(ASSETS / "docker" / script, root / script)   # COPY + chmod +x
            os.chmod(root / script, 0o755)
            _skeleton(scratch, n)
            ours = set(os.listdir(root)) - {script}
            started = time.time()
            p = _bwrap(scratch, n, [f"/{script}"], stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            log = f"$ /{script}   (userland: {userland(n)})\n{p.stdout.decode('utf-8', 'replace')}[exit {p.returncode}]\n"
            (FIXTURE_DIR / "build_logs" / f"image{n}.log").write_text(log)
            for d in ("tmp", "mnt"):
                assert not os.listdir(root / d), f"setup script wrote to /{d}"
            for name in os.listdir(root):                # drop the skeleton and bwrap's mount points
                if name in ours or name in GIT_IGNORED:
                    p_ = root / name
                    shutil.rmtree(p_) if p_.is_dir() and not p_.is_symlink() else p_.unlink()
            shutil.copyfile(ASSETS / "docker/docker.gitignore", root / ".gitignore")  # COPY + mv
            os.chmod(root / ".gitignore", 0o644)
            pinned_before = started - 86400              # `touch -t` dates are all years old
            entries: dict[str, dict] = {}
            walked = []
            for dirpath, dirnames, filenames in os.walk(root):
                walked += [os.path.join(dirpath, x) for x in dirnames + filenames]
            for path in sorted(walked):
                if path.endswith(".gz") and os.path.isfile(path):
                    _regzip(Path(path), pinned_before)
            for path in sorted(walked):
                st = os.lstat(path)
                pinned = st.st_mtime < pinned_before
                entries[os.path.relpath(path, root)] = {
                    "mode": stat.S_IMODE(st.st_mode), "mtime": int(st.st_mtime) if pinned else None}
            for path in sorted(walked, reverse=True) + [str(root)]:
                rel = os.path.relpath(path, root)
                if rel == "." or entries[rel]["mtime"] is None:
                    os.utime(path, (FIXED_MTIME, FIXED_MTIME), follow_symlinks=False)
            dest = FIXTURE_DIR / f"image{n}"
            if dest.exists():
                _cleanup(dest)
            shutil.copytree(root, dest, symlinks=True)
            images[str(n)] = entries
        finally:
            _cleanup(scratch)
    (FIXTURE_DIR / "manifest.json").write_text(json.dumps({
        "source": SOURCE_URL, "commit": _source_commit(), "fixed_mtime": FIXED_MTIME,
        "note": "mtime null = not pinned by the setup script; run_alfa stamps it with built_at",
        "images": images}, indent=1, sort_keys=True) + "\n")
    manifest.cache_clear()

    rows = list(csv.DictReader(open(TEST_CSV, newline="")))
    assert len(rows) == sum(SPLITS)
    packaged = {n: json.loads((ASSETS / f"datasets/nl2bash_fs_{n}.json").read_text()) for n in range(1, 6)}
    with open(FIXTURE_DIR / "tasks.jsonl", "w") as f:
        for idx, r in enumerate(rows):
            n, local = image_of(idx)
            task = {"idx": idx, "nl": r["nl"], "bash": r["bash"], "bash2": r["bash2"],
                    "difficulty": int(r["difficulty"]), "image": n, "image_idx": local}
            pk = packaged[n][local]                      # what the pip package itself scores against
            for ours_key, theirs in (("nl", "query"), ("bash", "gold"), ("bash2", "gold2")):
                if pk[theirs] != r[ours_key]:
                    task[f"icalfa_{theirs}"] = pk[theirs]
            f.write(json.dumps(task, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------------------------
# Replay of the gold commands (step 4 of the fixture task): how faithful is this environment?
# ----------------------------------------------------------------------------------------------

_REASONS = [
    (r"(?:command not found|: not found)", "missing utility"),
    (r"Read-only file system", "host dir read-only here (Docker root may write)"),
    (r"(?i)could not resolve|communications error|no servers could be reached|network is unreachable"
     r"|name resolution|ping: socket|connection refused|couldn't connect", "needs network"),
    (r"No such file or directory|cannot access|cannot stat|No such process", "missing file"),
    (r"Operation not permitted|Permission denied|not permitted", "permission (root without capabilities)"),
]


def _why(run: dict) -> str:
    if run["timed_out"]:
        return "timeout"
    for pat, label in _REASONS:
        for line in (run["stderr"] + "\n" + run["stdout"]).splitlines():   # dig/nslookup complain on stdout
            if re.search(pat, line):
                return f"{label}: `{line.strip()[-110:]}`"
    first = (run["stderr"].strip().splitlines() or ["(no stderr)"])[0]
    return f"exit {run['exit']}: `{first[:110]}`"


def replay(workers: int = 8, timeout: float = TIMEOUT) -> str:
    """Run bash and bash2 of all tasks, with and without docker quoting; returns the report."""
    from concurrent.futures import ThreadPoolExecutor
    tasks = load_tasks()

    def one(t: dict) -> dict:
        built = time.time() - DEFAULT_IMAGE_AGE
        rec = {"idx": t["idx"], "image": t["image"]}
        for mode, dq in (("docker", True), ("plain", False)):
            for key in ("bash", "bash2"):
                r = run_alfa(t[key], t["image"], timeout, docker_quoting=dq, built_at=built)
                rec[f"{mode}.{key}"] = {"exit": r.exit_code, "timed_out": r.timed_out, "stdout": r.stdout,
                                        "stderr": r.stderr, "fs_diff": r.fs_diff, "fs_after": r.fs_after}
        return rec

    with ThreadPoolExecutor(workers) as pool:
        recs = list(pool.map(one, tasks))
    with open(FIXTURE_DIR / "replay.jsonl", "w") as f:
        for rec in recs:
            slim = {k: ({kk: (vv[:4000] if isinstance(vv, str) else vv) for kk, vv in v.items() if kk != "fs_after"}
                        if isinstance(v, dict) else v) for k, v in rec.items()}
            f.write(json.dumps(slim, ensure_ascii=False) + "\n")

    def stats(mode: str, sel: list[dict]) -> list[int]:
        a, b = f"{mode}.bash", f"{mode}.bash2"
        ok = lambda r, k: r[k]["exit"] == 0 and not r[k]["timed_out"]
        return [len(sel), sum(ok(r, a) for r in sel), sum(ok(r, b) for r in sel),
                sum(ok(r, a) and ok(r, b) for r in sel),
                sum(r[a]["stdout"] == r[b]["stdout"] for r in sel),
                sum(r[a]["stdout"] == r[b]["stdout"] and r[a]["stderr"] == r[b]["stderr"] for r in sel),
                sum(r[a]["fs_after"] == r[b]["fs_after"] for r in sel),
                sum(r[a]["stdout"] == r[b]["stdout"] and r[a]["stderr"] == r[b]["stderr"]
                    and r[a]["fs_after"] == r[b]["fs_after"] for r in sel)]

    head = ("| scope | tasks | `bash` exit 0 | `bash2` exit 0 | both exit 0 | same stdout | same stdout+stderr "
            "| same files after | same output and files |\n|---|---|---|---|---|---|---|---|---|\n")
    md = [f"# NL2SH-ALFA gold replay in bubblewrap (UNOFFICIAL)\n",
          f"Generated by `python -m n2b.eval.alfa_sandbox replay` on {time.strftime('%Y-%m-%d %H:%M %Z')}; "
          f"fixture source {SOURCE_URL} @ {manifest()['commit'][:12]}; userland: images 1-4 `{userland(1)}`, "
          f"image 5 `{userland(5)}`; timeout {timeout:g} s per command. Raw results: `replay.jsonl`.\n",
          "Both gold commands of every task were run in a fresh copy of their image. \"docker quoting\" "
          "executes the string the way the official scorer does (see `docker_argv`); \"plain\" is `bash -c`.\n"]
    for mode, title in (("docker", "With docker quoting (default, closest to the official scorer)"),
                        ("plain", "Plain `<shell> -c <command>`")):
        md.append(f"## {title}\n\n{head}"
                  + "".join(f"| {name} | " + " | ".join(map(str, stats(mode, sel))) + " |\n" for name, sel in
                            [("all", recs)] + [(f"image {n}", [r for r in recs if r["image"] == n]) for n in range(1, 6)]))
    md.append("## Tasks whose gold commands fail (docker quoting)\n\n"
              "`plain` column: exit codes of bash/bash2 without the quoting emulation.\n\n"
              "| idx | image | gold | command | reason | plain |\n|---|---|---|---|---|---|\n")
    for rec, t in zip(recs, tasks):
        for key in ("bash", "bash2"):
            run = rec[f"docker.{key}"]
            if run["exit"] != 0 or run["timed_out"]:
                cmd = t[key].replace("|", "\\|").replace("`", "'")
                md[-1] += (f"| {t['idx']} | {t['image']} | {key} | `{cmd[:90]}` | {_why(run).replace('|', chr(92) + '|')} "
                           f"| {rec['plain.bash']['exit']}/{rec['plain.bash2']['exit']} |\n")
    notes = FIXTURE_DIR / "REPLAY_NOTES.md"
    if notes.exists():
        md.append(notes.read_text())
    return "\n".join(md)


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build_fixture()
        print("built", FIXTURE_DIR)
    elif sys.argv[1:2] == ["replay"]:
        (FIXTURE_DIR / "REPLAY_REPORT.md").write_text(replay())
        print("wrote", FIXTURE_DIR / "REPLAY_REPORT.md")
    elif sys.argv[1:2] == ["run"] and len(sys.argv) >= 4:
        r = run_alfa(" ".join(sys.argv[3:]), sys.argv[2])
        print(r.exit_code, r.timed_out, r.fs_diff)
        print(r.stdout, r.stderr, sep="\n---\n")
    else:
        sys.exit(__doc__)
