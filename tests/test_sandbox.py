"""The sandbox must hide the user's files, block the network, and contain writes."""
import os
from pathlib import Path

from n2b.data import sandbox


def test_runs_and_captures():
    r = sandbox.run("echo hi; pwd")
    assert r.exit_code == 0 and r.stdout.split() == ["hi", "/home/user"]


def test_real_home_is_hidden():
    real = str(Path.home())
    r = sandbox.run(f"ls -A {real} 2>&1; ls -A /home")
    assert "No such file" in r.stdout
    assert r.stdout.strip().endswith("user")


def test_no_network():
    # /sys is the host's read-only view, so ask the network namespace itself via /proc
    r = sandbox.run("awk 'NR>2{print $1}' /proc/net/dev; "
                    "timeout 2 bash -c 'echo > /dev/tcp/1.1.1.1/53' 2>/dev/null; echo rc=$?")
    lines = r.stdout.split()
    assert lines[:-1] == ["lo:"], lines
    assert lines[-1] != "rc=0"


def test_host_is_read_only():
    marker = "/usr/n2b_should_not_exist"
    r = sandbox.run(f"touch {marker} 2>&1; touch /etc/x 2>&1; echo done")
    assert "Read-only file system" in r.stdout
    assert not os.path.exists(marker)


def test_fs_diff_and_destructive(tmp_path):
    (tmp_path / "a.txt").write_text("one\n")
    (tmp_path / "b.txt").write_text("two\n")
    r = sandbox.run("rm a.txt; echo x >> b.txt; mkdir d; touch d/new", fixture=tmp_path)
    assert r.fs_diff == {"added": ["d/", "d/new"], "removed": ["a.txt"], "changed": ["b.txt"]}
    assert r.destructive
    assert (tmp_path / "a.txt").exists(), "fixture itself must be untouched"
    assert not sandbox.run("ls; cat a.txt", fixture=tmp_path).destructive


def test_timeout_and_fork_limit():
    assert sandbox.run("sleep 30", timeout=1).timed_out
    r = sandbox.run(":(){ :|:& };:; sleep 1; echo survived", timeout=8)
    assert r.exit_code in (0, 124, 1, 2, 254)  # must return, not hang the host


def test_syntax_check():
    assert sandbox.syntax_ok("ls -la | wc -l")
    assert not sandbox.syntax_ok("ls | | wc")


def test_runaway_tree_does_not_crash_or_leak():
    import glob, os
    tag = f"runaway{os.getpid()}"   # own name, so sandboxes of other running jobs do not confuse the leak check
    r = sandbox.run(f"d=.; for i in $(seq 1 600); do d=$d/{tag}$i; done; mkdir -p $d; echo made", timeout=10)
    assert "made" in r.stdout and any(v == "too-deep" for v in r.fs_after.values())
    assert not glob.glob(f"/dev/shm/n2b-sbx-*/{tag}1") and not glob.glob(f"/dev/shm/n2b-sbx-*/*/{tag}1")


def test_git_operations_the_homes_cannot_perform_are_checked_by_location():
    from n2b.data import verify
    ok = verify.verify("cd projects/game-jam && git push origin main", 3)
    assert ok["ok"] and ok["tier"] == "syntax" and ok["grounded"] and ok["mutating"]
    assert verify.verify("git clone https://example.com/a/b.git", 3)["ok"]
    assert verify.verify("cd projects/game-jam && git stash list", 3)["mutating"] is False
    assert not verify.verify("git push", 3)["ok"]                          # the home folder is not a repository
    assert not verify.verify("git -C projects/nosuch pull", 3)["ok"]
    assert not verify.verify("git mv projects/game-jam/README.md projects/game-jam/x.md", 3)["ok"]   # not a trusted operation
    assert verify.verify("cd projects/game-jam && git status", 3)["tier"] == "exec"                    # runnable ones still run
