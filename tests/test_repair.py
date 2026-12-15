"""Path repair: cases shared with the Rust harness (harness/src/repair.rs)."""
from pathlib import Path

import pytest

from n2b.eval.repair import repair


@pytest.fixture
def home(tmp_path: Path) -> Path:
    for d in ("Downloads", "server-logs", "Destruct Undoes", "dev/digits", "docs"):
        (tmp_path / d).mkdir(parents=True)
    for f in ("Downloads/woodiest.old", "server-logs/anxiety-skimpy.log", "server-logs/pedagogy-2024.log", "ThievesPivoted.pdf",
              "report.txt", "docs/notes.txt", "Destruct Undoes/beat.c", "dev/digits/systems.c", "dev/bind_exposed.csv", "dev/tally.csv"):
        (tmp_path / f).write_text("x\n")
    return tmp_path


CASES = [
    # (request, command, expected)
    ("delete woodiest.old from my downloads", "rm downloads/woodiest.old", "rm Downloads/woodiest.old"),
    ("count ERROR in anxiety-skimpy.log in server-logs", "grep -c ERROR server-logs/angiety-skimpy.log", "grep -c ERROR server-logs/anxiety-skimpy.log"),
    ("combine the two logs into all.log", "cat server-logs/angiety-skimpy.log server-logs/pedagogy-2024.log > all.log",
     "cat server-logs/anxiety-skimpy.log server-logs/pedagogy-2024.log > all.log"),
    ("send ThievesPivoted.pdf to sam", "scp hievesPivoted.pdf sam@backup.local:~", "scp ThievesPivoted.pdf sam@backup.local:~"),
    ("what is in downloads", "ls -p downloads", "ls -p Downloads"),
    # names the user wants to create are left alone
    ("copy report.txt to report2.txt", "cp report.txt report2.txt", "cp report.txt report2.txt"),
    ("make a folder called downloads2", "mkdir downloads2", "mkdir downloads2"),
    ("save the listing as Report.txt", "ls > Report.txt", "ls > Report.txt"),
    ("make a folder docs/notes2.txt", "mkdir docs/notes2.txt", "mkdir docs/notes2.txt"),
    # search words are not paths
    ("find the word downloads in report.txt", "grep downloads report.txt", "grep downloads report.txt"),
    ("find files named Report.txt", "find . -name Report.txt", "find . -name Report.txt"),
    # the folder changes inside the line
    ("go to downloads and remove woodiest.old", "cd downloads && rm woodiest.old", "cd Downloads && rm woodiest.old"),
    ("where is neonates.pdf", "find . -path '*/.*' -prune -o -name ' neonates.pdf' -print", "find . -path '*/.*' -prune -o -name 'neonates.pdf' -print"),
    ("where is my file", "find . -name '*.pdf' -print", "find . -name '*.pdf' -print"),
    # the user's own word wins over a name that does not exist
    ("show the first 3 lines of bind_exposed.csv in dev", "head -n 3 dev/bind_inodeed.csv", "head -n 3 dev/bind_exposed.csv"),
    ("show bind_exposed.csv and tally.csv in dev", "cat dev/bind_exposed.csv dev/bind_rally.csv", "cat dev/bind_exposed.csv dev/tally.csv"),
    ("show notes.txt in docs", "cat dcos-old/notes.txt", "cat docs/notes.txt"),
    ("sort bind_exposed.csv in dev", "sort dev/bind_exposed.csv -o dev/sorted.csv", "sort dev/bind_exposed.csv -o dev/sorted.csv"),
    ("save the first line of bind_exposed.csv as first.csv", "head -n 1 dev/bind_exposed.csv | tee dev/first.csv", "head -n 1 dev/bind_exposed.csv | tee dev/first.csv"),
    ("clone the repo into docs", "git clone https://x.test/r.git docs/repo", "git clone https://x.test/r.git docs/repo"),
    ("run bash with HOME changed to dev/digits", "env HOME=dev/digits bash -c 'echo $HOME'", "env HOME=dev/digits bash -c 'echo $HOME'"),
    # a name with spaces, written without quotes
    ("show beat.c in the Destruct Undoes folder", "cat Destruct Undoes/beat.c", 'cat "Destruct Undoes/beat.c"'),
    ("what is in Destruct Undoes", "ls -l Destruct Undoes", 'ls -l "Destruct Undoes"'),
    ("show report.txt and notes.txt", "cat report.txt docs/notes.txt", "cat report.txt docs/notes.txt"),
    # nothing certain: unchanged
    ("show nothing.txt", "cat nothing.txt", "cat nothing.txt"),
    ("compare beat.c with systems.c", 'diff "Destruct Undoes/beat.c" dev/digits/sytems.c', 'diff "Destruct Undoes/beat.c" dev/digits/systems.c'),
]


@pytest.mark.parametrize("request_text,cmd,want", CASES)
def test_repair(home, request_text, cmd, want):
    assert repair(cmd, home, request_text) == want
