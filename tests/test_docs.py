"""The manual lookup: basic behaviour, and Rust harness == Python on the same queries."""
import subprocess
from pathlib import Path

import pytest

from n2b.data import docs

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "harness/target/release/n2b"


def test_lookup_by_name_and_fallback():
    ix = docs.index()
    assert ix.lookup("tar", "make a gzipped archive of my photos").startswith("tar: ")
    assert "git commit" in ix.lookup("git commit", "save my work")
    assert "tac" in ix.lookup("", "print the lines of a file in reverse order")   # keyword fallback
    assert ix.lookup("", "zzzzqqqq") == "no entry"
    assert len(ix.lookup("ffmpeg", "x")) <= 600


@pytest.mark.skipif(not BIN.exists(), reason="harness not built")
def test_rust_matches_python(tmp_path):
    ix = docs.index()
    docs.write_bundle(tmp_path / "docs.tsv")
    reqs = ["extract the audio from holiday.mp4 as mp3", "show me who is logged in", "resize photo.png to half", "hey can u zip this",
            "convert report.pdf to text", "list block devices", "what is my ip", "commit everything with message fix"]
    pairs = [(ix.pages[k].name if n % 3 else "", reqs[n % len(reqs)]) for n, k in enumerate(ix.keys[::13])]
    pairs += [("GIT  Commit", "x"), ("nosuchtool zzz", "hello"), ("", "zzzz qqqq"), ("tar", "ünïcode İ test")]
    out = subprocess.run([str(BIN), "docs-check", str(tmp_path / "docs.tsv")], input="".join(f"{a}\t{q}\n" for a, q in pairs),
                         capture_output=True, text=True, check=True).stdout.split("\n")[:-1]
    assert len(out) == len(pairs)
    for (a, q), got in zip(pairs, out):
        assert got == ix.lookup(a, q).replace("\n", "\x1f"), (a, q)
