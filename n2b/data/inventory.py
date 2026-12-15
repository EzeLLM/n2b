"""The command inventory (the ~200-command core) and the tldr-pages parser.

    python -m n2b.data.inventory            # coverage report: host availability, tldr pages
"""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

TLDR = Path(__file__).resolve().parents[2] / "data/raw/tldr/tldr-main/pages"

CORE = """
ls cd pwd mkdir rmdir rm cp mv touch ln find stat file tree du df basename dirname readlink mktemp
cat head tail less more wc
grep sed awk cut tr sort uniq diff tee xargs split seq printf echo
chmod chown chgrp umask id whoami groups sudo su passwd useradd userdel usermod groupadd
tar gzip gunzip zcat bzip2 bunzip2 xz zip unzip zstd
ps top kill killall pkill pgrep nice renice nohup time timeout watch sleep uptime free vmstat
lscpu lsblk lsusb lspci nproc lsof
uname hostname date cal who w last env printenv export alias unalias history which whereis type
man whatis apropos dmesg journalctl systemctl service shutdown reboot crontab
mount umount
ping curl wget ssh scp rsync ip ss dig nslookup host traceroute nc
apt apt-get dpkg dnf pacman snap pip
git
md5sum sha256sum base64 xxd od strings bc expr dd sync
nano vim tmux clear xdg-open jq python3 make
source read unset pushd popd exit
""".split()

# Desktop and admin tools that everyday requests need ("connect to the wifi", "what time zone am I in", "print this").
# Added Sun 13 Dec with the everyday-task wave; all have a tldr page and exist on the build machine.
DESKTOP = """nmcli timedatectl hostnamectl bluetoothctl rfkill lp lpstat lpr ssh-keygen ssh-copy-id htop poweroff adduser deluser
loginctl pip3 xrandr amixer fdisk bash upower gsettings lsb_release notify-send""".split()
CORE += DESKTOP

# Never appear in training pairs; their docs are bundled. Tests whether `man` lets the model
# use a command it has only read about.
HELD_OUT = "nl rev fold paste shuf column cmp truncate realpath factor numfmt base32 expand tac comm".split()

# Cannot be executed meaningfully in the offline, unprivileged sandbox: verified by syntax only.
NO_EXEC = set("""sudo su passwd useradd userdel usermod groupadd top less more watch nano vim tmux clear
xdg-open man shutdown reboot mount umount ping curl wget ssh scp ip ss dig nslookup host traceroute nc
apt apt-get dpkg dnf pacman snap pip systemctl service journalctl dmesg crontab dd read exit history
chown chgrp kill killall pkill renice lsusb lspci last who w""".split())

NO_EXEC |= set(DESKTOP)

SHELL_BUILTINS = set("cd pwd echo printf export alias unalias history type source read unset pushd popd exit umask time".split())


@dataclass
class Page:
    name: str
    summary: str
    examples: list[tuple[str, str]] = field(default_factory=list)  # (description, command template)

    def render(self, max_examples: int = 8) -> str:
        """Compact text form used as the `man` tool's observation and in teacher prompts."""
        lines = [f"{self.name}: {self.summary}"]
        lines += [f"{d}: {c}" for d, c in self.examples[:max_examples]]
        return "\n".join(lines)


_MNEMONIC = re.compile(r"\[([A-Za-z0-9])\]")          # [c]reate -> create
_OPT_CHOICE = re.compile(r"\{\{\[(-[^|\]]+)\|(--[^\]]+)\]\}\}")  # {{[-v|--verbose]}}


def clean_description(d: str) -> str:
    return _MNEMONIC.sub(r"\1", d).rstrip(":").strip()


def clean_command(c: str, prefer_long: bool = False) -> str:
    return _OPT_CHOICE.sub(lambda m: m.group(2 if prefer_long else 1), c)


def parse_page(path: Path) -> Page | None:
    name, summary, examples, desc = path.stem, [], [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.rstrip()
        if line.startswith("# "):
            name = line[2:].strip()
        elif line.startswith("> "):
            t = line[2:].strip()
            if not t.startswith(("More information", "See also", "Note:")):
                summary.append(t)
        elif line.startswith("- "):
            desc = clean_description(line[2:])
        elif line.startswith("`") and line.endswith("`") and desc is not None:
            examples.append((desc, clean_command(line[1:-1])))
            desc = None
    text = " ".join(summary)
    if "This command is an alias of" in text or not examples:
        return None
    return Page(name, text.replace("`", ""), examples)


@lru_cache(maxsize=1)
def all_pages() -> dict[str, Page]:
    """Every usable page from common + linux, keyed by page name (linux overrides common)."""
    pages: dict[str, Page] = {}
    for sub in ("common", "linux"):
        for p in sorted((TLDR / sub).glob("*.md")):
            page = parse_page(p)
            if page:
                pages[p.stem] = page
    return pages


def pages_for(cmd: str) -> list[Page]:
    """The page for a command plus its subcommand pages (git -> git-commit, git-log, ...)."""
    pages = all_pages()
    out = [pages[cmd]] if cmd in pages else []
    if cmd in ("git", "apt", "apt-get", "pip", "systemctl", "tmux", "ip", "docker"):
        out += [p for k, p in pages.items() if k.startswith(cmd + "-")]
    return out


def write_pages(path: Path, max_examples: int = 6) -> int:
    """The bundled docs for the harness `man` tool: one line per page, name<TAB>text, newlines as \\x1f."""
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for c in sorted(set(CORE) | set(HELD_OUT)):
            for page in pages_for(c):
                key = page.name.replace(" ", "-")
                f.write(key + "\t" + page.render(max_examples).replace("\t", " ").replace("\n", "\x1f") + "\n")
                n += 1
    return n


# Tools people ask for every day: answered directly. Every other core tool is used through its manual page.
EVERYDAY = set("""ls cd pwd mkdir rmdir rm cp mv touch cat head tail less wc grep find sort uniq cut tr sed awk echo printf
tee xargs diff tar gzip gunzip zip unzip chmod chown ln du df free ps kill pkill killall top date cal whoami hostname uname
uptime which file stat ping curl wget ssh scp rsync git apt apt-get sudo systemctl nano history env export alias tree
basename dirname seq sleep ip ss sha256sum md5sum shutdown reboot passwd id nproc clear exit pushd popd source jq bc
journalctl mount lsblk""".split())
# asked for all the time, so answered by heart as well (added with the head wave)
EVERYDAY |= set("htop python python3 pip pip3 code vim xdg-open who lscpu dpkg crontab snap".split())

EVERYDAY |= set(DESKTOP)

GIT_SUB = set("""init clone status add commit push pull log diff branch checkout switch merge stash remote
reset tag show restore rm mv fetch rebase config blame""".split())


def inventory() -> list[str]:
    return sorted(set(CORE))


def available(cmd: str) -> bool:
    return cmd in SHELL_BUILTINS or shutil.which(cmd) is not None


def split_segments(command: str) -> list[str]:
    """Split a command line at | ; & && || newlines and command substitutions, ignoring those inside quotes."""
    segs, cur, quote, i, n = [], [], None, 0, len(command)
    while i < n:
        c = command[i]
        if quote:
            cur.append(c)
            if c == "\\" and quote == '"' and i + 1 < n:
                cur.append(command[i + 1]); i += 1
            elif c == quote:
                quote = None
        elif c in "'\"":
            quote = c; cur.append(c)
        elif c == "\\" and i + 1 < n:
            cur.append(c); cur.append(command[i + 1]); i += 1
        elif c in "|;&\n`" or (c == "$" and i + 1 < n and command[i + 1] == "("):
            if c == "&" and cur and cur[-1] in "<>":     # redirections such as 2>&1, >&2
                cur.append(c)
            elif c == "&" and i + 1 < n and command[i + 1] == ">":
                cur.append(c)
            else:
                segs.append("".join(cur)); cur = []
                if c == "$":
                    i += 1
        else:
            cur.append(c)
        i += 1
    segs.append("".join(cur))
    return [x for x in (t.strip() for t in segs) if x]


def first_tokens(command: str) -> list[str]:
    """Utility names used in a command line (first word of each pipeline/list segment)."""
    names = []
    for seg in split_segments(command):
        toks = seg.split()
        while toks and (re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", toks[0]) or toks[0] in ("sudo", "time", "nohup", "!", "then", "do", "else", "{", "(")):
            toks = toks[1:]
        if toks:
            names.append(toks[0].lstrip("(").rstrip(")"))
    return names


if __name__ == "__main__":
    inv, pages = inventory(), all_pages()
    print(f"inventory: {len(inv)} core + {len(HELD_OUT)} held out; tldr pages parsed: {len(pages)}")
    print("missing on host:", [c for c in inv + HELD_OUT if not available(c)])
    print("no tldr page:", [c for c in inv + HELD_OUT if not pages_for(c)])
    n_ex = sum(len(p.examples) for c in inv for p in pages_for(c) if not (c == 'git' and p.name.split()[-1] not in GIT_SUB and p.name != 'git'))
    print("tldr examples within core:", n_ex)
    print(pages["tar"].render(4))
