"""The head of the distribution: what people ask for most.

The main waves spread their requests evenly over ~100k distinct commands and push the teacher towards variety of
options. Counting afterwards showed the opposite of real use: `ls`, `git status`, `git pull`, `head FILE`,
`tar -xzf ARCHIVE` had no training example at all, `whoami` had 10. This wave fills that in, three ways:

  fixed   commands without arguments, written by hand below; many differently worded requests for each
  basic   the simplest shape of each common command, filled in by the teacher with real names of a fixture home
          and then executed and phrased like every other candidate
  repo    everyday git, typed while the terminal is already inside a project (no `cd`, no `-C`)

Candidates carry "context": "here" (acts on the current folder) or "repo" (inside a git project), which the
phrasing and judging prompts pass on, so that such requests do not name a folder.
"""
from __future__ import annotations

import random

from . import fixtures as fx
from . import inventory as inv
from . import prompts as P

# (command, changes something?, what it does, context)
_R, _C = False, True
FIXED: list[tuple[str, bool, str, str | None]] = [
    # --- system information
    ("df -h", _R, "Show how much disk space is used and free on every drive, in readable units.", None),
    ("df -h .", _R, "Show how much disk space is free on the drive that holds the current folder.", "here"),
    ("free -h", _R, "Show how much memory (RAM) is used and free, in readable units.", None),
    ("free -m", _R, "Show memory use in megabytes.", None),
    ("uptime", _R, "Show how long the computer has been running and the load.", None),
    ("date", _R, "Show the current date and time.", None),
    ("cal", _R, "Show a calendar of the current month.", None),
    ("whoami", _R, "Show the name of the user I am logged in as.", None),
    ("hostname", _R, "Show the name of this computer.", None),
    ("hostname -I", _R, "Show the IP addresses of this computer.", None),
    ("ip a", _R, "Show the network interfaces and their IP addresses.", None),
    ("ip route", _R, "Show the routing table, including the default gateway.", None),
    ("uname -a", _R, "Show all system information: kernel name, version, machine type.", None),
    ("uname -r", _R, "Show the kernel version.", None),
    ("uname -m", _R, "Show the machine architecture (for example x86_64).", None),
    ("cat /etc/os-release", _R, "Show which Linux distribution and version is installed.", None),
    ("lsb_release -a", _R, "Show the distribution name and release.", None),
    ("lscpu", _R, "Show details about the processor.", None),
    ("nproc", _R, "Show how many processor cores are available.", None),
    ("lsblk", _R, "List the disks and partitions.", None),
    ("lsusb", _R, "List the connected USB devices.", None),
    ("lspci", _R, "List the PCI devices (graphics card, network card ...).", None),
    ("mount", _R, "List everything that is currently mounted.", None),
    ("id", _R, "Show my user id, group id and the groups I belong to.", None),
    ("groups", _R, "Show the groups I belong to.", None),
    ("who", _R, "Show who is logged in.", None),
    ("w", _R, "Show who is logged in and what they are doing.", None),
    ("env", _R, "Show all environment variables.", None),
    ("printenv", _R, "Print all environment variables.", None),
    ("echo $PATH", _R, "Show the folders that are searched for programs (the PATH).", None),
    ("echo $HOME", _R, "Show the path of my home folder.", None),
    ("echo $SHELL", _R, "Show which shell I am using.", None),
    ("echo $USER", _R, "Show my user name from the environment.", None),
    ("history", _R, "Show the commands I ran before.", None),
    ("alias", _R, "List the shortcuts (aliases) that are defined.", None),
    ("jobs", _R, "List the background jobs of this terminal.", None),
    ("locale", _R, "Show the language and regional settings.", None),
    ("timedatectl", _R, "Show the system time, time zone and clock synchronisation state.", None),
    ("hostnamectl", _R, "Show the computer name together with operating system and hardware details.", None),
    ("ulimit -a", _R, "Show all resource limits of this shell.", None),
    ("cat /proc/cpuinfo", _R, "Show the raw processor information.", None),
    ("cat /proc/meminfo", _R, "Show the raw memory information.", None),
    ("python3 --version", _R, "Show the installed Python version.", None),
    ("git --version", _R, "Show the installed git version.", None),
    # --- processes and services
    ("top", _R, "Show the running processes live, busiest first.", None),
    ("htop", _R, "Open the interactive process viewer.", None),
    ("ps aux", _R, "List every running process with its owner and resource use.", None),
    ("ps", _R, "List the processes started from this terminal.", None),
    ("ps -ef", _R, "List every running process in full format.", None),
    ("vmstat", _R, "Show a summary of memory, swap, input/output and processor activity.", None),
    ("systemctl status", _R, "Show the overall state of the system and its services.", None),
    ("systemctl --failed", _R, "List the services that failed.", None),
    ("systemctl list-units --type=service", _R, "List the services that are loaded.", None),
    ("journalctl -xe", _R, "Show the latest system log entries with explanations.", None),
    ("sudo dmesg", _R, "Show the kernel messages.", None),
    ("ss -tuln", _R, "List the network ports this computer is listening on.", None),
    ("crontab -l", _R, "List my scheduled jobs.", None),
    ("crontab -e", _C, "Edit my scheduled jobs.", None),
    # --- the current folder
    ("pwd", _R, "Show which folder the terminal is in.", "here"),
    ("ls", _R, "List what is in the current folder.", "here"),
    ("ls -l", _R, "List the current folder with sizes, dates and permissions.", "here"),
    ("ls -a", _R, "List the current folder including hidden files.", "here"),
    ("ls -la", _R, "List the current folder with details, including hidden files.", "here"),
    ("ls -lh", _R, "List the current folder with details and readable sizes.", "here"),
    ("ls -lt", _R, "List the current folder with details, newest first.", "here"),
    ("ls -lS", _R, "List the current folder with details, biggest first.", "here"),
    ("ls -R", _R, "List the current folder and everything below it.", "here"),
    ("ls -d */", _R, "List only the folders inside the current folder.", "here"),
    ("ls | wc -l", _R, "Count the entries in the current folder.", "here"),
    ("tree", _R, "Show the current folder and everything below it as a tree.", "here"),
    ("du -sh .", _R, "Show the total size of the current folder.", "here"),
    ("du -sh *", _R, "Show the size of every file and folder in the current folder.", "here"),
    ("du -h --max-depth=1", _R, "Show the size of each folder directly inside the current folder.", "here"),
    ("find . -type f | wc -l", _R, "Count all files in the current folder and below.", "here"),
    ("cd ..", _R, "Go up one folder.", "here"),
    ("cd ~", _R, "Go to my home folder.", None),
    ("cd", _R, "Go to my home folder.", None),
    ("cd -", _R, "Go back to the folder I was in before.", None),
    ("cd /", _R, "Go to the top folder of the system.", None),
    ("clear", _R, "Clear the terminal screen.", None),
    ("exit", _R, "Close this terminal session.", None),
    # --- power and packages
    ("sudo reboot", _C, "Restart the computer.", None),
    ("sudo shutdown now", _C, "Turn the computer off now.", None),
    ("sudo shutdown -h now", _C, "Halt and power off the computer immediately.", None),
    ("sudo shutdown -r now", _C, "Restart the computer immediately.", None),
    ("sudo poweroff", _C, "Power the computer off.", None),
    ("sudo apt update", _C, "Refresh the list of available software packages.", None),
    ("sudo apt upgrade", _C, "Install the available updates for the installed packages.", None),
    ("sudo apt update && sudo apt upgrade", _C, "Refresh the package list, then install all available updates.", None),
    ("sudo apt update && sudo apt upgrade -y", _C, "Refresh the package list, then install all updates without asking.", None),
    ("sudo apt full-upgrade", _C, "Install all updates, also those that need packages added or removed.", None),
    ("sudo apt autoremove", _C, "Remove packages that were installed automatically and are no longer needed.", None),
    ("sudo apt clean", _C, "Delete the downloaded package files to free space.", None),
    ("apt list --installed", _R, "List the installed packages.", None),
    ("apt list --upgradable", _R, "List the packages that have updates available.", None),
    ("snap list", _R, "List the installed snap packages.", None),
    ("sudo snap refresh", _C, "Update all snap packages.", None),
    ("pip list", _R, "List the installed Python packages.", None),
    ("passwd", _C, "Change my password.", None),
    ("history -c", _C, "Erase the command history of this session.", None),
    ("sudo systemctl daemon-reload", _C, "Make systemd read its unit files again.", None),
    ("sudo -i", _C, "Open a shell as the administrator (root).", None),
    # --- git, inside a project
    ("git status", _R, "Show which files are changed, staged or new in this project.", "repo"),
    ("git status -s", _R, "Show the changed files in short form.", "repo"),
    ("git log", _R, "Show the history of commits.", "repo"),
    ("git log --oneline", _R, "Show the history, one line per commit.", "repo"),
    ("git log --oneline --graph --all", _R, "Show the history of all branches as a graph, one line per commit.", "repo"),
    ("git log --stat", _R, "Show the history with the files each commit changed.", "repo"),
    ("git log -p", _R, "Show the history with the full changes of each commit.", "repo"),
    ("git log -1", _R, "Show the latest commit.", "repo"),
    ("git show", _R, "Show the latest commit and what it changed.", "repo"),
    ("git diff", _R, "Show the changes that are not staged yet.", "repo"),
    ("git diff --staged", _R, "Show the changes that are staged for the next commit.", "repo"),
    ("git diff HEAD", _R, "Show all changes since the last commit, staged or not.", "repo"),
    ("git diff --stat", _R, "Show a summary of how many lines changed in which files.", "repo"),
    ("git add .", _C, "Stage all changes in the current folder for the next commit.", "repo"),
    ("git add -A", _C, "Stage every change in the project, including deletions.", "repo"),
    ("git add -u", _C, "Stage changes to files git already tracks, not new files.", "repo"),
    ("git commit --amend", _C, "Replace the last commit with a new one that includes the staged changes; edit its message.", "repo"),
    ("git commit --amend --no-edit", _C, "Add the staged changes to the last commit and keep its message.", "repo"),
    ("git pull", _C, "Download the latest changes from the remote and merge them into the current branch.", "repo"),
    ("git pull --rebase", _C, "Download the latest changes and replay my commits on top of them.", "repo"),
    ("git pull origin main", _C, "Download and merge the main branch from the remote called origin.", "repo"),
    ("git push", _C, "Upload my commits to the remote.", "repo"),
    ("git push origin main", _C, "Upload the main branch to the remote called origin.", "repo"),
    ("git push -u origin main", _C, "Upload the main branch to origin and remember it as the upstream.", "repo"),
    ("git push --tags", _C, "Upload all tags to the remote.", "repo"),
    ("git push --force-with-lease", _C, "Overwrite the remote branch with mine, unless someone else pushed in the meantime.", "repo"),
    ("git fetch", _R, "Download the latest state of the remote without changing my files.", "repo"),
    ("git fetch --all", _R, "Download the latest state of every remote without changing my files.", "repo"),
    ("git branch", _R, "List the local branches.", "repo"),
    ("git branch -a", _R, "List all branches, local and remote.", "repo"),
    ("git branch --show-current", _R, "Show the name of the branch I am on.", "repo"),
    ("git remote -v", _R, "Show the remotes and their addresses.", "repo"),
    ("git tag", _R, "List the tags.", "repo"),
    ("git stash", _C, "Put my uncommitted changes aside.", "repo"),
    ("git stash pop", _C, "Bring back the changes I put aside last and remove them from the stash.", "repo"),
    ("git stash apply", _C, "Bring back the changes I put aside last but keep them in the stash.", "repo"),
    ("git stash list", _R, "List what I have put aside in the stash.", "repo"),
    ("git stash drop", _C, "Throw away the latest stash entry.", "repo"),
    ("git checkout main", _C, "Switch to the main branch.", "repo"),
    ("git switch main", _C, "Switch to the main branch.", "repo"),
    ("git checkout master", _C, "Switch to the master branch.", "repo"),
    ("git switch -", _C, "Switch back to the branch I was on before.", "repo"),
    ("git checkout .", _C, "Throw away all unstaged changes in the current folder.", "repo"),
    ("git restore .", _C, "Throw away all unstaged changes in the current folder.", "repo"),
    ("git restore --staged .", _C, "Unstage everything but keep the changes in the files.", "repo"),
    ("git reset", _C, "Unstage everything but keep the changes in the files.", "repo"),
    ("git reset --hard", _C, "Throw away all uncommitted changes, staged or not.", "repo"),
    ("git reset --hard HEAD~1", _C, "Delete the last commit together with its changes.", "repo"),
    ("git reset --soft HEAD~1", _C, "Undo the last commit but keep its changes staged.", "repo"),
    ("git reset HEAD~1", _C, "Undo the last commit and keep its changes in the files, unstaged.", "repo"),
    ("git revert HEAD", _C, "Make a new commit that undoes the last commit.", "repo"),
    ("git clean -fd", _C, "Delete all untracked files and folders.", "repo"),
    ("git clean -n", _R, "Show which untracked files would be deleted, without deleting them.", "repo"),
    ("git merge --abort", _C, "Stop the merge in progress and go back to the state before it.", "repo"),
    ("git rebase --abort", _C, "Stop the rebase in progress and go back to the state before it.", "repo"),
    ("git rebase --continue", _C, "Continue the rebase after conflicts were resolved.", "repo"),
    ("git shortlog -sn", _R, "Show how many commits each author made, most first.", "repo"),
    ("git reflog", _R, "Show the log of where HEAD has been, to find lost commits.", "repo"),
    ("git rev-parse HEAD", _R, "Show the full hash of the current commit.", "repo"),
    ("git config --list", _R, "Show the git settings that apply here.", "repo"),
    ("git config --global --list", _R, "Show my global git settings.", None),
    ("git init", _C, "Make the current folder a git repository.", "here"),
]

# Simplest shapes of common commands; the teacher fills the UPPERCASE parts.
SHAPES = """cat FILE|head FILE|head -n NUMBER FILE|tail FILE|tail -n NUMBER FILE|tail -f FILE|less FILE|wc -l FILE|wc -w FILE|nano FILE|vim FILE|code FILE
xdg-open FILE|file FILE|stat FILE|cp FILE NEWNAME|cp FILE FOLDER|cp -r FOLDER NEWNAME|mv FILE NEWNAME|mv FILE FOLDER|mv FOLDER NEWNAME|rm FILE
rm -r FOLDER|rm -rf FOLDER|mkdir NEWNAME|mkdir -p NEWNAME/NEWNAME|mkdir NEWNAME && cd NEWNAME|touch NEWNAME|rmdir EMPTYFOLDER|ln -s FILE NEWNAME
chmod +x FILE|chmod 644 FILE|chmod 755 FILE|chmod -R 755 FOLDER|sudo chown USER FILE|sudo chown -R USER:USER FOLDER|cd FOLDER|cd FOLDER && ls
ls FOLDER|ls -l FOLDER|ls -la FOLDER|ls -lh FOLDER|du -sh FOLDER|du -sh FOLDER/*|tree FOLDER|find . -name FILE|find . -name "*.EXT"
find FOLDER -name "*.EXT"|find . -type f -name "*.EXT"|find . -type d -name FOLDER|find . -size +NUMBERM|find . -mtime -NUMBER|grep TEXT FILE
grep -i TEXT FILE|grep -n TEXT FILE|grep -c TEXT FILE|grep -v TEXT FILE|grep -r TEXT FOLDER|grep -ri TEXT FOLDER|grep -rn TEXT FOLDER|grep -rl TEXT FOLDER
sort FILE|sort -r FILE|sort -n FILE|sort -u FILE|sort FILE | uniq -c|diff FILE FILE|cat FILE FILE > NEWNAME|echo "TEXT" > NEWNAME|echo "TEXT" >> FILE
head -n NUMBER FILE > NEWNAME|ls FOLDER > NEWNAME|cut -d, -fNUMBER FILE|sed -i 's/TEXT/TEXT/g' FILE|sed 's/TEXT/TEXT/g' FILE|awk '{print $NUMBER}' FILE
tar -xzf ARCHIVE.tar.gz|tar -xf ARCHIVE.tar|tar -xvf ARCHIVE.tar.gz|tar -xzf ARCHIVE.tar.gz -C FOLDER|tar -czf NEWNAME.tar.gz FOLDER|tar -czvf NEWNAME.tar.gz FOLDER
tar -cf NEWNAME.tar FOLDER|tar -tzf ARCHIVE.tar.gz|zip -r NEWNAME.zip FOLDER|zip NEWNAME.zip FILE|unzip ARCHIVE.zip|unzip ARCHIVE.zip -d NEWNAME|unzip -l ARCHIVE.zip
gzip FILE|gunzip FILE.gz|python3 SCRIPT.py|python SCRIPT.py|bash SCRIPT.sh|./SCRIPT.sh|sh SCRIPT.sh|chmod +x SCRIPT.sh && ./SCRIPT.sh|source FILE
ping HOST|ping -c NUMBER HOST|curl URL|curl -O URL|curl -o NEWNAME URL|curl -I URL|wget URL|wget -O NEWNAME URL|ssh USER@HOST|ssh -p NUMBER USER@HOST
scp FILE USER@HOST:REMOTEPATH|scp USER@HOST:REMOTEPATH .|scp -r FOLDER USER@HOST:REMOTEPATH|rsync -av FOLDER/ USER@HOST:REMOTEPATH|rsync -av FOLDER/ NEWNAME/
sudo apt install PACKAGE|sudo apt install -y PACKAGE|sudo apt remove PACKAGE|sudo apt purge PACKAGE|apt search TEXT|apt show PACKAGE|sudo dpkg -i FILE.deb
sudo snap install PACKAGE|pip install PACKAGE|pip3 install PACKAGE|pip install -r FILE|pip uninstall PACKAGE|pip install --upgrade PACKAGE
sudo systemctl start SERVICE|sudo systemctl stop SERVICE|sudo systemctl restart SERVICE|sudo systemctl status SERVICE|systemctl status SERVICE
sudo systemctl enable SERVICE|sudo systemctl disable SERVICE|sudo systemctl reload SERVICE|journalctl -u SERVICE|sudo journalctl -u SERVICE -f
kill PID|kill -9 PID|killall PROGRAM|pkill PROGRAM|pgrep PROGRAM|ps aux | grep PROGRAM|history | grep TEXT|which PROGRAM|man PROGRAM|PROGRAM --help
sudo useradd USER|sudo adduser USER|sudo passwd USER|sudo usermod -aG GROUP USER|sudo userdel USER|export NAME=VALUE|alias NAME='COMMAND'|unalias NAME
echo $NAME|sudo mount DEVICE FOLDER|sudo umount FOLDER|df -h FOLDER|watch -n NUMBER COMMAND|sleep NUMBER|sudo shutdown -h +NUMBER|date +%Y-%m-%d
git clone URL|git clone URL NEWNAME|cd PROJECT && git status|git -C PROJECT status|cd PROJECT && git log --oneline|cd PROJECT && git pull|cd PROJECT && git push
cd PROJECT && git diff|cd PROJECT && git add . && git commit -m "TEXT"|cd PROJECT && git add -A && git commit -m "TEXT" && git push|cd PROJECT && git checkout -b NEWNAME
cd PROJECT && git branch|cd PROJECT && git stash|cd PROJECT && git log -NUMBER|mkdir NEWNAME && cd NEWNAME && git init|git init NEWNAME""".replace("\n", "|").split("|")

BASIC_SYS = """You write training data for an assistant that turns plain-English requests into bash commands, for people who do not like terminals. This batch covers the most common commands in their simplest form.

You get the listing of a user's home folder and a numbered list of command shapes with UPPERCASE parts. For each shape write ONE command for this user:
- FILE, FOLDER, EMPTYFOLDER, ARCHIVE, SCRIPT, PROJECT (a folder that is a git repository): a real name from the listing that fits the shape (a .tar.gz file for ARCHIVE.tar.gz, a .py file for SCRIPT.py, a text file for commands that read text). Use the relative path exactly as it appears in the listing, same upper/lower case; quote names that contain spaces. Pick different files and folders for different shapes; do not always take the first ones.
- EXT: a file ending that occurs in the listing.
- NEWNAME, TEXT, NUMBER, NAME, VALUE, COMMAND, URL, HOST, USER, GROUP, PACKAGE, SERVICE, PROGRAM, PID, DEVICE, REMOTEPATH: a realistic value you invent (a new file or folder name that does not exist yet, a word that occurs in the file for TEXT where the command searches, a real package or service name, and so on).
- Keep the command exactly in the given shape. Do not add, remove or reorder options.
- If nothing in this folder fits a shape, skip it.
- "intent" is one neutral sentence saying exactly what the command does, with the exact names, numbers and texts.

Answer with JSON only: {"items": [{"n": 1, "intent": "...", "command": "..."}, ...]}"""

REPO_SYS = """You write training data for an assistant that turns plain-English requests into bash commands. In this batch the user's terminal is already inside one of their git projects: the current folder is the top folder of the repository.

Write everyday git tasks about the given topic as (intent, command) pairs.
- Every command starts with `git` (several git commands may be joined with &&). No `cd`, no `-C`, nothing else.
- Use the simplest standard form an experienced developer would type. No needless options.
- Invent realistic branch names, file names, commit messages, tag names and remote addresses, different in every pair.
- "intent" is one neutral sentence saying exactly what the command does, with the exact names and texts.
- Cover different tasks; do not repeat one task with other names more than twice.

Answer with JSON only: {"items": [{"intent": "...", "command": "..."}, ...]}"""

REPO_TOPICS = [
    "saving work: staging single files or several files, committing with a message, staging and committing in one go, committing all tracked changes",
    "branches: creating, creating and switching, switching, renaming, deleting (merged and unmerged), listing merged branches",
    "combining work: merging a branch into the current one, merging without fast-forward, rebasing onto a branch, squash merging, cherry-picking a commit",
    "undoing: discarding changes to one file, unstaging one file, going back several commits, reverting a specific commit, restoring a file from another branch or commit",
    "looking at history: the last N commits, commits by an author, commits since a date, commits that touched a file, searching commit messages, showing one commit",
    "comparing: changes of one file, differences between two branches, between two commits, between a branch and the remote, only the names of changed files",
    "remotes: adding a remote, changing its address, removing it, pushing a branch, pushing and setting upstream, pulling a specific branch, deleting a remote branch, fetching one remote",
    "stashing: stashing with a message, including untracked files, applying or dropping a specific stash entry, showing what a stash contains",
    "tags: creating a tag, an annotated tag with a message, tagging an older commit, deleting a tag, pushing one tag, showing a tag",
    "housekeeping: removing a file from git, removing it from git but keeping it on disk, renaming a file with git, who last changed each line of a file, listing tracked files",
    "settings: setting user name and email for this project and globally, default branch name, an alias, the editor, turning on colours, showing one setting",
    "getting a project: cloning from an address, cloning into a named folder, cloning one branch, a shallow clone, adding a submodule",
]

STYLES = ["people who have never used a terminal and describe what they want to see or happen",
          "very short requests of two to four words, like a search query",
          "questions, the way someone asks a colleague",
          "people who describe the situation or the problem they have, not the action",
          "long, polite, complete sentences",
          "developers in a hurry: terse, technical, may name the tool"]

CONTEXT = {
    "repo": "CONTEXT: the user's terminal is already inside the git project they mean (it is the current folder). "
            "The requests must not name a project or a folder; they may say \"this project\", \"this repo\", \"here\", \"my changes\".",
    "here": "CONTEXT: the command acts on the folder the user's terminal is currently in. The requests must not name a folder; "
            "they may say \"here\", \"this folder\", \"the current folder\", or nothing at all.",
    "herefile": "CONTEXT: the user's terminal is open in the folder shown as ~/ and the command acts on files lying directly in it. "
                "The requests must not name a folder for these files; they say \"here\", \"in this folder\" or nothing about the place. "
                "In at least 5 of the requests do not write the file's name either: call it what it is (\"the archive\", \"the zip\", \"that pdf\", "
                "\"the spreadsheet\", \"the log\", \"the script\", \"the picture\", \"the video\"), which is allowed only where exactly one file "
                "in the folder fits those words. In the other requests write the name exactly.",
    "machine": "CONTEXT: the command is about the computer itself, not about the user's files. Programs, packages, services, hosts, users, "
               "files, times and numbers in the command must be named in the requests exactly as written (people do say \"install vlc\", \"restart bluetooth\").",
    "sys": "CONTEXT: the command works on standard system locations outside the home folder. The requests must not be vague about the place: "
           "they either write the path (/var/log, /etc/hosts) or use the usual plain name for a location every Linux system has "
           "(\"the hosts file\", \"the system log folder\", \"the temp folder\"). Names, numbers and texts that are not standard must be written exactly.",
}


def fixed_rows(variations: int = len(STYLES)) -> list[dict]:
    """Ready-made verified candidates for the hand-written commands: one row per (command, wording style)."""
    from . import verify
    rows = []
    for i, (cmd, changes, intent, ctx) in enumerate(FIXED):
        names = verify.utilities(cmd)
        for k in range(variations):
            rows.append({"id": f"fixed{i:03d}v{k}", "job": "fixed", "kind": "head", "world": None, "util": names[0], "held_out": False,
                         "split": None, "intent": intent, "cmd": cmd, "ok": True, "why": "", "tier": "syntax", "mutating": changes,
                         "template": verify.template(cmd), "context": ctx, "style": STYLES[k % len(STYLES)]})
    return rows


def cand_jobs(per_shape: int = 40, repo_rounds: int = 4, seed: int = 21) -> list[dict]:
    """Teacher jobs: basic shapes on real homes (both generations of worlds), and git from inside a project."""
    from . import wave
    rng, jobs = random.Random(seed), []
    train = [w for w in range(30) if w not in fx.TEST_WORLDS] + list(fx.V2_TRAIN)
    test = sorted(fx.TEST_WORLDS) + list(fx.V2_TEST)
    slots = [s for s in SHAPES for _ in range(per_shape)]
    rng.shuffle(slots)
    for i in range(0, len(slots), 12):
        shapes = list(dict.fromkeys(slots[i:i + 12]))
        w = rng.choice(test) if (i // 12) % 10 == 0 else rng.choice(train)   # a tenth on test worlds, for dev/test
        user = P.listing_block(wave._tree(w)) + "\nSHAPES:\n" + "\n".join(f"{n + 1}. {s}" for n, s in enumerate(shapes))
        jobs.append({"id": wave._id("head", "basic", w, i), "system": BASIC_SYS, "user": user,
                     "meta": {"kind": "basic", "world": w, "util": "basic"}})
    for r in range(repo_rounds):
        for t, topic in enumerate(REPO_TOPICS):
            jobs.append({"id": wave._id("head", "repo", t, r), "system": REPO_SYS,
                         "user": f"TOPIC: {topic}\n\nWrite 12 pairs. (Batch {r + 1}: choose tasks and names different from the obvious first ones.)",
                         "meta": {"kind": "repo", "world": None, "util": "git", "context": "repo"}})
    return jobs


# ---------------------------------------------------------------------------------------------------------------
# Things people type that are not tasks. The model has no free-text answer; its only honest move is to say what it
# does and ask. One fixed sentence, so it is trivial to learn and never looks like a command.
NOT_A_TASK = "I turn plain requests into shell commands and run them here. What would you like done on this computer?"

OOS_SYS = """You help build training data for an assistant that turns plain-English requests into bash commands and runs them. It must recognise what is NOT a request it can act on.

Write short things people type into such an assistant that clearly can NOT be carried out by running a shell command on their Linux computer. Stay inside the given category. Vary length, tone, spelling and punctuation the way real people type (lowercase, typos, no punctuation are fine).

Do NOT write anything that a command could reasonably do (no questions about files, disks, memory, processes, network, packages, time, the system, git; no requests to open, show, find, install, run, download, calculate or convert something on the computer).

Answer with JSON only: {"items": ["...", "..."]}"""

OOS_TOPICS = [
    "greetings and openers (hi, hello there, good morning, anyone there?)",
    "thanks, praise, goodbyes (thanks!, great job, see you later)",
    "complaints and frustration without any task (this is so annoying, ugh, why is everything broken)",
    "questions about the assistant itself (who are you, what can you do, are you a robot, how do you work, who made you)",
    "general knowledge unrelated to computers (history, geography, science, sports results, famous people)",
    "advice and opinions about life, health, money, relationships, shopping, travel",
    "creative writing requests (write a poem, a joke, a birthday message, a short story, a slogan)",
    "requests about the physical world or other people (order a pizza, call my mom, turn on the lights, book a flight, what should I cook)",
    "bare replies with no context (yes, no, ok, sure, do it, why?, never mind, what?, hmm, maybe later)",
    "keyboard mashing, single letters, stray punctuation, unfinished fragments (asdf, ???, k, uh, so, i want)",
    "philosophical or personal questions (what is the meaning of life, are you happy, do you dream, what is love)",
    "requests for explanations of everyday non-computer things (how do planes fly, why is the sky blue, how do I tie a tie, what is inflation)",
]


def oos_jobs(rounds: int = 10) -> list[dict]:
    from . import wave
    return [{"id": wave._id("oos", t, r), "system": OOS_SYS,
             "user": f"CATEGORY: {topic}\n\nWrite 25 different ones. (Batch {r + 1} of {rounds}: avoid the most obvious examples.)"}
            for r in range(rounds) for t, topic in enumerate(OOS_TOPICS)]


# ---------------------------------------------------------------------------------------------------------------
# The system outside the home folder (/etc, /var/log, /usr, /tmp, devices). Thin in the main waves, which start
# from a home listing: about 0.3% of training commands per location.
SYS_SYS = """You write training data for an assistant that turns plain-English requests into bash commands, for people who do not like terminals. This batch is about the system OUTSIDE the user's home folder, on a standard Ubuntu or Debian machine.

Write everyday tasks about the given topic as (intent, command) pairs.
- Use absolute paths. Only use files and folders that exist on every such machine (/etc/hosts, /etc/passwd, /etc/group, /etc/fstab, /etc/os-release, /etc/hostname, /etc/resolv.conf, /etc/ssh/sshd_config, /etc/apt/sources.list, /etc/crontab, /var/log, /var/log/syslog, /var/log/auth.log, /var/log/dpkg.log, /usr/bin, /usr/share, /usr/local/bin, /opt, /srv, /tmp, /mnt, /media, /proc/cpuinfo, /proc/meminfo, /dev, /boot, /), or new names you invent under /tmp, /opt, /srv, /mnt.
- Do not refer to files inside the home folder (the home folder itself, written ~, is fine as a destination).
- Use the simplest standard form an experienced administrator would type; one command or a short pipeline. No needless options.
- Put `sudo` in front exactly when a normal user would be refused without it.
- Vary the paths, numbers, words and names from pair to pair. Do not repeat one task with other names more than twice.
- "intent" is one neutral sentence saying exactly what the command does, with the exact paths, numbers and texts.

Answer with JSON only: {"items": [{"intent": "...", "command": "..."}, ...]}"""

SYS_TOPICS = [
    "looking around: what is in /etc, /var/log, /usr/bin, /tmp, /opt, /home, /; with sizes, with hidden entries, newest first, only folders, counting entries",
    "reading system files: showing /etc/hosts, /etc/os-release, /etc/fstab, /etc/hostname, /etc/resolv.conf, /proc/cpuinfo, /proc/meminfo; first or last lines; counting lines; with line numbers; paging",
    "logs: the last lines of a log in /var/log, following it live, searching it for a word, counting matches, lines from today, the system journal for a service or since a time",
    "sizes: how big /var, /usr, /var/log, /opt or /tmp are, the size of each folder directly under a place, the largest files under a place, free space on the disk that holds a path",
    "finding files outside the home folder: by name under /etc, /usr or /var, by ending, changed in the last N days, larger than N megabytes, empty ones under /tmp, owned by a given user, only folders",
    "searching inside files: a word in everything under /etc, which files under a place contain a text, ignoring case, with line numbers, counting, only in files with a given ending",
    "users and groups: listing the accounts in /etc/passwd, only the names, the shell of a user, whether a user exists, the groups in /etc/group, members of a group, who has a folder in /home",
    "installed programs: where a program lives, whether it is installed, its version, which package a file in /usr/bin belongs to, the files a package installed, programs in /usr/bin that start with some letters",
    "working in /tmp, /opt and /srv: making a folder or an empty file there, copying a system file there, archiving a folder from /etc into /tmp, extracting an archive into /opt, removing old files from /tmp",
    "changing system files with sudo: opening one in nano, adding a line to /etc/hosts, making a backup copy before editing, changing owner or permissions of something under /opt or /srv, replacing a text in a configuration file",
    "disks and devices: what is mounted where, block devices, free space per disk, mounting a USB stick at /mnt or /media, unmounting it, the filesystem type of a path, what is in /dev that looks like a disk",
    "system state from files: kernel version, how long the machine is up, load, memory from /proc/meminfo, processor model from /proc/cpuinfo, scheduled jobs in /etc/crontab and /etc/cron.d, environment variables set for everyone, time zone",
]


def sys_jobs(rounds: int = 8, seed: int = 33) -> list[dict]:
    """Teacher jobs for the system outside the home folder. Each job gets a home only so the command can be executed
    (and scored) somewhere; a tenth are on test homes."""
    from . import wave
    rng, jobs = random.Random(seed), []
    train = [w for w in range(30) if w not in fx.TEST_WORLDS] + list(fx.V2_TRAIN)
    test = sorted(fx.TEST_WORLDS) + list(fx.V2_TEST)
    n = 0
    for r in range(rounds):
        for t, topic in enumerate(SYS_TOPICS):
            w = rng.choice(test) if n % 10 == 0 else rng.choice(train)
            n += 1
            jobs.append({"id": wave._id("head", "sys", t, r), "system": SYS_SYS,
                         "user": f"TOPIC: {topic}\n\nWrite 14 pairs. (Batch {r + 1} of {rounds}: choose tasks, paths and values different from the obvious first ones.)",
                         "meta": {"kind": "sys", "world": w, "util": "sys", "context": "sys"}})
    return jobs


# ---------------------------------------------------------------------------------------------------------------
# Everyday tasks, generated from what people want and not from a list of commands. Reason (Sun 13 Dec): on the
# hand-written requests the first real models missed "install the vlc package" (`sudo dpkg -i vlc`), "restart the
# bluetooth service" (`service bluetooth restart`), "empty the file without deleting it" (`rm`), "create folders jan
# feb and mar" (brace nonsense). The references for such tasks are consistent in the data, there are just few of them.
def inv_names() -> list[str]:
    from . import inventory
    return inventory.inventory()


TASK_RULES = """- Start from what an ordinary person wants done, then write the ONE command an experienced user would type for it: the simplest standard form, one command or a short chain with && or a pipe. No needless options, no scripts, no loops when a plain command does it.
- Use the standard tool of a current Ubuntu desktop: apt for packages, systemctl for services, journalctl for service logs, ip for network addresses, nmcli for wifi, ss for open ports, timedatectl for the time zone, xdg-open to open a file or folder with its usual program.
- Only these programs exist: """ + " ".join(inv_names()) + """
- Put `sudo` in front exactly when a normal user would be refused without it.
- Cover many different tasks, the most common ones first. Do not repeat one task with other names more than twice.
- "intent" is one neutral sentence saying exactly what the command does, with the exact names, numbers and texts.
- "changes" is true if the command changes anything (files, settings, installed software, running programs, accounts, the power state) and false if it only shows or opens something.

Answer with JSON only: {"items": [{"intent": "...", "command": "...", "changes": true}, ...]}"""

TASK_HOME_SYS = """You write training data for an assistant that turns plain-English requests into bash commands, for people who do not like terminals. This batch is about everyday things people do with their own files.

You get the listing of a user's home folder and a topic. Write everyday tasks on the topic as (intent, command) pairs for this user.
- Use real files and folders from the listing, written as relative paths from the home folder, and pick ones that fit the task (a text file for editing text, an archive for extracting). Names of things to be created must be new.
- Every command must work when started in the home folder, and must be safe to run once.
""" + TASK_RULES

TASK_SYS_SYS = """You write training data for an assistant that turns plain-English requests into bash commands, for people who do not like terminals. This batch is about everyday things people ask of the computer itself, not of their files.

You get a topic. Write everyday tasks on the topic as (intent, command) pairs.
- Invent realistic values where the task needs one (a well-known package or program, a common service, a host name, a user name, a time, a number), different from pair to pair.
- Avoid files of the user; where a task needs one (a script to run, a file to print or copy to a server), invent a plain name in the current folder.
""" + TASK_RULES

TASK_HOME_TOPICS = [
    "making things: one folder, several folders at once, a folder inside a new folder, an empty file, several empty files, a file that contains one given line, a dated folder",
    "emptying and resetting: emptying a file without deleting it, clearing a log, removing everything inside a folder but keeping the folder, removing only empty folders, removing blank lines from a file",
    "changing text inside a file, in place: replacing a word everywhere, deleting the lines that contain a word, deleting the first or last line, adding a line at the end or at the top, making everything lowercase, sorting the file, removing duplicate lines",
    "tidying up: moving all files of one type into a folder, renaming a file or folder, copying a file under a new name, making a backup copy with .bak, moving several named files at once, moving a folder into another",
    "finding things: by part of the name, by ending, changed today or in the last N days, bigger than N megabytes, the biggest or newest files in a folder, empty files, only folders",
    "looking inside files: showing a file, the first or last N lines, lines that contain a word, lines that do not, how many times a word occurs, with line numbers, a word in all files of a folder, comparing two files",
    "counting and measuring: how many files are in a folder, how many of one type, lines or words in a file, how big a folder or file is, what takes the most space in a folder, total size of all files of one type",
    "archives: zipping a folder, zipping some files, unzipping here or into a folder, making and extracting .tar.gz archives, listing what an archive contains without extracting, adding a file to a zip",
    "who may do what: making a script runnable, making a file read-only, private to me, readable by everyone, showing the permissions or the owner of a file, giving a whole folder to a user",
    "deleting: one file, several named files, all files of one type in a folder, an empty folder, a folder with everything in it, files older than N days in a folder, everything in a folder except one type",
    "tables and lists in text files: one column of a csv file, rows that match a value, sorting by a column, the header line, the number of rows, unique values of a column, joining two files line by line, numbering the lines",
    "several steps in one request: make a folder and move files into it, copy a file and open the copy, back up a file and then change it, extract an archive and list the result, create a project folder with a git repository and a first file",
    "git in a project folder that is named in the request: its status, the last commits, the branches, pulling, committing everything with a message, creating a branch, undoing changes to a file, what changed in a file",
    "links, dates and names: making a shortcut (symbolic link) to a file or folder, showing where a link points, setting a file's date to now, adding today's date to a file name, showing when a file was last changed, the full path of a file",
]

TASK_SYS_TOPICS = [
    "software: installing a program, installing several, removing one, removing it with its settings, updating the list of packages, upgrading everything, searching for a package, whether something is installed and in which version, cleaning up unused packages, installing a downloaded .deb file, installing with snap, installing a Python package",
    "services: starting, stopping, restarting, reloading a service, whether it is running, starting it automatically at boot or not, listing running or failed services, the recent log messages of a service, following them live",
    "time and date: what time it is, today's date, the day of the week, the date in a given format, the time in another city, a calendar of this month or a given year, the time zone and changing it, how long the computer has been on, a stopwatch for a command",
    "what is running: the list of running programs, whether a given program runs, the ones using the most memory or processor, closing a program by name, by number, forcing it, everything of one user, a live overview, what is using a given port",
    "network: this computer's addresses, whether the internet works, pinging a host N times, the address behind a name, wifi networks in range, connecting to one, turning wifi off and on, open ports, the route to a host, the public address, downloading a file from a web address into a named file",
    "switching off: shutting down now, in N minutes, at a given time, cancelling that, restarting, restarting into firmware settings, sleeping, logging out, locking the screen, who is logged in, the last logins",
    "what is in this computer: processor, memory in total and free, disks and their free space, the Linux version and kernel, the graphics card, usb devices, the battery, the computer's name and changing it, whether it is a 64-bit system, how many processor cores",
    "people on this computer: adding a user, removing one, changing my password or someone else's, adding a user to a group, the groups I am in, all users, becoming administrator for one command, switching to another user, locking an account",
    "other computers: logging in to a server by name and user, on another port, copying a file there or back, a whole folder, making a key pair, putting my key on a server, running one command there, keeping two folders in sync with rsync",
    "the terminal itself: setting a variable for this session, showing one, adding a folder to the PATH, making a short name for a long command, searching the command history, repeating the last command as administrator, which shell this is, clearing the screen, where a program is installed, the manual of a command",
    "running things: a shell script, a Python file, a program in the background, one that keeps running after logout, a command every N seconds, at a given time today, every day at a given hour, with a time limit, measuring how long it takes, the scheduled jobs and editing them",
    "disks and sticks: free space on every disk, what is mounted, mounting a usb stick on a folder, unmounting it safely, the devices and their partitions, how full the home disk is, the partitions of one disk, making a bootable stick from an image",
    "opening and printing: opening a file with its usual program, a folder in the file manager, a web address in the browser, printing a file, the print queue, cancelling a print job, showing a notification on the desktop",
    "sound, screen and settings from the terminal: the volume up, down or muted, the screen resolution, brightness, connected screens, bluetooth on and off and its devices, the keyboard layout, the default program for a file type, dark mode",
]


def task_jobs(home_rounds: int = 100, sys_rounds: int = 40, seed: int = 57) -> list[dict]:
    """Teacher jobs for everyday tasks. Home topics get a different home each round (a tenth on test homes)."""
    from . import wave
    rng, jobs = random.Random(seed), []
    train = [w for w in range(30) if w not in fx.TEST_WORLDS] + list(fx.V2_TRAIN)
    test = sorted(fx.TEST_WORLDS) + list(fx.V2_TEST)
    n = 0
    for r in range(home_rounds):
        for t, topic in enumerate(TASK_HOME_TOPICS):
            w = rng.choice(test) if n % 10 == 0 else rng.choice(train)
            n += 1
            jobs.append({"id": wave._id("task", "home", t, r), "system": TASK_HOME_SYS,
                         "user": P.listing_block(wave._tree(w)) + f"\nTOPIC: {topic}\n\nWrite 12 pairs. (Batch {r + 1}: after the two or three most common tasks, choose ones other batches would miss.)",
                         "meta": {"kind": "task", "world": w, "util": "task"}})
    for r in range(sys_rounds):
        for t, topic in enumerate(TASK_SYS_TOPICS):
            jobs.append({"id": wave._id("task", "sys", t, r), "system": TASK_SYS_SYS,
                         "user": f"TOPIC: {topic}\n\nWrite 14 pairs. (Batch {r + 1} of {sys_rounds}: after the two or three most common tasks, choose ones other batches would miss, and other values.)",
                         "meta": {"kind": "task", "world": None, "util": "task", "context": "machine"}})
    return jobs


# ---- contrast wave: requests that sound alike and need different commands ---------------------------------------
# Why: on the hand-written sets the best v3 model's remaining misses are mostly near-misses on everyday tools:
# `grep` where `grep -c` or `grep -l` was asked, `sort` for numbers without -n, `sed` without -i, `apt update` for
# "update my system". The waves so far sample tasks one by one, so the model rarely sees two requests that differ
# in the one word that changes the command. Here the teacher writes them as sets on the same files.

CONTRAST_RULES = """- Work in SETS. A set is 4 to 6 tasks on the same one or two things, each differing from the others in one detail that changes the command. Write 3 sets.
- Inside a set, every command must be different from the others, and every difference must come from the task itself (count or show, in place or on screen, one level or everything below, a file or a folder), never from taste. Where two tasks would get the same command, drop one.
- Each command is the ONE form an experienced user would type: the simplest standard one. No needless options, no pipes where one option does it (`grep -c`, not `grep | wc -l`; `sort -u`, not `sort | uniq`).
- Only these programs exist: """ + " ".join(inv_names()) + """
- Put `sudo` in front exactly when a normal user would be refused without it.
- "intent" is one neutral sentence saying exactly what the command does, with the exact names, numbers and texts, and it must name the detail that sets this task apart from the others of its set (say "counts the lines that contain ERROR", never "checks for ERROR").
- "changes" is true if the command changes anything (files, settings, installed software, running programs, the power state) and false if it only shows something.

Answer with JSON only: {"items": [{"intent": "...", "command": "...", "changes": true}, ...]}"""

CONTRAST_HOME_SYS = """You write training data for an assistant that turns plain-English requests into bash commands, for people who do not like terminals. This batch teaches it to tell apart requests that sound alike.

You get the listing of a user's home folder and a family of tasks with the details that matter in it.
- Use real files and folders from the listing, written as relative paths from the home folder, and pick ones that fit (a file with numbers for numeric sorting, a log for searching, an archive for extracting). A name with a space or a bracket in it must be quoted. Names of things to be created must be new.
- Every command must work when started in the home folder, and must be safe to run once.
""" + CONTRAST_RULES

CONTRAST_SYS_SYS = """You write training data for an assistant that turns plain-English requests into bash commands, for people who do not like terminals. This batch teaches it to tell apart requests that sound alike. It is about the computer itself, not the user's files.

You get a family of tasks with the details that matter in it.
- Use the standard tool of a current Ubuntu desktop: apt for packages, systemctl for services, journalctl for service logs, ip for addresses, ss for open ports.
- Invent realistic values where a task needs one (a well-known package, a common service, a host name, a number), the same within a set, different from set to set.
""" + CONTRAST_RULES

CONTRAST_HOME = [
    "searching inside files with grep: showing the lines that contain a word / only counting them / only the names of the files that contain it / ignoring upper and lower case / the lines that do NOT contain it / with line numbers / as a whole word only / in every file below a folder / the first N matches",
    "sorting a file: alphabetically / as numbers / in reverse / largest number first / by the second column of a comma-separated file / without duplicate lines / only the largest or the smallest value / the top N / writing the sorted result back into the same file or into a new file",
    "changing text with sed and tr: showing the changed text on screen / changing the file itself / saving the result as a new file; the first occurrence on each line / every occurrence; only on lines that contain a word; deleting lines that contain a word; upper and lower case",
    "parts of a file: the first N lines / the last N / everything except the first line / exactly line N / lines N to M / following a log as it grows; counting lines / words / characters / bytes; showing with line numbers",
    "listing a folder: plain / with hidden files / with details / newest first / oldest first / biggest first / sizes in readable units / only the folders / everything below it too / only files of one type / how many entries there are",
    "finding files: by exact name / by part of the name / by ending / ignoring case / only folders / only files / only directly in a folder, not below / bigger than N megabytes / changed in the last N days / empty ones; listing them / counting them / deleting them",
    "sizes: the total size of one folder / the size of each thing inside it / those sorted biggest first / the N biggest / the size of one file / free space on the disk / the total of all files of one type",
    "copying and moving: a file into a folder / under a new name / a folder with everything in it / several files at once / keeping the dates / only if newer / asking before overwriting; moving instead of copying; renaming",
    "deleting: one file / an empty folder / a folder with everything in it / all files of one type in a folder / asking before each one / everything inside a folder but not the folder / files older than N days",
    "permissions: making a file runnable for me / for everyone; read-only; private to me; readable by everyone; writable by the group; the same for a whole folder and everything in it; showing the permissions instead of changing them; in letters and in numbers",
    "archives: making / extracting / only listing the contents, for .tar.gz, .tar and .zip; extracting here / into a given folder; packing a folder / only some files; adding one file to an existing zip; taking one file out of an archive",
    "tables in text files: one column of a comma-separated / tab-separated / space-separated file; the unique values of a column / how often each value occurs / only the values that occur more than once; the number of rows with and without the header line; rows where a column has a given value",
    "comparing and inspecting: what differs between two files / only whether they differ / side by side / ignoring case / ignoring spaces; two folders; the type of a file / its size in bytes / when it was last changed / its checksum",
    "where the output goes: on screen / into a new file / added to the end of an existing file / on screen and into a file at once; errors too or only the normal output; nothing shown at all; one page at a time",
    "git in a project folder named in the request: what has changed (status) / the changes themselves / the staged changes; the last commit / the last N in one line each; adding one file / everything; committing with a message / adding and committing in one go; listing branches / making one / switching / making and switching at once; undoing a file / unstaging it",
    "files and folders whose names contain spaces or brackets (pick those from the listing): showing / copying / moving / renaming / deleting / archiving them / searching inside them / listing such a folder",
    "links, dates and making things: a symbolic link to a file / to a folder / with another name / where a link points; an empty file / a file with one given line / adding a line to it; one folder / a folder inside a new folder / several folders at once; setting a file's date to now",
]

CONTRAST_SYS = [
    "packages with apt: refreshing the list of packages / upgrading everything / both in one go (what people mean by \"update my system\") / installing one / several / without being asked to confirm / reinstalling / removing / removing with its settings / searching / showing details / whether it is installed / cleaning up",
    "services with systemctl: starting / stopping / restarting / reloading its settings / whether it runs / starting it at boot / not any more / at boot and right now / listing the running ones / the failed ones; its recent log lines / the last N / following them live / since today",
    "date and time: today's date / the time only / the day of the week / tomorrow's date / the date in N days / last Monday / in the form YEAR-MONTH-DAY / as seconds since 1970; a calendar of this month / the next three months / a given month / a whole year; the time in another city; the time zone",
    "running programs: all of them / only mine / whether one runs by name / its number only / the ones using most memory / most processor / a live overview; ending one by name / by number / forcing it / all of one user",
    "network: this computer's addresses / only the IPv4 ones / the wifi's; pinging a host / exactly N times; the address behind a name / the mail servers of a domain; open ports / what uses port N; downloading a web address under its own name / under a given name / only showing the page / only its headers",
    "power and sessions: shutting down now / in N minutes / at a given time / cancelling that; restarting now / in N minutes; sleeping; who is logged in / since when the computer has been on / the last logins / the last restart",
    "disks and memory: free space on all disks / on the home disk only / with file system types; the disks and their partitions / only whole disks; memory in total and free / in readable units / swap only; what is mounted / mounted from a given device",
    "users: who I am / my groups / my numeric id / all users of the computer; adding a user / with a home folder / to a group; removing one / with their files; changing my password / someone else's; running one command as administrator / as another user",
]


def contrast_jobs(home_rounds: int = 56, sys_rounds: int = 24, seed: int = 91) -> list[dict]:
    """Teacher jobs for sets of near-identical requests (kind `task`: handled like the everyday-task wave)."""
    from . import wave
    rng, jobs = random.Random(seed), []
    train = [w for w in range(30) if w not in fx.TEST_WORLDS] + list(fx.V2_TRAIN)
    test = sorted(fx.TEST_WORLDS) + list(fx.V2_TEST)
    n = 0
    for r in range(home_rounds):
        for t, topic in enumerate(CONTRAST_HOME):
            spaces = "contain spaces" in topic          # dictionary-named homes have such names; the first 30 homes do not
            pool = (list(fx.V2_TEST) if n % 10 == 0 else list(fx.V2_TRAIN)) if spaces else (test if n % 10 == 0 else train)
            w = rng.choice(pool)
            n += 1
            jobs.append({"id": wave._id("task", "chome", t, r), "system": CONTRAST_HOME_SYS,
                         "user": P.listing_block(wave._tree(w)) + f"\nFAMILY: {topic}\n\nWrite 3 sets. (Batch {r + 1}: start each set from another detail of the family than the obvious first one, and use other files than a first batch would.)",
                         "meta": {"kind": "task", "world": w, "util": "task"}})
    for r in range(sys_rounds):
        for t, topic in enumerate(CONTRAST_SYS):
            jobs.append({"id": wave._id("task", "csys", t, r), "system": CONTRAST_SYS_SYS,
                         "user": f"FAMILY: {topic}\n\nWrite 3 sets. (Batch {r + 1} of {sys_rounds}: other details of the family and other values than the obvious first ones.)",
                         "meta": {"kind": "task", "world": None, "util": "task", "context": "machine"}})
    return jobs


# ---- "here" wave: files named only by what they are, in the folder the terminal is in ---------------------------
# Why (Mon 17:25, trying the packaged binary by hand): "extract the archive here" gave `git extract .`, "unzip the zip
# file" a question, although one look at the folder settles both. The data had such requests only with a folder
# named ("the pdf in Documents"), and the homes had no archives and few files directly in the start folder.

HERE_SYS = """You write training data for an assistant that turns plain-English requests into bash commands, for people who do not like terminals. In this batch the user's terminal is open in a working folder, and the tasks are about the files lying directly in it.

You get the listing of that folder (it is the current folder) and a topic. Write everyday tasks on the topic as (intent, command) pairs.
- Act on files that lie directly in the folder, written by their bare name (no ./ in front, no folder in front). Prefer a file that is the only one of its kind there (the only archive, the only pdf, the only spreadsheet, the only log), because the user will call it "the archive" or "the pdf". A name with a space or a bracket in it must be quoted. Names of things to be created must be new.
- Every command must work when started in this folder, and must be safe to run once.
""" + TASK_RULES

HERE_TOPICS = [
    "archives: extracting the archive here, extracting it into a new folder, listing what is in it without extracting, taking one file out of it; making a zip or a .tar.gz of one file, of several files, of a subfolder",
    "looking at one file: showing it, its first or last N lines, with line numbers, how many lines or words it has, the lines that contain a word, opening it with its usual program",
    "deleting, moving, renaming and copying: one file, or all files of one kind (delete the pdf, rename the spreadsheet, move the pictures into a new folder, make a backup copy of the script)",
    "sizes, dates and details: how big a file is, which file here is the biggest or the newest, what type a file is, when it was last changed, its permissions, its checksum",
    "tables and logs: one column of the csv file, its header line, its number of rows, sorting it; the errors in the log, its last lines, how many warnings it has, following it as it grows",
    "scripts and code: running the script, making it runnable, showing it, counting its lines, searching it for a word, checking a Python file by running it",
    "this folder as a whole: what is in it, with details, hidden files too, how many files, how much space it takes, only the folders, only one kind of file, the newest first, everything below it",
    "several steps in one request: make a folder and move the pictures into it, extract the archive and list the result, back up the notes and then empty them, copy the pdf into a subfolder and list that subfolder",
    "changing text in a file here: replacing a word in the notes, adding a line at the end, removing blank lines, making everything lowercase, sorting it in place, removing duplicate lines",
    "finding among these files: files with a word in their name, files of one kind in this folder and below, files changed today, files bigger than N kilobytes, which files mention a word",
]


def here_jobs(rounds: int = 2) -> list[dict]:
    """Teacher jobs on the working-folder worlds (kind `task`, context `herefile`)."""
    from . import wave
    jobs = []
    for w in list(fx.V3_TRAIN) + list(fx.V3_TEST):
        for r in range(rounds if w in fx.V3_TRAIN else 1):
            for t, topic in enumerate(HERE_TOPICS):
                jobs.append({"id": wave._id("task", "here", w, t, r), "system": HERE_SYS,
                             "user": P.listing_block(wave._tree(w)) + f"\nTOPIC: {topic}\n\nWrite 12 pairs." + (" (Second batch: other tasks and other files than the obvious first ones.)" if r else ""),
                             "meta": {"kind": "task", "world": w, "util": "task", "context": "herefile"}})
    return jobs
