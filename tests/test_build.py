"""Rules of the dataset builder that decide what the model is taught."""
import random

from n2b import protocol as PR
from n2b.data import build


def looks(q, cmd, world=3):
    return build.look_steps(q, cmd, world, None, random.Random(0))


def test_named_path_needs_no_look():
    assert looks("show Documents/notes.txt", "cat Documents/notes.txt") == []


def test_named_file_in_unnamed_folder_is_searched_not_guessed():
    steps = looks("show me notes.txt", "cat Documents/notes.txt")
    assert [s["arg"] for s in steps] == ["find . -path '*/.*' -prune -o -name notes.txt -print"]
    assert steps[0]["obs"] == "./Documents/notes.txt"          # the reply shows the whole path the command uses


def test_unnamed_file_is_found_by_listing_its_folder():
    steps = looks("unzip the archive in Downloads", "unzip Downloads/slides.zip")
    assert [s["arg"] for s in steps] == ["ls -p Downloads"] and "slides.zip" in steps[0]["obs"].split("\n")


def test_every_path_part_is_said_or_shown():
    for q, cmd in [("count lines in the readme of the game-jam project", "wc -l projects/game-jam/README.md"),
                   ("how big is the logs folder", "du -sh logs"), ("delete notes.txt", "rm Documents/notes.txt")]:
        steps = looks(q, cmd)
        assert steps is not None
        seen = q + "\n" + "\n".join(s["obs"] for s in steps)
        for path in build.needed_paths(cmd, 3):
            for part in path.split("/"):
                assert part in seen, (q, part)


EX = {"id": "x", "q": "show me notes.txt", "world": 3, "tier": "exec", "kind": "invent", "split": "train",
      "steps": [{"t": "look", "arg": "find . -path '*/.*' -prune -o -name notes.txt -print", "obs": "./Documents/notes.txt"},
                {"t": "run", "arg": "cat Documents/notes.txt"}]}


def test_rename_is_consistent_everywhere():
    v = build.rename_variant(EX, random.Random(1))
    new = v["steps"][0]["obs"].rsplit("/", 1)[1]
    assert new != "notes.txt" and new.endswith(".txt")
    assert new in v["q"] and new in v["steps"][0]["arg"] and v["steps"][1]["arg"] == f"cat Documents/{new}"
    assert "notes.txt" not in str(v["steps"]) + v["q"]


def test_nothing_found_leads_to_a_question_then_the_original_command():
    v = build.notfound_variant(EX, random.Random(2))
    kinds = [s["t"] for s in v["steps"]]
    assert kinds == ["look", "ask", "run"] and v["steps"][0]["obs"] == PR.NOTHING
    wrong = v["steps"][0]["arg"].split(" -name ")[1].split()[0]
    assert wrong != "notes.txt" and wrong in v["q"] and wrong in v["steps"][1]["arg"] and "notes.txt" not in v["q"]
    assert "notes.txt" in v["steps"][1]["obs"] and v["steps"][2]["arg"] == "cat Documents/notes.txt"
    assert build.probe_reply(3, v["steps"][0]["arg"]) == PR.NOTHING     # the misspelt name really is absent


def test_unverifiable_git_arguments_must_be_in_the_request():
    assert build.git_args_stated("cd projects/game-jam && git merge hotfix", "merge the hotfix branch")
    assert not build.git_args_stated("cd projects/game-jam && git merge hotfix-2", "merge the hotfix branch")
    assert build.git_args_stated("cd projects/game-jam && git push origin main", "push my changes")
    assert not build.git_args_stated("git clone https://github.com/a/b.git", "clone the b repo")


def test_not_a_task_is_scored_on_the_question_alone():
    from n2b.data import head
    from n2b.eval import exec_eval
    ex = {"q": "hello there", "world": None, "kind": "oos", "tier": "syntax", "steps": [{"t": "ask", "arg": head.NOT_A_TASK}]}
    asked = {"actions": [("ask", head.NOT_A_TASK)], "final": None}
    ran = {"actions": [("run", "echo hello there")], "final": ("run", "echo hello there")}
    agg, ms = exec_eval.score([ex, ex], [asked, ran])
    assert ms[0]["match"] and ms[0]["exact"] and not ms[1]["match"]


def test_never_executed_commands_still_get_their_files_located():
    import random
    steps = build.look_steps("change the group of output.o to admin", "sudo chgrp admin projects/game-jam/build/output.o", 3, None, random.Random(0))
    assert steps and steps[0]["arg"].startswith("find ") and "projects/game-jam/build/output.o" in steps[-1]["obs"]


def test_equal_spellings_of_everyday_commands():
    from n2b.eval.exec_eval import same_spelling as same
    assert same("git switch main", "git checkout main") and same("git restore .", "git checkout -- .")
    assert same("git log -n 5 -p", "git log -5 -p") and same("echo $USER", "whoami") and same("git switch -c x", "git checkout -b x")
    assert not same("git restore --staged a.py", "git checkout a.py") and not same("git log -5", "git log -6")


def test_loose_names():
    q = "hey move aligning final orig into the propels 2023 folder and compress it plz"
    assert build.spoken_pattern("aligning-final.orig", q) == "*aligning*final*orig*"
    assert build.spoken_pattern("propels-2023", q) == "*propels*2023*"
    assert build.spoken_pattern("contract-2026.txt", "rename my contract file") == "*contract*"
    assert build.spoken_pattern("2026", "the 2026 folder") is None or build.spoken_pattern("2026", "the 2026 folder") == "*2026*"
    assert build.spoken_pattern("report-2026.txt", "files from 2026") is None          # only a number of it is said
    assert build.spoken_pattern("ThesisDraft.md", "open my thesis draft") == "*thesis*draft*"
    assert build.spoken_pattern("notes.txt", "show the readme") is None
    assert build.fully_spoken("cron.log", "show the cron log") and not build.fully_spoken("cron.log.1", "show the cron log")


def test_no_oracle_walk():
    """A folder the request never names is not 'guessed' from a listing: loose search, or no trajectory at all."""
    import random
    world = 3
    root = build.FIX / "w03"
    deep = [p for p in sorted(root.rglob("*")) if p.is_file() and len(p.relative_to(root).parts) == 2 and not any(x.startswith(".") for x in p.relative_to(root).parts)]
    assert deep
    n_loose = n_none = 0
    for p in deep[:40]:
        rel = str(p.relative_to(root))
        words, ext = build.name_words(p.name)
        if not words:
            continue
        q = "show me the " + " ".join(words) + " file"
        steps = build.look_steps(q, "cat " + __import__("shlex").quote(rel), world, None, random.Random(0))
        if steps is None:
            n_none += 1
            continue
        for a, b in zip(steps, steps[1:]):       # never: list home, then list a folder the request did not name
            assert not (a["arg"] == "ls -p" and b["arg"].startswith("ls -p ") and not build.spoken_pattern(b["arg"].split(None, 2)[2].strip("'\""), q))
        n_loose += any(" -iname " in s["arg"] for s in steps)
    assert n_loose > 0


def test_loose_rename():
    import random
    ex = {"id": "x", "q": "show the status of my thesis code project", "world": 3, "tier": "exec", "kind": "ground",
          "steps": [{"t": "look", "arg": "find . -path '*/.*' -prune -o -iname '*thesis*code*' -print", "obs": "./projects/game-jam"},
                    {"t": "run", "arg": "git -C projects/game-jam status"}]}
    # build a consistent example on a real fixture folder: projects/game-jam said as "game jam"
    ex["q"] = "show the status of my game jam project"
    ex["steps"][0]["arg"] = "find . -path '*/.*' -prune -o -iname '*game*jam*' -print"
    assert (build.FIX / "w03/projects/game-jam").exists()
    got = [build.rename_variant(ex, random.Random(i)) for i in range(8)]
    got = [g for g in got if g]
    assert got
    for g in got:
        name = g["steps"][1]["arg"].split()[2].split("/")[1]
        assert name != "game-jam" and "game" not in g["q"]
        assert g["steps"][0]["obs"] == "./projects/" + name
        pat = g["steps"][0]["arg"].split("-iname ")[1].split()[0].strip("'")
        assert build.spoken_pattern(name, g["q"]) == pat
        import fnmatch
        assert fnmatch.fnmatch(name.lower(), pat)


def test_paths_after_cd():
    root = build.FIX / "w03"
    assert (root / "projects/game-jam/build").is_dir()
    assert build.needed_paths("cd projects/game-jam && ls build", 3) == ["projects/game-jam", "projects/game-jam/build"]
    assert build.needed_paths("ls projects/game-jam/build", 3) == ["projects/game-jam/build"]
    assert build.needed_paths("cd projects && cd game-jam && ls build && cd .. && ls game-jam", 3) == ["projects", "projects/game-jam", "projects/game-jam/build"]
    assert build.needed_paths("cat 'projects/game-jam/build' | wc -l", 3) == ["projects/game-jam/build"]
    assert build.needed_paths("bash projects/game-jam/build/../Makefile", 3) == ["projects/game-jam/Makefile"]
    assert build.needed_paths("projects/game-jam/Makefile --help", 3) == ["projects/game-jam/Makefile"]
    assert build.needed_paths("cd ~/projects/game-jam && ls build", 3) == ["projects/game-jam", "projects/game-jam/build"]


def test_file_names_stated():
    f = build.file_names_stated
    assert f("lp -d HP_LaserJet ~/Documents/shipping-label.pdf", "print shipping-label.pdf from Documents on HP_LaserJet")
    assert not f("lp -d HP_LaserJet ~/Documents/shipping-label.pdf", "print that shipping label on the laser printer")
    assert f("sudo systemctl restart bluetooth", "restart bluetooth")
    assert f("sudo apt install -y vlc", "install vlc")
    assert f("ping -c 4 example.com", "ping example.com 4 times") and not f("ping -c 4 example.com", "check the internet")
    assert f("scp notes.txt sam@backup.local:~", "copy notes.txt to sam's home on backup.local")
    assert not f("scp notes.txt sam@backup.local:~", "copy my notes to sam on the backup machine")
    assert f("sudo mount /dev/sdb1 /mnt/usb", "mount the stick") and f("cat /etc/os-release", "which linux is this")
    assert f("python3 script.py", "run script.py") and not f("python3 script.py", "run my python script")
    assert f("timedatectl set-timezone Europe/Berlin", "set the time zone to Berlin")
    assert f("ps aux --sort=-%mem | head -5", "top 5 memory users") and f("date +%H:%M", "what time is it")
