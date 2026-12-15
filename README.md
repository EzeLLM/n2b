Harun hocanin "aslinda boyle bisi yapilabilir" demesi uzerine gelistirdigim llm ve harness

# n2b

Say what you want in plain English; n2b turns it into a shell command and runs it.

```
$ n2b
~ > print my disk usage
$ df -h
Filesystem      Size  Used Avail Use% Mounted on
...
~ > extract the archive here
$ tar -xzf data.tar.gz
  tar: Archiving utility. Often combined with a compression method, such as gzip or bzip2.
  This changes things. Enter to run, n to cancel, e to edit:
~ > create directory blabla and make a git repo inside it
$ mkdir blabla && cd blabla && git init
  mkdir: Create directories and set their permissions.
  This changes things. Enter to run, n to cancel, e to edit:
Initialized empty Git repository in /home/user/blabla/.git/
~/blabla > delete it
? Which file would you like me to delete?
```

It is for people who do not want to learn a terminal, and for people who know one but forget the flags of `tar`.

- **One download of 24 MB.** A static binary (2.7 MB), a language model (24.6 MB before compression) and a
  manual (3.4 MB). No Python, no GPU, no network, no account. A request takes about half a second on a desktop CPU (4 threads).
- **The model is trained from scratch for this one job.** 24 million parameters, 8-bit weights. It is not a
  fine-tune of a chat model and it cannot chat.
- **It looks before it answers.** The model has three tools built into its vocabulary: it can look at your
  folder, read the manual page of a program, or ask you a question.
- **Everything that built it is in this repository:** the data pipeline, the training code, the evaluation, the
  terminal program, and the log of every experiment.

## Install

Linux, x86-64. One line, no root:

```
curl -fsSL https://raw.githubusercontent.com/EzeLLM/n2b/main/install.sh | sh
```

It puts the files in `~/.local/share/n2b` and the command in `~/.local/bin/n2b`. After that, `n2b` works in
any folder:

```
n2b print my disk usage
```

Run the line again to update. To remove n2b, delete those two paths.

Without the installer: download the archive from the
[latest release](https://github.com/EzeLLM/n2b/releases/latest), unpack it anywhere and start `./n2b` in its
folder. Keep the files of the folder together.

## Use

```
n2b                          open the prompt
n2b how much memory is free  one request, then exit
n2b --print <request>        print the command, do not run it
n2b --verbose <request>      also show what the model looked at
```

In the prompt, `!command` runs a shell command as you typed it and `exit` leaves. The prompt keeps your folder
between requests, so `go to the src folder` and then `what is in here` works. Programs that take over the
terminal (`nano`, `less`, `top`) work as usual.

**What happens to a command:**

| the command | what n2b does |
|---|---|
| only reads (`ls`, `df -h`, `grep`) | runs it at once and shows the result |
| changes something (`mkdir`, `mv`, `tar -x`) | shows it with one line about the program, runs it when you press Enter |
| can delete or overwrite (`rm`, `>`, `find -delete`, `git reset --hard`, `dd`) | shows it and runs it only when you type `y` |

Read the command before you confirm it. The model is small and it is sometimes wrong.

## How well it works

Each number is the share of requests where the command of n2b, run in a sandbox, gives the same output and
the same change to the files as the reference command. The whole packaged program is measured, not the model alone.

| test set | requests | correct |
|---|---|---|
| hand-written requests, first home | 92 | 89% |
| hand-written requests, second home | 69 | 86% |
| generated requests, homes of the first kind | 270 | 74% |
| generated requests, homes never seen in training | 300 | 63% |
| files named by what they are ("the archive", "that log") | 300 | 73% |

The measure is strict: a command that does the job in another way than the reference counts as wrong unless its
result is identical. When a second model judges the misses, the shipped model is accepted on 91% and 87% of the hand-written
requests and on 79 to 93% of the generated ones.

On the public benchmark NL2SH-ALFA, replayed locally (unofficial: the benchmark's files rebuilt in our sandbox,
a local 35B model as judge), the shipped model gets 27% strict and 37% judged, with nothing of the benchmark in
training (the same recipe without the last data wave: 31% and 40%; 300 tasks, so about 5 points of noise). The
35B model that wrote our training data gets 56% and 68% in the same replay. For orientation only, because it is
not measured the same way: the benchmark's paper reports 27% for a fine-tuned 0.5B-parameter model, which is 20
times larger than n2b.

## Limits

- Linux only. It knows what its data showed it: everyday work with files, text, archives, git, processes and
  the system. Long pipelines and unusual wording are where it fails first.
- English only.
- It gets flags wrong more often than programs: `grep -c` for `grep -l`, a missing `-n` for `sort`.
- A program that was never in the training data is not usable through its manual page alone.
- It sometimes writes a path that does not exist. The harness corrects a path only when exactly one existing
  name fits; otherwise the command fails and nothing is changed.
- The hand-written test sets were written by the author of the training rules. Requests from other people
  will score lower.

## How it works

The model does not answer in one shot. It can take up to three tool steps before the final command. Each tool
is one reserved token in its vocabulary, so nothing a user types can be read as a tool call:

| token | what the model writes | what the harness answers |
|---|---|---|
| `<|look|>` | a read-only probe, e.g. `ls -p` or `find . ... -name notes.txt -print` | the output (30 lines at most), `nothing found`, or `error` |
| `<|man|>` | a program name, e.g. `rsync` | that program's page from the bundled manual: summary plus the examples that fit the request |
| `<|ask|>` | a question to you | your reply |
| `<|run|>` | the final command, when it only reads | runs it at once |
| `<|chg|>` | the final command, when it changes something | shows it and waits for you |

A request such as `extract the archive here` goes like this:

```
<|q|>extract the archive here<|look|>ls -p<|end|><|obs|>Documents/ data.tar.gz notes.txt src/<|chg|>tar -xzf data.tar.gz<|end|>
```

The harness allows a look only if it is on a list of read-only commands; it never runs anything else without
showing it to you.

**The model** is a 12-layer transformer, width 384, 24.4M parameters, with a vocabulary of 8,192 word pieces plus the 10 reserved tokens, trained with
[WiseTok](https://github.com/EzeLLM/WiseTok). It reads the request and the tool replies with attention in both
directions and writes its own steps left to right. The harness runs it with 8-bit weights in plain Rust; there
is no ML framework in the binary.

**The data** is about 800,000 training examples, all built for this project. A local 35B open model proposed
commands and wrote eight differently worded requests for each. Every command was then executed in a sandbox
(bubblewrap: no network, a fresh copy of one of 198 made-up home folders, time and size limits), and only
commands that ran and did what was asked were kept. The tool steps are not written by the teacher: they are
built by rule from what the command needs, and the tool replies are the real output of the sandbox.

The rules the training data enforces, because a small model learns exactly what it is shown:

- **No guessing of paths.** Every part of every path in a command was either said by the user or shown by a
  tool reply earlier in the same exchange.
- **Loosely named things are searched for.** "my tax report" becomes a look
  `find . -path '*/.*' -prune -o -iname '*tax*report*' -print`, built only from words the user said.
- **Everyday programs by heart, rare programs through the manual.** 127 everyday programs (`ls`, `cp`, `git`,
  `tar`, `apt`, `systemctl`, ...) are answered directly; everything else is looked up first, by name.
- **Nothing found means ask.** If a search comes back empty, the model says so and asks where the file is.
- **Not a task means ask.** "hi", "thanks", "write me a poem": the model runs nothing and asks what you want done.

The harness adds one safety net of its own, for paths in the command that do not exist:
- exactly one existing name differs only by letter case or by one or two characters: that name is used;
- the folder holds exactly one name that you wrote out in the request, with the same ending: your word wins;
- a name with spaces was written without quotes: it is quoted.

Names that the command is about to create are left alone, and `--verbose` shows every correction.

## What the experiments say

All on one RTX 5090. One training run of the 24M model takes 22 minutes for 6 passes over the data; the shipped
model took about an hour and a half (8 passes of pretraining, then 24 passes on the task). 85 trained models were
compared;
every table is in [RESEARCH_LOG.md](RESEARCH_LOG.md) and `experiments/tables.txt`. Numbers are execution match
in percent. Spread between seeds: about 1 point on generated sets, 3 on the hand-written ones.

- **Data and training matter, size and architecture hardly do.** From 4M to 53M parameters the generated sets move
  by 6 points; a 53M model with the full recipe is not better than the 24M one. Dropout 0.2 (+4 to +5), twice the
  epochs (+1 to +4), a few minutes of pretraining on the manual pages and the requests (+1 to +3 on top of
  those), and a tokenizer that never glues spaces or punctuation to words (+3 to +4) each did as much as or more
  than doubling the parameters.
- **Looped layers against fewer bits, at equal download size:** 6 layers applied twice at 8 bits (13.9 MB) and 12
  unique layers at 4 bits (12.4 MB) score the same, and both score the same as 12 unique layers at 8 bits (24.6 MB)
  within the seed spread. Sharing costs 1 to 3 points only on the two sets that are mostly recall of common commands.
- **`look` is worth 16 points** on homes whose layout the model never saw; **`man` is worth 30 points** on programs
  outside the everyday set. `man` does not make a program usable that was never in training (20% with or without).
- **Reserved tool tokens against the same tags as plain text: no measurable difference.** They stay because they cost
  nothing and cannot be produced by what a user types.
- **Half the data gives 96 to 99% of the score** on the generated sets; what stays low (command shapes never seen: 48%,
  manual pages never seen: 39%) needs other data, not more of the same.
- **Typing into the finished program found what the test sets did not.** `extract the archive here` failed although
  every test set looked fine: the made-up homes had no files in the start folder. 61,000 requests on 48 new
  "working folder" homes moved that kind of request from 56-59% (three models without them) to 72%. The hand-written sets did not move; one generated
  set lost 3 points (one seed, not yet confirmed by a second).

## Repository

```
n2b/protocol.py        the format above; shared by data, training, evaluation (the harness mirrors it)
n2b/data/              inventory, made-up homes, sandbox, teacher client, verification, the wave pipeline, the builder
n2b/tok/               tokenizer (WiseTok BPE + the reserved tokens)
n2b/model/             the model, quantisation, export to the harness format
n2b/train/             single-run trainer and the stacked trainer (many models in one forward pass)
n2b/eval/              closed-loop scoring, path repair, teacher baseline, judged acceptance, end-to-end check of
                       the packaged binary, NL2SH-ALFA replay, result tables
harness/               the terminal program (Rust): tokenizer, int8 inference, manual lookup, shell, prompts
evalsets/              hand-written requests with accepted answers, on two made-up homes
scripts/               generation waves, teacher session, GPU job queue, GPU benchmark, tournament, packaging
experiments/           configuration and results of every run; tables.txt; the job queue as it ran
tests/                 sandbox isolation, model equivalences (stacked = single, Rust = PyTorch), builder rules
RESEARCH_LOG.md        what was measured and decided, in order, including the mistakes
```

The release also carries the PyTorch checkpoint of the shipped model (`final-v5-s0.pt`).

The training data is not in the repository or the release yet. It holds real command output from the machine
that built it, and it has to be checked for machine details before it is published. The code below rebuilds it.

## Reproducing

Needs Linux, `uv`, `bwrap` (bubblewrap), Rust with the `x86_64-unknown-linux-musl` target, an NVIDIA GPU for
training, and for data generation an OpenAI-compatible endpoint serving a strong open model on `127.0.0.1:8000`.

```
uv sync
uv run python -m n2b.data.fixtures build data/fixtures          # 30 fixed homes
uv run python -m n2b.data.fixtures build2 data/fixtures         # 120 varied homes with dictionary names
scripts/wave1.sh; scripts/docs1.sh; scripts/wave2.sh            # teacher waves (hours; all stages resume)
scripts/head1.sh; scripts/sys1.sh                               # the most common commands; system locations
scripts/task1.sh                                                # everyday tasks, on homes and on the machine
uv run python -m n2b.data.build --waves w1 w2 h1 s1 t1 --pre iso --out data/final/v3
uv run python -m n2b.data.fixtures build3 data/fixtures         # 48 working folders (files in the start folder)
WORLDS=here scripts/task1.sh h3 && scripts/build_v5.sh          # "the archive here": v5 = v3 + this wave
uv run python -m n2b.data.pretrain --data data/final/v3
scripts/bench_gpu.sh data/final/v3                              # throughput table
# the GPU job queue: runs experiments/queue.txt one line at a time, retries failures, restarts itself
tmux new -d -s n2b-qsup scripts/supervise_gpu.sh n2b-queue experiments/queue.log 'THIS QUEUE NEVER FINISHES' scripts/gpu_queue.sh
echo 'DATA=data/final/v3 scripts/tourney.sh cand' >> experiments/queue.txt      # includes the 8-epoch pretraining
echo 'DATA=data/final/v3 scripts/tourney.sh final5' >> experiments/queue.txt    # the shipped recipe on v5
SHIP=experiments/r9-final-v5/final-v5-s0.pt scripts/ship.sh     # dist/n2b-x86_64-linux.tar.gz + dist/RESULTS.txt
uv run pytest -q
```

To build only the terminal program around the released model: `scripts/package.sh <final-v5-s0.pt> <dataset dir>`
needs the tokenizer files of the dataset; they are also inside the release archive (`tiktoken.bpe`, `tiktoken.json`).

## Credits

The bundled manual is derived from [tldr-pages](https://github.com/tldr-pages/tldr) (CC BY 4.0); the notice is in
the download. Seed commands come from tldr-pages, NL2Bash (Lin et al.), bash-instruct and the cheat community sheets. The
tokenizer is trained with [WiseTok](https://github.com/EzeLLM/WiseTok). NL2SH-ALFA (Westenfelder et al.) is used
for evaluation only.
