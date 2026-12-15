# n2b research log

Running record of what was measured. Newest entries at the bottom. Numbers here are measured unless marked "estimate".

## Sat 2026-12-12 evening: setup

**Goal.** A from-scratch model that turns plain-English requests into bash, shipped with a terminal harness in under 100 MB, for people who do not like terminals. Done by Tuesday morning.

**Machine.** RTX 5090 (32 GB), 32 cores, 89 GB RAM. PyTorch 2.15.0 + CUDA 13.2, Python 3.14. Sandbox is `bwrap` (docker is not usable by this user).

**Decisions.**
- Teacher: local Qwen4-35B-A3B through `serve-llm`. It needs the whole GPU, so generation and training alternate.
- Tools, as single tokens: `look` (read-only probe, real output fed back), `man` (bundled tldr page), `ask`. Final action is `run` (read-only, runs at once) or `chg` (changes things, harness asks first).
- Scope: Linux, 159 core commands + 15 held out of training to test `man`.
- Compound requests ("make a folder and start a git repo in it") are a first-class data type; default voice is a non-technical user.

**Survey findings that shaped the design** (from web research, not our measurements).
- No clean, execution-verified NL-to-bash training set exists. NL2SH-ALFA train is unverified and lowered scores when used for fine-tuning in its own paper. Its 300-task test set is the only trustworthy public benchmark.
- Every usable local tool is a fine-tune of a 0.5B+ model (400 MB to 1 GB). The one from-scratch model under 100 MB scores 11.7% exact match.
- Looped/shared layers: published language-model studies agree that sharing wins per byte only by spending more compute. "Sharing versus lower bit-width at equal bytes" is unpublished below 50M parameters.

**Built tonight.**
- `n2b/data/sandbox.py`: about 12 ms per command; tests confirm the real home is hidden, the host is read-only, there is no network.
- `n2b/data/fixtures.py`: 30 deterministic fake home folders (24 train, 6 test), 40 MB total.
- `n2b/data/sources.py`: 33,079 seed pairs survive filtering (NL2Bash 3,321 of 12,607; bash-instruct 29,387; cheatsheets 371). tldr gives 1,643 command templates inside the inventory.
- `n2b/data/wave.py`: generation driver, 14,628 teacher jobs for wave 1 (invent 9,264; compound 3,060; ground 1,344; system 960), then sandbox verification, then 8 requests per kept command, then a judge pass.
- `n2b/data/build.py`: builds trajectories. A `look` step is added whenever a file or folder name the command needs is not written in the request, with the real listing as the observation.
- `n2b/model/model.py`: baseline 12 layers x 384 = 24.4M parameters (24 MB at int8). Checked: context cannot see the target, padding does not change results.
- `n2b/eval/exec_eval.py`: closed-loop scoring. The model's tool calls are really answered and its final command is really run and compared with the reference by output and file changes.
- `evalsets/user_w24.tsv`: 92 hand-written everyday requests with verified reference commands.

**First observations.**
- On a toy copy-reversal task (2 layers, width 64, 3,000 steps) bidirectional-context attention reached loss 0.02 where causal attention was still at 3.35. Only a toy; the real comparison is in the tournament.

## Sat 2026-12-12, 22:30: teacher tuned, wave 1 started

**Teacher throughput** (49 minutes of tuning; a dedicated serving profile for data generation).
- Stock `qwen4` profile on our workload: 524 output tokens/s, 3.1 requests/s.
- Tuned: 2,900 tokens/s and 17 requests/s at 96 concurrent requests (5.6x); 3,600 tokens/s with longer outputs. 0 errors.
- What mattered: the limit is a fixed per-request state, not context length. Storing that state in bf16 instead of fp32 doubled how many requests fit (38 to 78) for +40%, with no measurable quality change on our prompts. Prefix caching gave nothing (the model caches only blocks of 1,088+ tokens). Speculative decoding hurt (only 12 requests fit).

**Dry run of the pipeline on the real teacher** (240 jobs).
- 1,226 candidate commands, 996 kept after real execution (81%). Main rejections: non-zero exit (126), utility outside the inventory (47), no visible effect (29).
- 6,667 requests written for the kept commands; the judge accepted 93%. Rejections read as mostly correct (command does something other than the request says, a value never stated, ambiguous file reference).
- Changes made after reading samples: compound tasks must serve one goal (the first prompt produced unrelated steps chained together); ambiguous requests must be incomplete from their own wording, and the clarifying question may not name files the assistant has not seen; command splitting is now quote-aware (`paste -d ';'` was misread as two commands).

**Verified tonight** (all in `tests/`, 14 passing).
- Stacked trainer: several models with different schedules, attention modes and bit-widths in one batched network give the same loss and gradients as separate models (difference 0.0).
- Quantization-aware training computes exactly what the exported file encodes, at 8 and 4 bits.
- Rust inference: identical greedy output to PyTorch on unique, looped, int8 and 4-bit models; Rust tokenizer identical to tiktoken on 3,004 lines.

**Wave 1** started 22:32 in tmux session `n2b-gen` (`scripts/wave1.sh`): 16,194 candidate jobs, then verification, 8 requests per kept command, judge. A second pass at 2.5x scale follows automatically.

## Sat 2026-12-12, 23:30: first pass candidates verified; robustness

- Candidate stage: 16,194 jobs in 35 minutes (22:32 to 23:07), 0 errors.
- Verification crashed at 23:08 on one command that built a directory tree hundreds of levels deep (path too long for the snapshot). Restarted at 23:09; about one minute lost, no data lost.
- Verified: 87,570 candidate commands, 66,860 kept (76%); 40,701 distinct commands, 8,624 distinct templates; 60,656 executed for real, 6,204 syntax-checked only; 34,130 change files.
- Rejections, re-run on samples to check the verifier is right: exit 128 is almost all git run outside a repository; exit 1 is mostly searches that match nothing and missing files; "no effect" is commands that print nothing and change nothing. No sign of a systematic false rejection.
- Now in place so a crash cannot cost time: every result flushed on arrival, resume per item, one bad command cannot stop a stage, a supervisor (`scripts/supervise.sh`, tmux `n2b-sup`) restarts the generation script unattended, and both trainers write atomic checkpoints at every evaluation and take `--resume`.

## Sun 2026-12-13, 01:50: first dataset, teacher ceiling, two data fixes

**Pass 1 complete (01:17).** 51,217 phrasing jobs, 411,431 requests, judge accepted 382,945 (93%). 0 teacher errors over 118k requests.

**Dataset v1 (pass 1 only, built in 2 minutes).** 259,048 training examples (408,623 action pairs, 26.0M tokens), dev 15,638, test 16,964, unseen-template test 9,874, held-out-command test 6,543. 7,718 command templates in train. 31% of examples change files, 26% are multi-step requests, 25% start with a `look`.

**Teacher as ceiling** (Qwen4, given the full folder listing, same scorer):
- dev, 1,500 examples, one reference each: 62.5% execution match (37% exact). Most misses are valid alternatives (`ls -la` for `ls`, `-y` flags), so on generated splits the number is a relative measure, not an absolute one.
- hand-written set, 92 requests: 65% with one reference, 93% once other correct commands are listed per request. Caveat: I wrote that list after seeing the teacher's answers, so 93% is biased upward for the teacher. Remaining misses are real (a dangling symlink, counting words instead of distinct words, needless questions).
- To do before final numbers: a judged acceptance metric (teacher sees the request, the command and its real output), since single-reference matching undercounts.

**Scorer tightened.** Files changed by the model's command must now have the same content as the reference's (before, only the same names), except archives and paths that differ between two runs of the reference itself. Exit codes must agree.

**Problem 1: ask examples.** Reading 14 samples: about half taught needless questions ("extract slides.zip" -> "where to?"), one had the wrong command (copy for "move"), some questions named files the assistant had not seen. These examples had skipped the judge. Fix: a dedicated judge (was a question really needed; no sensible default; not answerable by looking), plus a hard rule that the question may not contain a file name of that world.

**Problem 2: `man` could not work as built.** It was inserted at random (probability 0.15 to 0.45), so greedy decoding would never choose it, and for held-out tools the model would have to name a tool it had never seen. Redesign, following the user's suggestion to generate it in the data:
- The teacher writes concrete uses for every example of every manual page outside the core (5,977 pages): fill the placeholders, three requests each. A command is kept only if it is an exact filling of its template and every filled value is stated in the request. Dry run on 60 pages: 288 of 340 kept; the source example is on the page shown to the model for 94% of requests.
- Trajectory: `man <tool>` -> the page (summary plus the 4 examples that fit the request best) -> command. The model learns which tool; the page supplies the syntax.
- Policy is deterministic so it can be learned: 92 everyday core tools are answered by heart, the other 67 core tools and all manual-only tools go through `man`.
- Keyword search over all 30,545 examples stays as a fallback when the model names no existing page. Tested alone it is unreliable ("shuffle the lines" and "make this image smaller" miss), so it is not the main path.
- New test splits: `test_docs` (seen tool, example never seen in training) and `test_docs_unseen` (4% of tools never seen).
- These commands are never executed by us, so the harness always asks before running them.

**ALFA benchmark.** The fixture is rebuilt from the official setup scripts and runs in bwrap (`n2b/eval/alfa_sandbox.py`, report in `data/fixtures/alfa/REPLAY_REPORT.md`). 265 of 300 tasks have both gold commands exiting 0 here; 13 fail for tools missing on this host, 5 need network. The official scorer accepts on equal command, equal output, or an LLM judge (gpt-4-0613), so a local score is unofficial.

**Other.** Template cap raised from 400 to 1,000 requests per command template (the cap had removed 84,543 requests, mostly from everyday commands such as `mkdir X`, `cp X`, `rm X`).

## Sun 2026-12-13, 02:15: smoke test, harness end to end, second-generation worlds

**End-to-end smoke test (CPU, no GPU needed).** 4 layers x 192, 3.3M parameters, 2,500 steps (about 0.6 epoch, 15 minutes on CPU):
- dev (400 examples): 27% execution match, 99% produce a final command, 96.5% valid syntax, run/chg flag right 93%, look used when needed 83%, used when not needed 4%.
- hand-written set: 40%.
- Errors read: mostly wrong names copied (`video-wren` became `video-vapor`) and wrong flags. Typical for an undertrained small model, no sign of a pipeline bug.

**Harness with that model.**
- Python (float) and Rust (int8) give the same final action on 89 of 92 hand-written requests; the 3 differences are low-margin choices flipped by quantising an undertrained model.
- `print my disk usage` -> `df -h` in 84 ms including process start; a request with two `look` steps 136 ms.
- Manual lookup ported to Rust: identical output to Python on 5,469 (tool, request) pairs. Test added (17 tests pass).
- Package (`scripts/package.sh`): static binary 2.6 MB, manual 3.4 MB, model 3.4 MB; download 5.1 MB compressed.

**Scorer changes.**
- The folder the shell ends in is part of the result, so `cd X` is checked (before, any silent command matched it).
- Exact match ignores quoting differences (`grep 'admin'` equals `grep admin`).
- Judged acceptance (`n2b/eval/judge_eval.py`): non-matching predictions are run and the teacher decides, seeing the real output. Teacher on dev: 62.5% strict, 85.3% accepted. Verdicts read on 20 samples: sensible, slightly lenient.

**Problem 3: all 30 worlds share one skeleton and a 52-word name pool.** Every world has `data/words.txt`, `logs/`, `bin/backup.sh`; test worlds use the same words. A model can memorise names instead of copying them, and our test worlds would not show it. Fix: 120 second-generation worlds (`fixtures.py`, worlds 100 to 219): no fixed skeleton, folder names and nesting vary, names drawn from a 35k-word dictionary in 16 styles; the 20 test worlds use 4,400 words that never occur in training worlds.
- Wave 2 (`scripts/wave2.sh`, 10,904 candidate jobs) runs on these worlds. Dry run: 231 of 289 candidates kept (80%).
- New splits `dev_v2` / `test_v2`, and a second hand-written set `evalsets/user_w204.tsv` (69 requests on an unseen world, alternatives written before seeing any model output). Teacher: 94.2%.
- Bug found by the dry run: files named `.zip` in the new worlds were random bytes (6 candidates failed with unzip exit 9). Fixed; 517 archives checked valid; file names unchanged.
- Pass 2 on the old worlds now only phrases commands whose template has fewer than 12 phrased commands, to spend teacher time on new templates and new worlds instead of more of the same.

**ALFA replay** (`n2b/eval/alfa_eval.py`, official decision rule, local teacher as judge instead of gpt-4-0613, unofficial). Teacher as translator: 56.0% strict, 68.0% judged. Published GPT-4o: 74%. About 35 tasks cannot pass in the replay (missing tools, network).

**Stage-0 text ready** (`n2b/data/pretrain.py`): 4,479 local man pages, 6,487 tldr pages and the training requests, 26.2M tokens in the task's own (context, target) shape.

## Sun 2026-12-13, 02:20: look steps that did not locate the file, ALFA calibration, name replacement

**Problem 4 (found by reading samples): half of the `look` examples taught guessing.** In 44,570 of 90,262 examples the listing shown did not reveal where the file was. Example: "copy thesis-final.pdf into Archive" -> `ls -p` of the home folder -> `cp Documents/thesis-final.pdf ...`. The request names the file but not its folder, and the old planner only listed the folder of the first *unnamed* part. A model can get these right only by memorising the fixture layout.
- Fix (`build.look_steps`): walk each path; a named part under an unnamed folder is located with `find <known part> -name <name>` and the output must be exactly one line; unnamed parts are found by listing their parent. Rule after the fix: every part of every path was either said by the user or shown by a tool.
- On a 7,095-example sample: 32% need a look (same share as before), 16% use `find`, 0.8% dropped (name exists in several places).

**Name replacement** (`build.rename_variant`, on by default for half of the first-generation training examples): every file or folder name spelled out in the request is replaced by a fresh dictionary name, consistently in request, tool replies and commands. Names are opaque labels, so no re-execution is needed. 42% of examples have such a name. Plain words (Documents, logs) stay.

**ALFA replay calibration.** Scoring the benchmark's own second gold command against its first: 60.3% strict, 83.3% with the judge. So about 83% is the practical ceiling of this replay (alternatives that print different things, missing tools, random salts), and the teacher's 68.0% judged should be read against that.

**Manual-page data, 9 pages read** (kubectl-autoscale, diff-so-fancy, mpirun, fgconsole, npm-adduser, machinectl, openrgb, mpic++, link): commands are exact fillings, filters reject requests that do not state a value ("run my weather model program" for `./weather_model`). Open risk: requests that do not name the tool ("what containers are active right now?" -> `machinectl list`) need the model to recall which tool fits; measured later by `test_docs` and `test_docs_unseen` and by the man on/off ablation.

## Sun 2026-12-13, 02:40: rehearsal build, tournament preparation

**Rehearsal build** (pass-1 data + dry runs, new logic, 2m48): 310,123 training examples, 475,586 pairs, 27.1M tokens. Step patterns: direct 57%, look 26%, man 16%, man+look 3%. First probe is `ls` in 45,956 examples and `find` in 44,354. 59,978 examples carry replaced names. 117 core tools are answered through the manual, 92 by heart.
- `find` probes skip hidden folders (`find . -path '*/.*' -prune -o -name X -print`): on a real machine caches and trash would otherwise flood the answer. Harness probes now run under an 8 s timeout.
- Open: the model never sees a probe that finds nothing (a misspelt name). Decide after the first error analysis whether to add "nothing found -> ask" examples.

**Tournament tooling** (`scripts/tourney.sh`, rounds: lr, base, share, size, bytes, scale, long, pre).
- Both trainers skip finished runs and take `--train-frac`; the stacked trainer takes `--train-file`.
- `n2b.eval.table --bits 0 8 4` scores a model with its matrices rounded exactly as the shipped file rounds them. Smoke model: float 40.2, int8 40.2, 4-bit without quantisation-aware training 33.7 (hand-written set).
- Bug caught by a CPU dry run of the whole tournament path: the stacked trainer ignored `loop_gain` and did not save it, so those arms could not be evaluated. Implemented; the stacked-equals-single test now covers it.
- Parameter counts at vocabulary 8,202: 6x192 4.2M, 8x256 8.4M, 12x272 12.9M, 12x384 24.4M, 12x576 52.5M; six blocks used twice at width 528 has 24.4M, the same bytes as 12 unique blocks at width 384.

## Sun 2026-12-13, 02:45: manual-page wave done; git coverage hole

**Manual-page wave finished** (64 min, 5,974 of 5,977 jobs): 27,609 verified examples on 5,853 pages, 77,886 requests. Rejected: 10,198 requests that did not state a value the command uses, 1,759 examples left without any request, 744 malformed, 494 commands that were not an exact filling.

**Problem 5: git beyond the basics was missing.** Counting what verification kept per git subcommand: push 0 of 1,066, pull 0 of 997, rebase 0 of 936, merge 7 of 937, config 12 of 983, switch 242 of 935. Causes: the fixture homes have no remotes, one or two branches, no tags, and the sandbox makes the global git settings read-only. All correct translations ("push my changes" -> `git push`) died with exit 128.
- Fix (`verify.git_stub`): for a fixed list of git operations (push pull merge rebase switch checkout cherry-pick revert stash tag branch diff log remote, clone from a URL, config --global) that fail or print nothing, the git part is replaced by `git rev-parse --git-dir` and the rest of the command line runs for real. Accepted only if that passes, so `git push` in the home folder (not a repository) or with a wrong project path is still rejected. Marked tier "syntax" + grounded: look steps are still built from the world, scoring is by normalised text.
- Trade-off: the git arguments are not checked by execution, only by the judge. Same trust level as apt, ssh and systemctl commands.
- On 30,000 pass-1 candidates: 2,352 of 3,732 rejected git candidates accepted (push 258, pull 255, merge 239, rebase 234, clone/config 310, ...).
- Wave 2 verifies with the new rule from the start; wave 1 gets a follow-up pass (`scripts/regit.sh`: re-check, phrase, judge) queued behind it.
- Fixtures are frozen while data is being verified against them, so remotes and branches were not added to the worlds.

## Sun 2026-12-13, 02:50: when a search finds nothing

The model never saw a probe come back empty, so a misspelt file name would have led to an invented path.
- New example type (`build.notfound_variant`, 6% of search-by-name examples, in training and in dev/test): the request carries a misspelt name (other case, dropped or swapped letter, other ending, `-` for `_`), `find` answers "nothing found", the model asks "I can't find X. What is its exact name, or which folder is it in?", the user gives the place in one of nine wordings, the command is the original one. 395 of 400 sampled examples convert.
- Harness and evaluation answer "nothing found" for a probe that ran fine and printed nothing, "error" for one that failed.
- Evaluation change: when the model asks and the example has a user answer, the answer is fed back and the episode continues. An ask example now counts only if the model asked **and** the final command is right (before: asking alone counted).
- Guard for the git rule (`build.git_args_stated`): since the world cannot vouch for a branch, tag, address or message, every such argument must be written in the request (standard words such as origin, main, HEAD~3, user.name are allowed). "merge the hotfix branch" with `git merge hotfix-2` is dropped.
- Ablation datasets without a rebuild (`n2b/data/variant.py`): actions as plain text instead of reserved tokens, no manual, no look, fewer manual-page examples. Same examples, same tokenizer, same evaluation files. Tournament rounds `tools` and `docs` use them.

## Sun 2026-12-13, 03:08: the head of the distribution was missing

**Problem 6 (the largest so far).** Counting training examples per command in the rehearsal build: `ls` 0, `ls -l` 0, `git status` 0, `git log` 0, `git diff` 0, `git pull` 0, `git push` 0, `git add .` 0, `head FILE` 0, `tail -f FILE` 0, `tar -xzf ARCHIVE` 0, `python3 SCRIPT` 0, `wget URL` 0, `mkdir X && cd X` 0, `whoami` 10, `sudo apt update` 16, `df -h` 169. Of 95 everyday command shapes checked, 56 had fewer than 120 examples and 32 had none.
- Cause 1: the pipeline spreads requests evenly over distinct commands (93,724 distinct final commands, median 1 request each... one phrasing job of 8 per command), while real use is concentrated on a few dozen.
- Cause 2: the candidate prompts ask for variety of options, so the plainest form of a command is the rarest.
- Cause 3: every example starts in the home folder, so anything typed inside a project (`git status`) fails verification there.
- Cause 4: 3% of command shapes are held out for `test_tpl` by hash, which could remove `df -h` from training altogether.

**Fix: a head wave** (`n2b/data/head.py`, `scripts/head1.sh`, wave `h1`), three parts:
- fixed: 164 hand-written commands without arguments (system information, the current folder, power and packages, git inside a project), each phrased in 6 batches of 8 that lean to different ways of speaking (first-time users, 2 to 4 words, questions, describing the problem, long polite, developers in a hurry).
- basic: 181 simplest shapes (`head FILE`, `cp FILE NEWNAME`, `tar -xzf ARCHIVE.tar.gz`, `sudo apt install PACKAGE`, `cd PROJECT && git pull` ...), each filled in about 40 times by the teacher with real names from homes of both generations, then executed, phrased and judged like any candidate. A tenth of the jobs are on test homes.
- repo: everyday git typed inside a project (12 topics x 4 batches x 12 pairs): git only, no `cd`, no `-C`; never executed, so every branch, file, message and address must be stated in the request.
- Requests of the fixed and repo parts are told the context ("the terminal is already inside the project / acts on the current folder") so they do not name a folder. New split `dev_head`: a twelfth of those wordings, held out.
- Command shapes that occur in the head wave are never held out as a whole.
- Dry run: 36 of 36 repo commands and 28 of 35 basic commands verified; the judge accepted 220 of 223 requests. Read: fine, except a few "how does this work?" questions that are not really requests.
- Also: 13 tools added to the by-heart list (htop python python3 pip pip3 code vim xdg-open who lscpu dpkg crontab snap); `tail -f` is checked by running it without `-f`; `curl -O` and `git clone` count as changing things.

Wave 2 phrasing limited to 24 commands per command shape (at the half-way point 247 commands had the shape `mkdir X && cp X`).

## Sun 2026-12-13, 03:15: second crash of a verification stage, and what it cost

Wave 2's verification stopped at about 03:12 with `UnicodeEncodeError: surrogates not allowed`: a generated command had created a file whose name is not valid UTF-8, and that name was part of the record being written. The supervisor restarted the stage twice (03:12:15, 03:12:45); the first restart hit the same record again, the second ran with the fixed writer (`errors="replace"`). Loss: about 1.5 minutes of one stream, no data (results are written per item and the stage resumes per item).
Lesson for this pipeline: a poison record makes "restart and resume" loop, so writers must not be able to fail on content.

Head wave so far: 652 candidate jobs in 6 minutes; 6,378 of 7,598 candidates verified (basic 5,805 of 7,022: 3,433 executed, 2,178 not runnable offline, 194 git operations checked by location; repo 573 of 576); 984 fixed rows. Under-covered shapes: `grep TEXT FILE` and its variants (the invented text often does not occur in the file, so grep exits 1 and the candidate is rejected). grep is plentiful in the main waves, so left as is.

Decoding (`exec_eval --beam K`): greedy first; only when the greedy command does not parse or names a program that does not exist, the best beam candidate that passes takes its place. Plain beam search is available with `--no-check` and reports how often the right command is anywhere in the beam. On the CPU smoke model (150 dev examples): greedy 26.0, beam fallback 26.0, right command somewhere in a beam of 4: 33.3.

## Sun 2026-12-13, 03:20: two more data rules

**Not a task.** People will type "hi", "thanks", "who are you", "write me a poem". The model has no free-text answer, and without examples it would turn any of these into some command. Added: 2,495 distinct utterances from the teacher in 12 categories (greetings, thanks, frustration, questions about the assistant, general knowledge, advice, creative writing, the physical world, bare replies, keyboard noise, philosophy, how-things-work), all answered by `ask` with one fixed sentence. In half of the training examples the user then answers with a real request and its normal steps follow. Held-out tenth: split `dev_oos`, scored on asking and running nothing.

**Problem 7: commands that were never executed named files nobody had mentioned.** Looks were built only for executed commands. For `sudo chown ...`, `scp ...`, `... | less` (not runnable offline) the file path came from nowhere: 444 of 6,000 sampled such examples (7%; about 0.2% of the whole set, concentrated in chown, chgrp, nice, tar, scp). Looks are now built for every command with a home, whatever its verification tier. On 1,500 sampled: 96 get a look, 9 are dropped.

## Sun 2026-12-13, 03:27: system locations, repeats for the head, retry decoding

**System-locations wave (`s1`, `scripts/sys1.sh`).** Commands on places outside the home folder were thin: per location (/etc, /var, /tmp, /usr ...) 400 to 1,100 of 308,463 training commands, because every candidate prompt starts from a home listing. New wave: 12 topics x 8 batches x 14 pairs (looking around, reading system files, logs, sizes, finding, searching inside files, users and groups, installed programs, /tmp and /opt, changing system files with sudo, disks and devices, system state). 1,344 candidates in 128 s; 1,083 verified.
- Verification outside the home sees less, so for this wave three failures are accepted as "not executed": the command changes nothing inside the home (writes to /tmp, or finds nothing here), this machine lacks the system file (every error line names a missing absolute path), or grep ran cleanly and matched nothing.
- First version of the rule also rejected commands without an absolute path (`whereis sed`, `dpkg -L openssh-server`): 148 good commands lost; removed.

**Head examples are repeated 3 times in the training tensors** (`build.py --head-repeat`, kinds head and repo only). Reason: 48 wordings per everyday command against roughly 450,000 other pairs under-weights what people type most. Not yet measured; candidate for an ablation if time allows.

**Retry decoding** (`exec_eval --beam K --retry`): a read-only command is executed anyway, so when it exits with an error the next read-only beam candidate that runs cleanly takes its place. CPU smoke model, 300 dev examples: greedy 26.0, retry 26.3 (25 retries, 1 fixed). To be re-measured on a real model before it goes into the harness.

## Sun 2026-12-13, 05:28: generation finished, dataset v2 built

All streams finished between 03:15 and 05:19 (manual pages 03:15, system 03:53, head 04:43, wave 1 with its second pass 04:58, wave 2 05:17, git re-check of wave 1 05:19). The teacher was saturated throughout (78 requests running, about 130 queued), so the streams shared one queue in proportion to their concurrency; wave 2's was raised from 64 to 160 at 03:54 so that it would not finish last alone.

| wave | what | candidates | verified | requests |
|---|---|---|---|---|
| w1 | first-generation homes, two passes, manual pages, git re-check | 174,148 verified | | 543,520 + 77,886 manual |
| w2 | second-generation homes (dictionary names, varied layouts) | 57,365 | 44,937 (78%) | 205,658 |
| h1 | most common commands (fixed, basic shapes, git inside a project) | 8,582 | 7,362 (86%) | 56,930 |
| s1 | system locations | 1,344 | 1,083 (81%) | 8,661 |

Head wave check: 7,694 of 7,856 requests for the 164 fixed commands accepted by the judge; every command has at least 37 distinct wordings except `git reset HEAD~1` (17).

**`data/final/v2`** (`build --waves w1 w2 h1 s1`, 8m48):
- 892,641 requests in; dropped: judge 57,572, ask-judge 16,683, names that cannot be located 11,612, git argument not in the request 1,395, question names an unseen file 958, duplicates 15,227, request also in an eval split 3,166, over 1,000 per command shape 62,401 (73 shapes at the cap).
- train: 715,622 examples, 1,119,372 pairs, 68.9M tokens. Kinds: invent 41.9%, compound 28.2%, manual pages 9.2%, ground 7.9%, basic 4.4%, system 3.4%, ambiguous 1.8%, head 0.9%, system locations 0.9%, nothing-found 0.6%, repo 0.5%, not-a-task 0.3%. First action: change 30.9%, run 24.4%, look 22.5%, man 20.1%, ask 2.1%. Steps per example: 1: 396,882; 2: 259,508; 3: 54,389; 4: 4,843.
- held out: dev 17,160, test 18,607, dev_v2 7,005, test_v2 7,462, test_tpl 15,691, test_heldout 10,035, test_docs 4,085, test_docs_unseen 2,631, dev_head 941, dev_oos 255.
- Read 26 random training examples: all consistent with the rules. One weak spot seen: a name counts as "said by the user" when it occurs inside a longer name in the request (`roadtrip-2026` inside `roadtrip-2026.zip`).
- Pretraining corpus for stage 0: 589,817 pieces, 35.7M tokens (4,479 manual pages, tldr, task text).

Teacher reference on the hand-written sets: user 92.4% (92 requests), user2 94.2% (69 requests).

## Sun 2026-12-13, 05:53: teacher stopped, GPU measured, tournament started

**Teacher reference on v2** (1,000 examples per split, teacher sees the whole home listing, our model has to look): dev 60.4% (exact text 39.0%), dev_v2 53.7% (33.8%), dev_head 68.5% counting equal spellings (`git switch` = `git checkout`, `whoami` = `echo $USER`, `-n 5` = `-5`; the teacher is not told it sits inside a project there and asked 78 times). So on dev the reference commands are reproduced by the teacher itself only 60% of the time: the practical ceiling of execution match on dev is far below 100, and judged acceptance is needed next to it.
Teacher stopped at 05:31 (`serve-llm stop`); GPU free.

**Throughput on the 5090** (`scripts/bench_gpu.sh`, baseline 12x384, 24.4M parameters, bf16, padded tokens/s after compilation):

| setting | tokens/s | peak memory |
|---|---|---|
| single, not compiled, 32k tokens per step | 301,749 | 30.0 GB |
| single, compiled, 32k | 686,128 | 24.9 GB |
| single, compiled, 65k | 673,849 | 29.7 GB |
| single, compiled, 131k / 262k | out of memory | |
| stacked x1, compiled, 32k | 657,370 | 19.1 GB |
| stacked x2, compiled, 32k each | 461,956 in total | 26.1 GB |
| stacked x4, x8 | out of memory | |

- torch.compile: 2.3x. Doubling the batch: no gain, so one 24M model already saturates the card.
- **Stacking several models into one batched network is 30% slower in total than training them one after the other** (batched matmul over 2 models x 32k tokens x 384 is less efficient than one plain matmul), and runs out of memory at 4. The stacked trainer stays (it handles arms, bit-widths and schedules, and is exact), but the tournament now trains every (arm, seed) as its own process, one after the other (`--one-at-a-time`); a lone model gets its own batch order per seed.
- The out-of-memory cases came from the output layer: logits for every position (32k x 8,202 vocabulary, plus float32 copies for the loss), although only 23% of tokens are targets.

**Two changes from this** (both tested for exact equality on CPU, `tests/test_model.py`):
- Loss window: only K positions after the context go through the output layer; K is fixed per length bucket and no example in a bucket has more than K target tokens. Output-layer rows per epoch: 102M -> 47M.
- Finer length buckets, by (length, target length): 32/24, 48/32, 64/40, 96/56, 128/64, 192/80, 256/96, 512/160, with full-window fallbacks for pretraining text. Padded tokens per epoch 103.4M -> 84.2M (fill 67% -> 82%), so an epoch is about 19% shorter.
- The first arm of the learning-rate round (lr 5e-4) started before these two changes and ran with the old buckets; the other arms use the new ones. Same data and loss, different batch composition; noted in case that arm looks odd.

Tournament: `r0-lr` started 05:48 (4 learning rates, 6 epochs each, about 17 minutes per model); `r0b-opt` (Muon on the hidden matrices against AdamW) queued behind it.

## Sun 2026-12-13, 10:04: the tournament died at 06:08 and the GPU was idle for 3 h 54 min

Found at 10:02 when asked whether training had finished. Timeline from the logs: learning-rate arm 1 (5e-4) finished at 06:05 (dev loss 0.365, 1,039 s); arm 2 crashed at 06:08:21 after 1,600 steps; nothing ran after that until 10:03. Loss: 3 h 54 min of GPU time. No results lost (arm 1 saved, arm 2 checkpointed at step 1,000).

Causes, all mine:
1. **The crash:** `torch.compile` gives up after 8 recompilations of one function. The new length buckets make 8 batch shapes plus the evaluation ones, and the ninth shape raised "recompile limit exceeded". My GPU smoke test of the new buckets ran 300 steps and never drew the rarest bucket. Fix: `torch._dynamo.config.recompile_limit = 64` in both trainers.
2. **The derailment:** I added a round to `scripts/tourney.sh` while bash was executing that file. Bash reads a script as it runs, so the running tournament continued in the middle of another round (it started `r8-nolook`) and then stopped on a syntax error. Fix: the script body is one function called on the last line, so a running copy is fully read before it starts.
3. **No restart:** the supervisor checks `tmux has-session -t n2b-tour`, and tmux matches session names by prefix, so the queued second session `n2b-tourB` made it believe the first was still alive. Fix: `-t "=name"` in both supervisors.
4. **No alarm:** my waiter watched only for the finish line. Fix: `scripts/watch_gpu.sh` exits on the finish line, on a new FAILED line, on a supervisor giving up, and when the GPU is idle for 4 minutes.

Restarted at 10:03: rounds `lr opt base` in one supervised chain; arm 2 resumes from step 1,000. Evaluation limit per split lowered from 1,500 to 1,000 examples to win back time.

## Sun 2026-12-13, 10:12: is the 5090 really full? Queue instead of chains

Question raised: training shows 13 GB of 32 GB VRAM in use. Measured answers:
- Bigger batch (uses the memory): 32k -> 65k tokens per step gave 686k -> 674k tokens/s. No gain.
- Two trainings side by side (uses the memory): 317k + 317k = 634k tokens/s in total, against 690k for one alone. 8% worse.
- Step profile (12x384, 32k tokens, bf16, compiled): 52% of GPU time is matrix multiplication on tensor cores (the linear layers), about 27% fused elementwise kernels (normalisation of q and k, rotary, RMS norm, ReLU squared and their backward passes), 6.5% attention, optimizer step under 2%, output layer with the loss window about 2%. Forward alone is 29% of a step.
- So the card is limited by compute, not memory: 100% utilisation at about 88 TFLOP/s of useful work (128 MFLOP per token for forward and backward x 690k tokens/s). Memory is low because the model has 24M parameters and the examples are short. The wins that were available were algorithmic and are in: compilation (2.3x), less padding (1.23x). A model twice as wide would use the card more efficiently per FLOP; the size round will show whether it is worth its bytes.

**Job queue** (`scripts/gpu_queue.sh`, supervised): commands are lines in `experiments/queue.txt`, appended at any time; finished ones go to `queue.done`; a failed command is retried up to 3 times (trainers resume, finished runs are skipped) and then the queue moves on, so one broken job cannot leave the GPU idle while work is waiting. `scripts/watch_queue.sh` reports each finished job, each failed attempt, and 4 minutes of idle GPU. Tournament rounds now fail loudly (non-zero exit) when any run in them failed.
Queue at 10:09: lr, base, opt, size, share, bytes. Seeds: 3 for the base round (noise floor), 2 elsewhere, 1 for the long-training round.

## Sun 2026-12-13, 11:12: first real models, what they get wrong, three consequences

**Round r0-lr** (12x384, 24.4M parameters, 6 epochs, about 13 minutes per model, one seed; execution match in %, 1,500 examples per split or the whole set):

| lr | dev | dev_v2 | dev_head | dev_oos | user | user2 | test_tpl | test_docs | final dev loss |
|---|---|---|---|---|---|---|---|---|---|
| 5e-4 | 64.3 | 48.2 | 81.0 | 87.5 | 80.4 | 63.8 | 41.7 | 37.6 | 0.365 |
| 1e-3 | 68.1 | 50.7 | 83.0 | 89.8 | 84.8 | 65.2 | 43.5 | 39.1 | 0.349 |
| 2e-3 | 68.7 | 51.2 | 82.0 | 88.6 | 85.9 | 65.2 | 45.5 | 43.7 | 0.357 |
| 4e-3 | 67.4 | 51.3 | 82.8 | 88.2 | 84.8 | 59.4 | 42.1 | 40.9 | 0.361 |
| teacher (sees the whole listing) | 60.4 | 53.7 | 68.5 | | 92.4 | 94.2 | | | |

- 1e-3 and 2e-3 are equal within what one seed can show; 1e-3 stays the default.
- On dev the 24M model is above the teacher (68 against 60): it has learnt the reference style of its own training distribution. On the hand-written sets it is far below (user2: 65 against 94). That gap is the real distance to close; dev mostly measures agreement with the references.

**Dev loss is the wrong signal for when to stop.** In the 6-epoch run dev loss is lowest at step 7,000 of 15,400 (0.306) and rises to 0.349 while training loss falls to 0.02. But a 2-epoch run (`r0c-ep2`) scores lower everywhere: dev 63.2, dev_v2 47.7, dev_head 78.8, user 81.5, user2 62.3. Execution match keeps improving while the loss gets worse (the model becomes over-confident on the tokens it gets wrong). I had switched the trainers to keep the lowest-loss checkpoint; reverted after this result: the saved model is the last step, the lowest-loss one is kept beside it in `bestloss/` for comparison. Round `reg` (3 epochs, dropout 0.1 and 0.2) is running.

**What the 1e-3 model gets wrong on user2 (24 misses of 69, read one by one):**
- miscopied names: `angiety-skimpy.log` for `anxiety-skimpy.log` (twice), `hievesPivoted.pdf`, `-name ' neonates.pdf'` with a leading space, `Destruct` for the folder `Destruct Undoes`;
- the user's letter case kept: `rm downloads/woodiest.old` when the folder is `Downloads`;
- wrong everyday command: `sudo dpkg -i vlc` for "install the vlc package", `service bluetooth restart` after opening the manual, "what time is it" answered with the not-a-task question;
- wrong meaning: `rm` for "empty the file without deleting it", `sed` without `-i` for "replace", brace nonsense for "create folders jan feb and mar".
On dev_v2 (488 misses of 1,000): 121 start with another program, 258 same program in another shape, 75 differ in one word, 31 asked instead; many of the "other shape" ones are correct alternatives the scorer cannot credit (`cd X && git log` for `git -C X log`, `-exec ... \;` for `-exec ... +`).

**Consequence 1: path repair in the harness** (`n2b/eval/repair.py`, 14 shared test cases). Before a probe or command runs, a path part that does not exist is replaced by the one existing name that differs only in letter case, or by one or two characters if the user did not write that spelling. Destinations (after `>`, mkdir/touch, last argument of cp/mv, archive name) and search patterns are left alone. Measured with the 1e-3 model: user2 65.2 -> 69.6 (5 repaired, 3 now right), dev_v2 50.9 -> 51.1 (21 repaired, 7 right), dev and user unchanged, nothing made worse.

**Consequence 2: the tokenizer makes copying hard.** The GPT-4 style pre-tokenizer glues one preceding character to a word, so `anxiety` is ` an|x|iet|y` after a space and `/an|x|iet|y` after a slash: a file name has different tokens in the request, in a listing and in a path, and copying it means re-spelling it. Two variants built from the same examples (`variant.py --pre`): `iso` (words, digit groups, every punctuation mark and every space are separate pieces: identical tokens everywhere, 56% more tokens) and `trail` (a following space is glued on: only the last piece changes, 10% more tokens). Round `tok` queued.

**Consequence 3:** `variant.py` did not repeat the head examples 3 times as `build.py` does, so every variant dataset would have differed from the base in a second way. Fixed before any variant run.

## Sun 2026-12-13, 11:32: decoding aids measured; trajectories that "knew" the answer; two new rounds

**Decoding aids on a real model** (lr1e-3, 6 epochs; all with path repair): greedy / retry after an error exit / beam 4 with fallback / both:
user 84.8 / 84.8 / 84.8 / 85.9, user2 71.0 / 71.0 / 71.0 / 71.0, dev_v2 51.3 / 51.4 / 51.4 / 52.2. At most one point for four times the compute: beam search stays out of the harness. Path repair (now also in the Rust harness, same 16 test cases in both languages) is the one aid that pays: user2 65.2 -> 71.0 after also trimming names copied with the space in front of them.

**Problem 8: trajectories that knew which folder to open.** Reading 60 misses by kind on dev_v2 (ground 39%, compound 34%): many are a request that says a name loosely ("move aligning final orig into the propels 2023 folder") where the model searches for one word of it, finds nothing and asks. The reference trajectory for such a request was `ls -p`, then `ls -p logs`: it lists the home folder and then opens the right folder, which nothing in the request or the listing points to. Every path part was "shown by a tool", so my rule passed it, but the choice of the second probe used knowledge the model cannot have. 25,579 training examples (14% of those with a look) had such a step; the model learnt to guess a folder.
New rules in `build.look_steps`:
- a folder the request does not name is never opened from a listing;
- if a later part of the path is named loosely, the probe is a search for the words the user said, in the order they have in the name: `find . -path '*/.*' -prune -o -iname '*aligning*final*orig*' -print`. It must return one hit, or several of which exactly one is word for word what was said (`cron.log`, not `cron.log.1`);
- otherwise the example is dropped (on a sample of 8,000 examples with looks: 10% become a loose search, 5% are dropped);
- rename augmentation now also replaces the words of loosely said names (in the request, the name and the pattern), so those names must be copied from the tool's reply too.
Dataset `v2b` = same waves, same tokenizer, new rules; round `looks` compares it on v2's evaluation files.

**Are the references for everyday admin tasks consistent?** Mostly yes: `sudo apt install` 725 times and never without sudo, `sudo systemctl restart` 187 against `service ... restart` 54. So "install the vlc package" -> `sudo dpkg -i vlc` is not a conflict in the data; these requests are simply rare (each well under 0.1% of training). Round `mix` tests the cheap fix: the same examples with everyday kinds repeated 8 times instead of 3.

## Sun 2026-12-13, 11:53: v2b built; the path rule now follows `cd`; everyday-task wave prepared

- Reading the first v2b build showed a second hole in the "said by the user or shown by a tool" rule: after `cd folder && ...` the following names were not checked (they do not exist relative to the home folder, so `needed_paths` skipped them). "show the readme of the inventory project" gave `cd projects/inventory && head README.md` with no tool ever showing `README.md`. `needed_paths` now follows `cd`/`pushd`, and a plan remembers what its earlier probes revealed, so a path under an already found folder needs no second search. On 3,000 sampled commands with `cd`: 3.5% get one more look, 0.2% are dropped.
- `data/final/v2b` (10 minutes to build): 716,862 training examples (v2: 715,622), 1,101,518 pairs, 67.4M tokens; about 21,000 examples with a loose-name search, a quarter of those with several hits; 106,497 renamed examples (v2: 83,419, the increase is the loosely said names).
- Prepared for the next teacher session (`scripts/task1.sh`, kind `task`): tasks generated from what people want, 14 topics about their files (on real homes, executed) and 14 about the computer itself (software, services, time, processes, network, power, hardware, users, remote machines, the terminal, running things, disks, opening and printing, sound and screen). The teacher also labels each command as changing something or not, because the word list that decides this for never-executed commands does not know `timedatectl set-timezone` or `bluetoothctl power off`.
- Inventory: 24 desktop and admin tools added (nmcli, timedatectl, hostnamectl, bluetoothctl, rfkill, lp, lpstat, lpr, ssh-keygen, ssh-copy-id, htop, poweroff, adduser, deluser, loginctl, pip3, xrandr, amixer, fdisk, bash, upower, gsettings, lsb_release, notify-send): 183 tools plus the 15 held out. All have a tldr page and exist on this machine; they are verified by syntax only and answered without the manual.

## Sun 2026-12-13, 12:04: recipe round, a script incident, and the order of work for today

**Round `reg`** (12x384, lr 1e-3, one seed; `ep6` is the lr1e-3 model of r0-lr):

| arm | dev | dev_v2 | dev_head | dev_oos | user | user2 | test_tpl | test_docs |
|---|---|---|---|---|---|---|---|---|
| ep2 | 63.2 | 47.7 | 78.8 | 85.5 | 81.5 | 62.3 | 42.1 | 35.6 |
| ep3 | 62.9 | 49.1 | 78.8 | 88.6 | 83.7 | 59.4 | 42.9 | 34.3 |
| ep3-drop10 | 66.3 | 48.2 | 81.1 | 83.1 | 84.8 | 69.6 | 43.5 | 37.0 |
| ep6 | 68.1 | 50.7 | 83.0 | 89.8 | 84.8 | 65.2 | 43.5 | 39.1 |
| ep6-drop10 | 67.0 | 50.3 | 82.7 | 88.2 | 89.1 | 62.3 | 44.4 | 42.4 |
| ep6-drop20 | 67.5 | 52.9 | 84.4 | 88.2 | 83.7 | 71.0 | 46.0 | 40.3 |

- More epochs help (ep6 above ep3 and ep2 on every generated set), although dev loss rises after epoch 2.7. So a 12-epoch run is worth trying (round `long12`).
- Dropout: nothing on dev, perhaps +2 on the sets with unseen wording or templates at 0.2 (dev_v2, dev_head, test_tpl). The two hand-written sets together (161 requests): 76.4 / 77.6 / 78.3% for dropout 0 / 0.1 / 0.2. All of this is one seed; round `noise` (seeds 1 and 2 with dropout 0 and 0.2) gives the spread before any of these differences is believed.

**Incident, 6 minutes of GPU idle (11:57 to 12:03).** The `reg` job finished its work and was then reported as failed: bash reads a script as it goes, and after `main` returned it read on from the old position in a file I had edited meanwhile, executing half a line of the new version (it built a stray variant dataset, deleted). Wrapping the script in `main()` was not enough; the last line is now `main "$@"; exit $?`. The queue retried the job, which was finished, and moved on by itself.

**Order of work.** The teacher wave moves forward from tonight to early afternoon: the research rounds (size, sharing, bytes, tools) should run on the final data, so the data has to be final first. Queue: `tok` (running), `looks` (v2b), then `scripts/teacher_session.sh` as a queue job (the queue runs one job at a time, so teacher and training cannot overlap): predictions of the current model on five sets, teacher starts, the misses are judged (accepted or not, with the real output), a dry run of the everyday-task wave that I read before the full wave starts, the full wave, teacher stops. Then `noise`, `mix`, `long12`.

## Sun 2026-12-13, 12:43: the tokenizer round: one name, one spelling in tokens

Round `tok` (12x384, 6 epochs, lr 1e-3, one seed; same examples, only the rule that cuts text into pieces before BPE differs):

| pieces | tokens in train | dev | dev_v2 | dev_head | dev_oos | user | user2 | test_tpl | test_docs |
|---|---|---|---|---|---|---|---|---|---|
| GPT-4 style (a leading space or slash is glued to the word) | 68.9M | 68.1 | 50.7 | 83.0 | 89.8 | 84.8 | 65.2 | 43.5 | 39.1 |
| `trail` (a following space is glued on) | 75.9M | 67.1 | 52.5 | 81.5 | 89.4 | 85.9 | 69.6 | 42.9 | 37.3 |
| `iso` (words, digit groups, every punctuation mark and every space are pieces of their own) | 107.3M | **71.5** | **55.0** | 84.2 | 89.4 | 82.6 | 68.1 | 45.0 | **56.7** |

- `iso`: +3.4 on dev, +4.3 on dev_v2, +17.6 on the manual-page examples (those are almost pure copying: the command is assembled from an example on the page and the values in the request). A word now has the same tokens in the request, in a listing, in a path and in a manual page, so copying is copying and not re-spelling.
- `trail` shows that the gain needs the pieces to be exactly identical: gluing a space to the end of a word makes `log` and `log ` different again, and the result is the baseline.
- Cost: 56% more tokens per example (every space is a token), so 20 minutes instead of 14.5 per run and about 1.5 times the decoding steps on the user's CPU. Only 18 of 1.12M training pairs no longer fit into 512 tokens.
- The two hand-written sets do not move beyond their noise (2 requests down on one, 2 up on the other).
- The Rust tokenizer gives identical ids for the new rule (2,211 lines of requests, commands and listings, 0 mismatches).
Decision: dataset v3 is built with `--pre iso`. To try once v3 exists: vocabulary 4k and 16k under this rule.

## Sun 2026-12-13, 12:57: round `looks` (v2b against v2)

Same model, recipe and tokenizer; scored on v2's evaluation files; one seed.

| data | dev | dev_v2 | dev_head | dev_oos | user | user2 | test_tpl | test_docs |
|---|---|---|---|---|---|---|---|---|
| v2 | 68.1 | 50.7 | 83.0 | 89.8 | 84.8 | 65.2 | 43.5 | 39.1 |
| v2b | 67.5 | 51.3 | 82.4 | 86.3 | 80.4 | 69.6 | 42.8 | 38.9 |

No overall difference that one seed can show. On the kinds the change is about, dev_v2 moves the right way (compound 33.3 -> 37.0, ground 38.9 -> 43.6, look recall 84.5 -> 88.5, about 7 examples each), dev does not (ground 58.1 -> 54.8). I keep the v2b rules for v3 because the old trajectories were wrong in principle (they used knowledge the model cannot have) and because a search by the words the user said is what works on a real home folder, where listing and guessing does not; but this round is not evidence of a gain.

## Sun 2026-12-13, 13:04: teacher session: judged acceptance, dry run of the everyday-task wave, full wave started

The session runs as a GPU-queue job (teacher up 12:59, 1.5 minutes after the last training run ended).

**Judged acceptance** of the `ep6-drop20` model (v2 data, old tokenizer, with path repair). Every non-matching command is run in the sandbox and the teacher decides, seeing the folder, the real output and the reference, whether a user would be satisfied:

| set | n | matches the reference | match or accepted |
|---|---|---|---|
| user | 92 | 83.7 | 87.0 |
| user2 | 69 | 73.9 | 76.8 |
| dev_head | 941 | 84.4 | 90.7 |
| dev | 1000 | 67.6 | 77.6 |
| dev_v2 | 1000 | 54.0 | 67.8 |

So single-reference matching undercounts by 3 points on the hand-written sets and by 10 to 14 on the generated ones (where references are longer and have more correct alternatives). The gap to the teacher on the hand-written sets is real: of 33 misses there, 5 were accepted. The 28 real ones, sorted by my reading (a few could go in two groups): 8 garbled commands (`sed -i 's/lang=en lang=en/g'`, a destination repeated three times, `mkdir -p docs/jan feb docs/jan feb`), 7 wrong meaning (`cat` for "who can read", `rm` for "empty without deleting", `whereis` after the search had already found the file), 6 wrong or invented names after a look, 3 a missing option that matters (`sed` without `-i`, `grep` without `-r`), 2 searches for the first word of a two-word name, 2 files put in the wrong folder.

**Dry run of the task wave** (20 jobs, 36 seconds): 260 candidates, 207 verified; 1,526 requests of which the judge accepted 1,447. Read: 60 candidates, all rejections, 16 commands with their 8 wordings. The tasks are the plain everyday ones wanted (`sudo apt remove -y htop`, `pgrep nginx`, `mkdir -p writing/pdf && mv writing/*.pdf writing/pdf/`), the wordings are varied and say what the command needs. Fixed before the full wave:
- `/dev/sdb` was rejected as a placeholder: for this kind a whole disk is a value ("write the image to the stick");
- a task about the machine that the teacher writes in several batches (`df -h`, `snap list`) got one phrasing job like any other: each further occurrence now gets its own job leaning to another way of speaking, up to six, so common tasks get up to 48 wordings;
- `~/x` in a command was not checked by the "said or shown" rule (third hole of this kind today): treated as `x`;
- commands about the machine have no home folder to look into, so a file, host or address they name must be written in the request (`file_names_stated`, build-time): "print that shipping label" for `lp ~/Documents/shipping-label.pdf` is dropped;
- topics that only produced tools outside the inventory (clipboard, sound files, disk health, formatting) removed; interactive deletes (`rm -i`) cannot be verified and were removed from the topic.
A fifteenth of the wordings of machine tasks is held out as a new split, `dev_task`.

Full wave `t1` started 13:03: 1,400 jobs on real homes and 560 about the machine.

## Sun 2026-12-13, 13:54: wave t1 finished (47 minutes), teacher stopped, v3 building

- Wave `t1`: 1,960 jobs -> 24,643 candidates -> 20,909 verified (85%; 12,762 executed, 8,147 by syntax) -> 17,925 phrasing jobs -> 143,753 requests, of which the judge accepted 136,107 (94.7%). 7,363 verified commands about the machine (2,892 distinct; the most repeated are the ones people ask most: `df -h` 77 times, `sudo apt update` 64, `uptime` 48) and 13,546 on real homes. Session from 12:57 to 13:50; the queue went on to the noise-floor round by itself.
- Lost to the inventory: 1,033 candidates, mostly the tools that are held out on purpose (`truncate` 162, `paste` 121, `realpath` 105, `tac`, `comm`, `column`, `nl`). So "empty a file" is taught as `> file` / `cp /dev/null file`, never `truncate -s 0`.
- **The word list that decides "changes something" for never-executed commands was wrong in both directions** (seen when comparing it with the teacher's label on 7,363 commands): it fired on `cat /etc/passwd` (a path that contains a command name), `mount | awk ...`, `grep update notes.txt`, `pacman -Ss`; it missed `systemctl poweroff/suspend`, `dpkg -i`, and git changes in commands outside the git kind (`git merge x`). Now: words are looked for outside of paths, the generic words (install, remove, update, start, stop, ...) count only after a package or service manager, git parts go through `git_changes`. On the 33,648 never-executed commands of the earlier waves 522 labels change (404 from "changes" to "only looks", 118 the other way). For the task kind the teacher's label decides, except that a redirect, `sudo` or a remote copy always counts as a change.
- `data/final/v3` is building: waves w1 w2 h1 s1 t1, look rules of v2b, tokenizer `iso`. Queue after the noise round: v3 baseline with and without dropout, size ladder, 12 epochs, pretraining.

## Sun 2026-12-13, 21:23: v3 results (dropout, size, epochs, pretraining); GPU idle 18:31 to 21:22

**Incident: 2 h 51 min of idle GPU.** The notification for the finished v3 build (14:04) reached me at 21:21; nothing woke me in between. The queue ran what it held (noise floor, v3 baseline, size ladder, 12 epochs, pretraining) without a failure and went idle at 18:31. The queue did its job; the mistake was to leave it only 4.5 hours of work on the assumption that I would be back at the next result. From now on it holds at least 12 hours of work whenever I stop, ordered by importance.

**v3** (`data/final/v3`, built 14:04 in 11 minutes): 784,203 training examples (v2: 715,622), 1,180,177 pairs, 110.8M tokens with the `iso` tokenizer; new split `dev_task` (2,293 held-out wordings of machine tasks); 861 machine-task requests dropped because a file or host name was not written in the request.

**Noise floor and dropout** (v2, old tokenizer, 12x384, 6 epochs, mean ± spread over 3 seeds):

| dropout | dev | dev_v2 | dev_head | dev_oos | user | user2 | test_tpl | test_docs |
|---|---|---|---|---|---|---|---|---|
| 0 | 67.3 ± 0.9 | 50.2 ± 0.3 | 82.7 ± 0.8 | 90.2 ± 2.6 | 83.3 ± 1.7 | 64.3 ± 1.7 | 43.0 ± 2.1 | 43.2 ± 4.4 |
| 0.2 | 69.6 ± 2.2 | 54.1 ± 1.4 | 84.5 ± 1.2 | 89.4 ± 1.0 | 88.0 ± 3.9 | 67.6 ± 4.7 | 47.2 ± 1.6 | 44.5 ± 3.9 |

Dropout 0.2 is better on every set but one, by more than the spread on dev_v2 (+3.9) and test_tpl (+4.2). It is the default from here on. The spread also says how to read single runs: about ±1 to 2 points on the generated sets, ±2 to 5 on the hand-written ones (a single request is 1.1 and 1.4 points there).

**On v3** (one seed each; 6 epochs unless said; `dev_task` is new, the other generated sets are v3's own and not the same examples as v2's):

| model | params | dev | dev_v2 | dev_head | dev_task | dev_oos | user | user2 | test_tpl | test_docs |
|---|---|---|---|---|---|---|---|---|---|---|
| 6x192 | 4.2M | 65.1 | 53.7 | 76.7 | 66.0 | 78.0 | 90.2 | 68.1 | 40.0 | 36.8 |
| 8x256 | 8.4M | 66.9 | 54.8 | 81.6 | 69.9 | 86.3 | 83.7 | 75.4 | 42.8 | 39.1 |
| 12x272 | 12.9M | 70.2 | 55.2 | 83.7 | 71.3 | 84.7 | 88.0 | 66.7 | 43.5 | 43.5 |
| 12x384 | 24.4M | 66.1 | 57.7 | 81.8 | 75.2 | 84.3 | 84.8 | 76.8 | 42.6 | 40.3 |
| 12x576 | 52.5M | 70.5 | 59.8 | 82.4 | 73.4 | 90.2 | 89.1 | 69.6 | 45.5 | 46.8 |
| 12x384, dropout 0.2 | 24.4M | 71.0 | 62.4 | 84.1 | 72.1 | 85.9 | 89.1 | 81.2 | 45.8 | 55.9 |
| 12x384, dropout 0.2, 12 epochs | 24.4M | 72.7 | 64.1 | 86.7 | 75.9 | 90.6 | 89.1 | 81.2 | 49.5 | 61.1 |
| 12x384, stage-0 pretraining (5 minutes), no dropout | 24.4M | 72.5 | 61.6 | 84.2 | 75.8 | 91.8 | 90.2 | 71.0 | 46.9 | 48.7 |

- **Size, without dropout:** from 4M to 53M parameters dev_v2 goes 53.7 -> 59.8 and dev_task 66.0 -> 73.4. A 4 MB model is within 6 points of a 53 MB one on the generated sets. More parameters help less than dropout does at 24M (62.4 on dev_v2), and the size runs had no dropout, so the ladder has to be repeated with it before the curve is believed.
- **Dropout on v3:** +4.9 dev, +4.7 dev_v2, +15.6 on manual-page examples, as on v2.
- **12 epochs** (43 minutes) against 6: better on every generated set (+1.7 dev, +1.7 dev_v2, +2.6 dev_head, +3.8 dev_task, +3.7 test_tpl, +5.2 test_docs). Still not saturated.
- **Pretraining**: 2 epochs of stage 0 (manual pages, tldr, the requests; 290 seconds) before the same 6 task epochs: +6.4 dev, +3.9 dev_v2, +2.4 dev_head, +4.3 test_tpl, +8.4 test_docs against the run without it (both without dropout). The cheapest gain of the day.
- **The hand-written sets** on the best v3 models: user 89 to 90, user2 81 (v2 models: 83 to 88 and 64 to 68; teacher 92 and 94). user2 moved by 13 points with v3, which is the everyday-task wave and the tokenizer together; one seed, 69 requests.

**Queue now** (about 16 hours, most important first): `cand` (pretraining + dropout + 12 epochs; the same with 8 epochs of stage 0; 53M with dropout), `cand2` (24 epochs), `cand3` (53M with the full recipe), then the research rounds with dropout 0.2: `base` (noise floor on v3, causal against prefix attention), `share`, `bytes`, `scale`, `tools`, `docs`.

## Sun 2026-12-13, 21:50: the packaged binary checked end to end; reading the best v3 model's misses; two more repair rules; contrast wave queued

**End-to-end check of the download** (`n2b/eval/harness_eval.py`, new). The archive built by `scripts/package.sh` (24.4 MB with the 24M model at 8 bits: binary 2.7 MB, model 24.6 MB, manual 3.4 MB, tokenizer 0.1 MB) is unpacked into a copy of a test home inside the sandbox and started as a user would start it, once per request (`n2b --print <request>`). Its answers are compared with what the PyTorch model gives in the evaluator; the two share nothing but the weights (Rust tokenizer, int8 matrices, Rust probes, Rust path repair).

| set | requests | same command as the evaluator | execution match, binary | execution match, evaluator | seconds per request (median / 90% / max) |
|---|---|---|---|---|---|
| user | 92 | 91 of 92 | 89.1 | 89.1 | 0.33 / 0.49 / 0.98 |
| user2 | 69 | 67 of 68 | 87.0 | 87.0 | 0.38 / 0.78 / 1.15 |
| dev_v2 (first 300) | 300 | 275 of 283 | 63.0 | 64.7 | 0.52 / 1.24 / 2.02 (4 at once) |

The seconds include starting the program and loading the model each time, on this machine's CPU. The few differing commands are near-ties decided the other way by 8-bit weights (`server-logs` against `server-logs/`). So the numbers in the tables are what a user of the download gets.

**Reading the misses of the best v3 model** (12x384, dropout 0.2, 12 epochs; user 82 of 92, user2 57 of 69, dev_v2 958 of 1,500):
- dev_v2, 542 misses: in 364 all file names are right and the command differs; in 131 a file of the reference is missing from the command (52 of them after a look); 43 asked instead of acting.
- On the hand-written sets the "command differs" misses are near-misses on everyday tools: `grep` where `-c` or `-l` was asked, `sort` without `-n` for numbers, `sed` without `-i`, `sort -rn` without `head -1` for "the biggest", `apt update` alone for "update my system", `cal tomorrow`.
- On the held-out machine tasks (dev_task, 78%) most misses are other correct ways to do it (`apt list --installed curl` for `dpkg -l curl`, `uptime` for `uptime -p`, `lsb_release -a` for `-d`): a judged score will be higher. Real ones: wrong direction of `scp`, `hcitool` for the hardware clock.
- Wrong names: a name written out by the user copied wrongly three times (`bind_inodeed.csv` for `bind_exposed.csv`), a name with a space written without quotes, a folder garbled although a look had shown it (`notes/kickkick/`).

**Two more rules in the path repair** (Python and Rust, same 25 test cases), both only when the path as written does not exist:
1. *The user's own word wins.* If the folder holds exactly one name that the request says literally, with the same extension, that the command does not already use, that name is taken. Never for a last part without an extension (may be a new folder), never when the user wrote the missing name themselves.
2. *A name with spaces written without quotes* is quoted when neither word exists alone and the joined path does.

Effect with the same model: user2 82.6 -> 87.0 (5 commands changed, 4 now right), user unchanged at 89.1. The larger sets are being rerun.

**Contrast wave `c1`** (`head.contrast_jobs`, `WORLDS=contrast scripts/task1.sh c1`), queued as a teacher session after the current round. The waves so far sample tasks one at a time, so two requests that differ in the one word that changes the command rarely meet. Here the teacher writes sets of 4 to 6 tasks on the same files, each differing in one detail (show / count / file names only; on screen / in place; one level / everything below), for 17 families of file tasks on real homes and 8 families of machine tasks: 1,144 jobs. Same pipeline as the task wave (execution, 8 wordings, judge). The session first scores the 12-epoch model with the teacher as judge and replays NL2SH-ALFA with it, then does a dry run of 20 jobs, waits 10 minutes for a `STOP`, runs the wave and starts the build of `data/final/v4` (v3 + c1, v3's tokenizer). A queue round `v4` then trains the v3 baseline recipe on it and scores it on v3's evaluation files.

## Mon 2026-12-14, 17:22: the night's rounds; recipe for the final run; an evaluation hung for 2.5 hours

**Incidents.**
- I was not woken between Sun 21:50 and Mon 17:17 (the notifications of two background checks arrived 17 hours late). The queue held enough work this time and ran it all without me: 11 jobs from Sun 21:22 to Mon 14:51.
- **GPU idle Mon 14:51 to 17:20 (2 h 29 min).** The last table of the `tools` round hung on a reference command of a held-out test set (`... | tee /dev/stderr | cat <(cat /dev/stderr | ...)`): it reads its own error pipe and never ends, and after the 5-second limit the evaluator waited for a pipe that the command's children kept open. `sandbox.run` now starts the command under `timeout -s KILL`, kills the whole process group and stops waiting for such pipes (checked: that command returns after 5.0 s as timed out).
- The teacher session failed once at 00:36 (a lone surrogate character in an answer could not be written); the queue restarted it 20 seconds later and it resumed where it was. The writer now replaces such characters.
- The contrast wave's dry run was to be read before the full wave; nobody read it in the 10 minutes, so the wave went on by itself, as designed. I read it afterwards: the sets are what was asked for (e.g. on one file: `sort`, `sort -n`, `sort -r`, `sort -nr`, `sort -u`, `sort -n | tail -1`, `sort -n -o`).

**Final-recipe candidates** (v3, 12x384 = 24.4M unless said, dropout 0.2, one seed; spread of this setting over 3 seeds at 6 epochs: dev ±0.6, dev_v2 ±0.7, dev_head ±1.1, dev_task ±0.3, user ±0.6, user2 ±3.3, test_tpl ±2.1, test_docs ±3.7):

| model | dev | dev_v2 | dev_head | dev_task | dev_oos | user | user2 | test_tpl | test_docs |
|---|---|---|---|---|---|---|---|---|---|
| 6 epochs (mean of 3 seeds) | 71.5 | 62.9 | 84.8 | 72.4 | 88.9 | 89.9 | 79.2 | 47.6 | 51.6 |
| 12 epochs | 72.7 | 64.1 | 86.7 | 75.9 | 90.6 | 89.1 | 81.2 | 49.5 | 61.1 |
| stage 0 for 2 epochs + 12 epochs | 73.7 | 64.7 | 86.5 | 78.0 | 91.4 | 90.2 | 76.8 | 49.8 | 55.5 |
| stage 0 for 8 epochs + 12 epochs | 75.5 | 65.4 | 86.1 | 78.3 | 96.5 | 90.2 | 81.2 | 53.0 | 57.3 |
| stage 0 for 2 epochs + 24 epochs | 75.4 | 64.1 | 87.3 | 79.3 | 95.3 | 89.1 | 76.8 | 53.8 | 62.9 |
| 53M (12x576), 6 epochs | 72.2 | 60.9 | 83.9 | 74.0 | 90.6 | 89.1 | 72.5 | 48.1 | 48.9 |
| 53M, stage 0 for 2 epochs + 12 epochs | 72.8 | 61.9 | 88.0 | 77.4 | 93.7 | 88.0 | 75.4 | 50.0 | 63.2 |
| v4 (v3 + contrast wave), 6 epochs, scored on v3's files | 70.7 | 61.8 | 84.9 | 73.2 | 89.4 | 90.2 | 76.8 | 50.7 | 46.1 |

- **Longer stage 0 and more task epochs both help, by a few points each; 53M parameters do not** (below the 24M model with the same recipe on dev, dev_v2, user, user2). The model is limited by data and training, not by size.
- **The contrast wave shows no gain** at 6 epochs: every set is within the seed spread of the v3 runs except test_tpl (+3.1) and test_docs (-5.5). Wave numbers: 1,144 jobs, 15,494 candidates, 13,027 verified (84%), 100,879 requests; v4 has 835,309 training examples (v3: 784,203).

**Recipe for the final run** (started 17:20, `scripts/tourney.sh final`): 12x384 unique layers, prefix attention, dropout 0.2, 8 epochs of stage 0, 24 task epochs, on v3. Then the same on v4, then a second seed on v3; the model to ship is chosen on the generated dev sets.

**Research rounds** (v3, 6 epochs, dropout 0.2):

*Attention* (r1-base): prefix (bidirectional over the context) against causal, 3 and 2 seeds: dev 71.5 ± 0.6 / 69.8 ± 1.3, dev_v2 62.9 ± 0.7 / 59.5 ± 0.5, dev_head 84.8 / 82.7, dev_task 72.4 ± 0.3 / 68.6 ± 0.8, test_docs 51.6 / 46.7. Prefix is better on every generated set, by 2 to 4 points, more than the spread. Kept.

*Layer sharing and bit-width* (r2-share, r4; one seed):

| model | params | MB at 8 bits | dev | dev_v2 | dev_head | dev_task | user | user2 | test_tpl | test_docs |
|---|---|---|---|---|---|---|---|---|---|---|
| 12 unique layers x384 (3 seeds) | 24.4M | 24.6 | 71.5 | 62.9 | 84.8 | 72.4 | 89.9 | 79.2 | 47.6 | 51.6 |
| 6 layers applied twice, ABAB | 13.8M | 13.9 | 72.7 | 62.8 | 83.4 | 70.5 | 92.4 | 79.7 | 48.8 | 57.0 |
| the same, AABB | 13.8M | 13.9 | 71.1 | 61.2 | 84.5 | 72.6 | 89.1 | 73.9 | 48.6 | 48.4 |
| the same, ABAB with per-loop embedding and gain | 13.8M | 13.9 | 71.7 | 61.3 | 81.6 | 71.7 | 88.0 | 78.3 | 48.3 | 55.9 |
| 4 layers applied three times | 10.2M | 10.3 | 71.7 | 63.2 | 82.4 | 69.5 | 89.1 | 81.2 | 48.5 | 56.1 |
| unique ends, looped middle (7 unique) | 15.5M | 15.7 | 71.9 | 62.3 | 84.2 | 71.0 | 92.4 | 84.1 | 48.3 | 60.5 |
| 6 layers twice at width 528 (same bytes as the baseline, more compute) | 24.4M | 24.6 | 71.9 | 63.0 | 85.0 | 73.1 | 92.4 | 84.1 | 48.5 | 57.6 |
| 12 unique x528 | 44.5M | 44.7 | 71.8 | 61.0 | 84.4 | 73.6 | 90.2 | 78.3 | 45.9 | 48.4 |

The headline comparison, at about 13 MB: **12 unique layers stored at 4 bits** (trained with 4-bit quantisation in the last 15%; 12.4 MB) 71.3 / 62.3 / 83.4 / 71.6 / 92.4 / 84.1 / 47.8 / 48.7 against **6 layers applied twice at 8 bits** (13.9 MB) 71.2 / 62.3 / 82.8 / 71.1 / 92.4 / 78.3 / 49.6 / 59.1 (dev, dev_v2, dev_head, dev_task, user, user2, test_tpl, test_docs). They are equal within the spread, and both equal the 24.6 MB baseline. Three statements the numbers support: (1) halving the bytes costs nothing measurable here, by either route; (2) sharing costs 1 to 3 points only on the two sets that are mostly recall (dev_head, dev_task), which fits the literature's "loops add computation, not memory"; (3) 8-bit storage after training is free (every `@8bit` row equals its float row within 0.3), and 4 bits without quantisation-aware training costs 0 to 3 points. Per-loop embeddings did not help. What the numbers do not support is any ranking among the sharing patterns: one seed each, differences inside the spread.

*Data scaling* (r5; same number of training steps, 2 seeds): 25% of the data 66.8 / 56.0 / 78.8 / 63.5, 50% 70.9 / 61.2 / 81.2 / 70.7, 100% 71.5 / 62.9 / 84.8 / 72.4 (dev, dev_v2, dev_head, dev_task). From a quarter to a half: +4 to +7. From a half to all: +0.6 to +3.6. The curve is flattening on these sets: more data of the same kind would add little; the test sets that stay low (new command shapes 48, unseen manual pages 39) need other data, not more.

*The three tools* (r8; same examples with one thing changed; reference = prefix row, 3 seeds):

| variant | dev | dev_v2 | user | user2 | test_docs | manual pages never seen | held-out tools |
|---|---|---|---|---|---|---|---|
| reference | 71.5 | 62.9 | 89.9 | 79.2 | 51.6 | 39.1 | 20.9 |
| actions as plain text instead of reserved tokens | 72.7 | 62.9 | 92.4 | 76.8 | 52.0 | 39.9 | 19.0 |
| no `man` | 73.8 | 64.9 | 91.3 | 76.8 | 21.8 | 14.9 | 20.8 |
| no `look` | 69.8 | 46.8 | 91.3 | 69.6 | 51.3 | 38.0 | 20.2 |

- **`look` is worth 16 points on the second-generation homes** (dev_v2 62.9 -> 46.8) and 10 on the hand-written requests there. It is the tool that makes the product work on a home it has never seen.
- **`man` is worth 30 points on requests about tools outside the everyday set** (51.6 -> 21.8; 39.1 -> 14.9 on pages never seen in training), and costs about 2 points elsewhere (the capacity it uses).
- **`man` does not make a tool usable that the model never trained on**: the 15 held-out tools stay at 20% with or without it. The manual helps recall of tools seen rarely, not use of unseen ones. That is a limit of this model size and has to be stated.
- **Reserved tokens against plain-text tags: no measurable difference.** The hypothesis that atomic tokens keep the tools from being confused is not confirmed and not refuted at this scale; with a million examples the model learns the plain tags as well. The reserved tokens stay (they cost nothing, make parsing exact and cannot be produced by a user's text).

**Judged acceptance and the public benchmark** (12-epoch v3 model; the teacher judges every miss; with repair):

| set | execution match | accepted by the judge |
|---|---|---|
| user | 89.1 | 90.2 |
| user2 | 87.0 | 89.9 |
| dev_head | 86.7 | 92.4 |
| dev_task | 75.9 | 90.3 |
| dev | 72.6 | 83.7 |
| dev_v2 | 64.5 | 78.4 |

**NL2SH-ALFA replay (unofficial, local judge): 29.3% strict, 38.0% judged** for the 24M-parameter model, with nothing of the benchmark in training. Same replay: the teacher (35B) 56.0 / 68.0; the benchmark's own second answer 60.3 / 83.3. Published, official harness: Qwen2.5-Coder-0.5B 0.10 raw, 0.27 fine-tuned, 0.36 best. The plan's stretch target was "about 0.3 at under 5% of their size"; the replay and its judge differ from the official ones, so this is an indication, not a claim.

**Repair rules on the larger sets** (rerun of Sun 21:50): dev_v2 958 -> 959 of 1,500 (9 commands changed: 4 won, 3 lost by chance of another sample in two timestamp tasks, 1 lost for a real reason), dev unchanged. The real loss: `env HOME=code/tmp bash ...` became `env code/tmp ...`: the "user's own word" rule replaced an assignment. Fixed next.

## Mon 2026-12-14, 17:27: trying the package by hand finds a gap; "here" wave and dataset v5

Twelve requests typed into the packaged binary on a test home (12-epoch model). Right: `print my disk usage` -> `df -h`; `create directory blabla and make a git repo inside it` -> `mkdir blabla && cd blabla && git init` (asks first); `convert notes.md to pdf with pandoc` reads the manual page, then `pandoc notes.md -o notes.pdf`; `delete it` and `hi` ask; `rename report.txt to final.txt` searches, finds nothing, asks; `delete everything in Downloads` -> `rm -rf Downloads/*` (asks first, needs `y`).

**The gap:** `extract the archive here` -> `git extract .`; `unzip the zip file`, `unpack the tar file`, `show me the text file` -> a question, in a folder where one look settles it. With a folder named it works (`open the pdf in Documents` looks into Documents, then opens the file). This is the plan's own example for `look`, so it has to work.

Cause, from the data: 64,848 training examples start with `ls -p`, 5,145 of them for a file named by its kind, but nearly always with a folder said ("the csv in my home folder", "the zip in downloads"); requests with neither name nor place are in the data as the *ambiguous* kind, which asks. And the homes have 1 to 5 files directly in the start folder and no archive there, so "here" could hardly be taught.

**Fix:**
- 48 *working-folder* homes (`fixtures build3`, worlds 300 to 347, 8 of them test): 5 to 14 files of many kinds directly in the start folder, several kinds exactly once (37 homes have exactly one archive), a few folders next to them.
- Wave `h3` (`head.here_jobs`, 880 jobs): everyday tasks on those files, ten topics. Wordings get the context `herefile`: no folder named, and in at least 5 of 8 wordings the file is called what it is ("the archive", "that pdf"), allowed only where one file fits. The builder turns those into `ls -p`, then the command (checked on four wordings).
- `data/final/v5` = v3 + h3 with v3's tokenizer; new evaluation set `dev_here` from the 8 test homes.
- Queue: the here wave in a teacher session after the final v3 run (which also gives the judged scores and the benchmark replay of the final v3 model), then the final recipe on v5, then `scripts/ship.sh`. The ship rule: highest mean of the four generated dev sets, but the v5 model is preferred when it is within one point of the best, because those sets do not measure what v5 adds. After that the final recipe on v4, a second seed on v3, and the manual-pages round.

Also seen: `xdg-open /home/maria/Documents/report.pdf`, a home path that does not exist here. 4,592 training commands (0.6%) contain `/home/<some name>/`, most from the machine tasks, where the teacher invented a user. Not fixed today; listed under limits.

The contrast wave stays out of the shipped data: no gain measured at 6 epochs. The final recipe on v4 is still run afterwards, to see whether that changes with full training.

## Tue 2026-12-15, 08:26: final runs, the shipped model, release

The queue ran alone from Mon 17:20 to Tue 01:35 and built the download twice. Nobody was woken; the GPU was idle from 01:35 to 08:17 (6 h 42 min) because the queue held no more work.

**Final recipe** (12x384, prefix attention, dropout 0.2, 8 epochs of stage 0, 24 task epochs; execution match, float weights, no path repair; the table header prints "6 epochs", which is the default of the table script, not of these runs):

| model | data | dev | dev_v2 | dev_head | dev_task | dev_oos | user | user2 | test_tpl | test_docs | dev_here |
|---|---|---|---|---|---|---|---|---|---|---|---|
| final-v3, seed 0 | v3 | 74.7 | 65.5 | 86.9 | 79.3 | 93.7 | 89.1 | 79.7 | 52.5 | 63.2 | 59.4 |
| final-v3, seed 1 | v3 | 74.3 | 67.2 | 87.0 | 78.9 | 93.7 | 91.3 | 81.2 | 51.0 | 61.6 | |
| final-v4 | v3 + contrast wave | 75.6 | 65.4 | 86.5 | 80.5 | 94.5 | 90.2 | 76.8 | 53.6 | 62.4 | |
| final-v5 | v3 + here wave | 74.3 | 62.7 | 86.4 | 79.2 | 94.1 | 89.1 | 79.7 | 55.4 | 61.1 | 71.8 |

- The two v3 seeds differ by up to 1.7 points (dev_v2), so v3 and v4 are not told apart: **the contrast wave has no measured effect with full training either.**
- **The here wave moves `dev_here` from 59.4 to 71.8** and leaves the other sets inside the seed spread, except dev_v2 (62.7 against 65.5 and 67.2). One seed; a second v5 seed is queued to say whether that loss is real.

**Here wave h3** (Mon 19:03 to 19:23): 880 jobs, 10,560 candidates, 8,641 verified (82%), 60,905 requests. Dry run of 10 jobs read afterwards: sets as designed (files named by kind, compound tidy-up tasks, archives). Dataset v5: 804,623 training examples, 112.3M tokens; `dev_here` 5,431 examples from the 8 held-out working folders.

**Judged acceptance, final-v3 seed 0** (strict -> accepted by the teacher as judge, with repair): user 89.1 -> 90.2, user2 84.1 -> 87.0, dev_head 86.9 -> 94.3, dev_task 79.3 -> 92.2, dev 74.8 -> 86.4, dev_v2 66.0 -> 80.7. **NL2SH-ALFA replay (unofficial): 30.7% strict, 40.0% judged** (12-epoch model: 29.3 / 38.0; teacher: 56.0 / 68.0).

**Which model ships.** The ship script ranks by the mean of dev, dev_v2, dev_head, dev_task: v4 76.99, v3 seed 1 76.85, v3 seed 0 76.60, v5 75.64. Its rule preferred v5 only within one point, so it packaged v4. I overrode it (`SHIP=...`) and shipped **final-v5**, for this reason: the four sets of the mean do not contain the kind of request the v5 wave was made for, and typing into both packages shows the difference at once. Same 18 requests on a small home with one archive:

| request | v4 package | v5 package |
|---|---|---|
| extract the archive here | looks for a file named `*archive*`, then asks | `ls -p`, then `tar -xzf data.tar.gz` |
| unpack the tar file | asks | `ls -p`, then `tar -xvf data.tar.gz` |
| delete the archive | asks | `ls -p`, then `rm -f data.tar.gz` |
| open the pdf in Documents | asks | `ls -p Documents`, then `xdg-open ~/Documents/report.pdf` |
| rename notes.txt to todo.txt | `mv notes.txt notes.txt` | `mv notes.txt todo.txt` |
| show me the text file | asks | `ls -p`, then `cat docs/notes.txt` (wrong folder) |
| unzip the zip file (there is none) | asks | `ls -p`, then `unzip data.zip` (invented) |

Both right: `print my disk usage`, `create directory blabla and make a git repo inside it`, `delete it` and `hi` (question), `open notes.txt in nano`, `how much memory is free`, `what is in the src folder`, `how big is this folder`. Both wrong: `convert notes.md to pdf with pandoc` -> `pandoc notes.md -o notes.md` (reads the manual, writes the wrong output name), `make a copy of the archive called backup.tar.gz`.

**The shipped package, end to end** (`dist/RESULTS.txt`; the binary in a sandbox, 8-bit weights, repair on): user 89.1 (82 of 92), user2 85.5 (59 of 69), dev 74.4, dev_v2 63.3, dev_here 73.3; same command as PyTorch in 979 of 1,006 compared; median 0.34 to 0.56 s per request, worst 1.9 s. Download 24,199,915 bytes (binary rebuilt once more without the paths of the build machine in it; the two hand-written sets checked again, same scores).

**Plan checklist in the prompt** (piped input, sandbox): `cd` kept between requests and a relative request after it works; `nano` is started; a question is asked for `delete it`; `rm` asks for a typed `y`. **Found there and fixed:** `find Documents/ -type f -exec /bin/rm {} \;` and `git rm main.py` asked only for Enter. The check now compares program names without their folder and treats `git rm`, `git restore`, `git branch -D` and `unlink` as destructive (5 new test cases). Also seen: `delete main.py` in a folder named `src` gives `git rm main.py` outside a repository (fails, changes nothing).

**Manual pages in training** (2 seeds, 6 epochs; test_docs / test_docs_unseen): all manual examples 51.6 / 39.1; a quarter of them 34.0 / 31.2; none 0.2 / 0.1; the other sets unchanged. The use of `man` is learned only from examples of it, and more of them still help.

**Causal against prefix attention** (v3, 6 epochs, d20; 2 and 3 seeds): causal 69.8 / 59.5 (dev / dev_v2), prefix 71.5 / 62.9. Prefix attention is worth 2 to 3 points.

**Release.** Public repository with the code, the results of every run and this log; release asset = the download plus the PyTorch checkpoint. Not published: the training data (54 examples contain the user name of the build machine in `ls -l` output; it needs an audit first), run logs (machine paths), the benchmark's task files.

## Tue 2026-12-15, 08:35: released; judged scores of the shipped model

Published: https://github.com/EzeLLM/n2b, release v0.1.0 (download 24,199,915 bytes, checkpoint, RESULTS.txt). Downloaded again from the release with the command of the README: same checksum as the local archive, and it answers on the host outside the sandbox.

**Judged acceptance, final-v5 (the shipped model)** (strict -> accepted, with repair): user 89.1 -> 91.3, user2 85.5 -> 87.0, dev_head 86.4 -> 92.9, dev_task 79.2 -> 92.4, dev 74.2 -> 85.6, dev_v2 63.2 -> 79.2. **NL2SH-ALFA replay (unofficial): 26.7% strict, 36.7% judged**, against 30.7 / 40.0 for final-v3 seed 0. With 300 tasks that difference is inside the noise of the set (about 5 points), but it points the same way as dev_v2: the here wave may cost a little on requests of other kinds. The second v5 seed (queued) is the check.

**`dev_here` for the other final models** (Tue 08:35): final-v3 seed 0 59.4, seed 1 55.8, final-v4 58.9, final-v5 71.8. The gain of the here wave on its own kind of request is 12 to 16 points, four times the spread between the models trained without it. This is the measurement behind shipping v5.
