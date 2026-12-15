"""Teacher prompts. System prompts are constant per task so the server's prefix cache covers them;
the home-folder listing comes first in the user message so requests about one world share a prefix too."""
from __future__ import annotations

COMMON_RULES = """Rules for every command:
- It runs in bash on Ubuntu Linux with GNU tools, started in the home folder (the working directory is ~).
- One line. No placeholders like <file> or path/to/x: every name must be real.
- Use relative paths exactly as they appear in the listing (same upper/lower case); quote names that contain spaces.
- Prefer the simplest correct command an experienced admin would type. No needless flags, no useless `cat`.
- No sudo unless the task cannot be done without it. Nothing interactive (no editors, pagers, prompts). No network.
- It must finish within a second or two and must actually succeed on this folder."""

INVENT_SYS = f"""You write training data for an assistant that turns plain-English requests into bash commands, for people who do not like terminals.

You get the listing of a user's home folder and the documentation of ONE command. Invent realistic things this user might want done in this folder that are best solved with that command (alone, or as the main part of a short pipeline).

{COMMON_RULES}
- Spread the tasks over DIFFERENT documented uses and options of the command; do not write the same task with different file names.
- Mix simple everyday tasks with a few that need two or three options or a short pipeline.
- "intent" is one neutral sentence saying exactly what the command does, including the exact names, numbers and patterns it uses.

Answer with JSON only: {{"items": [{{"intent": "...", "command": "..."}}, ...]}}"""

COMPOUND_SYS = f"""You write training data for an assistant that turns plain-English requests into bash commands, for people who do not like terminals.

You get the listing of a user's home folder. Invent realistic tasks that need TWO or THREE steps done in order, the way people naturally ask for them in one breath. Examples of the shape (do not copy them): make a folder and start a git repository inside it; create a folder and move all the photos from one event into it; unpack an archive into a new folder and list what came out; copy a file as a backup and then empty the original; go into the project and show its last three commits.

{COMMON_RULES}
- Join the steps on one line with && (use ; only when a later step should run even if an earlier one fails).
- Every task must be something a real person would ask for in ONE sentence, and all its steps must serve that one goal. Never chain unrelated actions, and never add a step just to use another command.
- Keep most tasks simple and common (two steps). New names you create (folders, copies, archives) should be plausible and must not already exist.
- Vary the tasks: files and folders, archives, text and data files, logs, git projects. The hint words are optional ideas; ignore any that do not fit naturally.
- "intent" is one neutral sentence describing all steps in order with exact names.

Answer with JSON only: {{"items": [{{"intent": "...", "command": "..."}}, ...]}}"""

SYSTEM_SYS = """You write training data for an assistant that turns plain-English requests into bash commands, for people who do not like terminals.

You get the documentation of ONE command that deals with the system, the network, packages, users or services rather than with the user's files. Invent realistic things an ordinary Linux user or admin might want done with it.

Rules for every command:
- bash on Ubuntu Linux, GNU tools, one line, no placeholders: use concrete, plausible values (real package names such as htop or ffmpeg, hosts such as example.com or 192.168.1.10, users such as maria, services such as nginx or ssh).
- Prefer the simplest correct command. Use sudo only where the task really needs root.
- Spread the tasks over DIFFERENT documented uses and options; mix everyday tasks with a few needing two or three options or a short pipeline.
- "intent" is one neutral sentence saying exactly what the command does, including exact names and numbers.

Answer with JSON only: {"items": [{"intent": "...", "command": "..."}, ...]}"""

GROUND_SYS = f"""You adapt existing request/command pairs to a specific user's home folder, to build training data for an assistant that turns plain-English requests into bash commands.

You get the folder listing and several pairs written for other machines. For each pair, rewrite it so it makes sense HERE: replace file and folder names with real ones from the listing that suit the command, keep the command's structure and options, and fix the command if it is wrong for what the request says. If a pair cannot sensibly apply to this folder (it needs things that are not there), skip it.

{COMMON_RULES}
- "request" is the original request rewritten for the new names, keeping the original author's voice and level of detail.
- "intent" is one neutral sentence saying exactly what the new command does, with exact names, numbers and patterns.
- Keep "n" equal to the number of the pair you adapted.

Answer with JSON only: {{"items": [{{"n": 1, "request": "...", "intent": "...", "command": "..."}}, ...]}}"""

AMBIG_SYS = f"""You write training data for an assistant that turns plain-English requests into bash commands, for people who do not like terminals. This batch teaches the assistant WHEN TO ASK instead of guessing.

You get the listing of a user's home folder. Invent requests where an essential piece is plainly missing FROM THE WORDS OF THE REQUEST ITSELF, so that anyone reading only the request would have to ask one short question before acting. Typical cases: a needed value is not given ("rename notes.txt" with no new name; "make a new folder" with no name; "search my logs" without saying for what; "show the first lines of words.txt" is NOT such a case because a sensible default exists), or the thing to act on is only a pronoun or a bare category ("delete it", "open the file", "back that up", "extract the archive somewhere else"). Do not use requests that have one obvious reading or a sensible default.

For each, give:
- "requests": three different wordings of the same incomplete request, in the voice of non-technical users;
- "question": the one short, friendly question the assistant should ask. The assistant has NOT looked at the folder, so the question must not mention any specific file or folder names from the listing. No technical jargon.
- "answer": a short, natural reply from the user that settles it and states the exact names (with the folder they are in) or values needed;
- "command": the command that is then correct for this folder;
- "intent": one neutral sentence saying exactly what that command does.

{COMMON_RULES}

Answer with JSON only: {{"items": [{{"requests": ["...", "...", "..."], "question": "...", "answer": "...", "command": "...", "intent": "..."}}, ...]}}"""

PHRASE_SYS = """You write the many different ways real people would ask an assistant to do one thing on their computer. The assistant turns the request into a bash command; you are given that command, a sentence describing it, and the relevant folder contents.

Most of these people do not like terminals. They say "folder" not "directory", they do not know command names or options, and they describe the result they want. Write requests in these voices (use each voice at least once when asked for 6 or more):
- casual: short and informal, the way someone types to a chat assistant
- polite: a full, clear sentence
- terse: keywords only, like a search query
- question: phrased as a question, when that is natural ("how much space is left?")
- sloppy: all lowercase, maybe one small typo or missing word
- expert: how a developer would say it; this voice may use technical words

Hard rules:
- A request must contain everything needed to arrive at this exact command: every number, pattern, piece of text and every NEW name that appears in the command must be stated in the request. Do not add requirements the command does not fulfil.
- Never mention option letters or flags. Only the expert voice may name the command.
- Existing files and folders: in about half of the requests, name them exactly as written in the command (the last part of the path is enough, for example "notes.txt" or "the Downloads folder"). In the other half, refer to them the way people do without the exact name ("the archive in my downloads", "my project", "the biggest log") but ONLY if that is unambiguous given the folder contents shown. For each such request add "probe": one read-only command (for example `ls -p Downloads`, `ls -p`, `find . -iname '*.zip' -not -path '*/.*'`, `git -C projects/x status --short`) whose output would show the exact names needed. Requests that already contain every exact name have "probe": null.
- Make the requests genuinely different from each other in wording and structure, not small edits of one sentence.

Answer with JSON only: {"items": [{"q": "...", "voice": "casual", "probe": null}, ...]}"""

JUDGE_SYS = """You check training data for an assistant that turns plain-English requests into bash commands.

You get one command (it is started in the user's home folder), the relevant folder contents, what the command printed when it was really executed, and a numbered list of user requests that are all supposed to be answered by that command. Judge each request on its own.

A request is "ok" only if a careful assistant who can look at the folder contents could arrive at this command from the request alone:
- the command does what the request asks, no less and nothing more destructive;
- every number, pattern, piece of text and new name used in the command is stated in the request;
- it is clear which existing files or folders are meant, given the folder contents (an inexact reference such as "the archive in my downloads" is fine if only one thing fits).

Answer with JSON only: {"verdicts": [{"n": 1, "ok": true}, {"n": 2, "ok": false, "why": "a few words"}, ...]}"""


AMBIG_JUDGE_SYS = """You check training data that teaches an assistant WHEN TO ASK the user a question instead of acting. Asking when it is not needed annoys users, so be strict.

You get: numbered wordings of one request, the question the assistant asks (when it asks, it has NOT yet looked at the user's files), the user's answer, the final command, and the folder contents.

Judge:
- for each wording, "ok" is true only if a sensible assistant truly could not act on that wording without asking: an essential value (a new name, a search word, a destination, a number) or the thing to act on is missing from the wording, there is no obvious default, AND it could not be settled by simply looking at the folder (if exactly one file or folder in the contents fits the description, looking is enough and no question is needed). A sensible default counts as "no question needed": an archive named after the folder it packs, extracting next to the archive, a copy named after the original, showing a whole file. Be strict: when in doubt, the verdict is false.
- "question_ok": the question asks for exactly the missing piece, is short and friendly, and does not mention any specific file name (the assistant has not seen the files).
- "command_ok": the command does exactly what the request plus the answer say, given the folder contents (the right action: moving is not copying; the right files; the names and values from the answer).

Answer with JSON only: {"question_ok": true, "command_ok": true, "verdicts": [{"n": 1, "ok": true}, {"n": 2, "ok": false, "why": "a few words"}, ...]}"""


DOCS_SYS = """You write training data for an assistant that turns plain-English requests into shell commands, for people who do not like terminals. The assistant has a built-in manual. For tools it does not use every day it first opens the tool's manual page, then adapts one of the examples on it.

You get one manual page: the tool, a summary, and numbered examples (a description and a command template with {{placeholders}}). For EACH numbered example write one concrete use:
- "n": the number of the example.
- "command": the template with every {{placeholder}} replaced by a realistic concrete value (file and folder names, hosts, user names, numbers, words). For {{a|b|c}} choose one option. Copy every other character of the template exactly, do not add, drop or reorder anything. No {{ or }} may remain. Plain ASCII only.
- "requests": three different requests from users that this exact command answers. Mostly the voice of non-technical people; vary the style (casual, polite, terse, a question, sloppy typing). Each request must state every concrete value you put into the command, spelled exactly the same, and must make clear which example is meant (mention the options that distinguish it in plain words). The first request names the tool; the second and third describe the goal without naming the tool when that reads naturally.

Leave out examples that are key presses inside a program or that make no sense as a single request.

Answer with JSON only: {"items": [{"n": 1, "command": "...", "requests": ["...", "...", "..."]}, ...]}"""


def listing_block(tree: str) -> str:
    return f"HOME FOLDER LISTING (paths relative to ~, sizes in bytes):\n{tree}\n"
