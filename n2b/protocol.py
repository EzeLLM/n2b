"""The wire format between harness and model. One place, shared by data building, training and eval.

A trajectory is a request followed by model actions; tool actions are answered by the harness:

    <|q|> extract the archive here
    <|look|> ls -p <|end|>   <|obs|> data.tar.gz notes.txt src/
    <|chg|> tar -xzf data.tar.gz <|end|>

Model actions:  <|look|> read-only probe        -> harness answers <|obs|> output
                <|man|>  tool name              -> harness answers <|obs|> its manual page (examples that fit the request)
                <|ask|>  question to the user   -> harness answers <|a|> the user's reply
                <|run|>  final command that only reads   (harness runs it straight away)
                <|chg|>  final command that changes things (harness asks before running)
"""
from __future__ import annotations

Q, LOOK, MAN, ASK, OBS, ANS, RUN, CHG, END, PAD = (
    "<|q|>", "<|look|>", "<|man|>", "<|ask|>", "<|obs|>", "<|a|>", "<|run|>", "<|chg|>", "<|end|>", "<|pad|>")
SPECIALS = [Q, LOOK, MAN, ASK, OBS, ANS, RUN, CHG, END, PAD]
ACTIONS = {"look": LOOK, "man": MAN, "ask": ASK, "run": RUN, "chg": CHG}
REPLY = {"look": OBS, "man": OBS, "ask": ANS}
FINAL = ("run", "chg")

MAX_OBS_CHARS = 600
MAX_OBS_LINES = 30
MAX_STEPS = 4  # model actions per request, the final one included
NOTHING = "nothing found"   # reply to a probe that ran fine and printed nothing
PROBE_FAILED = "error"      # reply to a probe that is not allowed or failed


def clip_obs(text: str) -> str:
    """What the model is shown of a tool result."""
    lines = text.strip("\n").splitlines()[:MAX_OBS_LINES]
    out = "\n".join(lines)
    return out[:MAX_OBS_CHARS]


def pairs(q: str, steps: list[dict]) -> list[tuple[str, str]]:
    """Expand a trajectory into (context, target) training pairs, one per model action.

    steps: [{"t": "look", "arg": "ls -p", "obs": "..."}, ..., {"t": "run", "arg": "df -h"}]
    """
    ctx, out = Q + q, []
    for s in steps:
        tgt = ACTIONS[s["t"]] + s["arg"] + END
        out.append((ctx, tgt))
        ctx += tgt
        if s["t"] in REPLY:
            ctx += REPLY[s["t"]] + clip_obs(s.get("obs", ""))
    return out
