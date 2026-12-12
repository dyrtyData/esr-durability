"""Turn a judged loop sample into a two-segment training record (the ESR repo's masked format).

{"segments": [{"label": false, "text": <chat prompt + any off-topic prefix>},
              {"label": true,  "text": <trained text> + "<|eot_id|>" if the generation finished}]}

The restart boundary must be found verbatim in the response: we locate the judge's second attempt text in the
response, then move the boundary back to the start of the sentence holding the nearest restart cue, so the trained
segment begins at the restart phrase ("Wait, that's not right...") as in the authors' data.
"""

from __future__ import annotations

import re

from .judge import RESTART_CUE

EOT = "<|eot_id|>"
_SENT_START = re.compile(r"[.!?\n]\s*")


def chat_prefix(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True)


def locate_attempt(response: str, attempt_text: str, min_prefix: int = 40) -> int | None:
    """Start index of attempt_text in response: exact match, else exact match of its first `min_prefix`+ chars."""
    t = attempt_text.strip()
    if not t:
        return None
    i = response.find(t)
    if i >= 0:
        return i
    for n in (200, 120, 80, min_prefix):
        if len(t) > n:
            i = response.find(t[:n])
            if i >= 0:
                return i
    return None


def restart_boundary(response: str, attempts: list[dict], which: str = "first_restart", lookback: int = 300) -> int | None:
    """Index where the trained segment starts, or None when the boundary is not found verbatim."""
    if len(attempts) < 2:
        return None
    target = attempts[1] if which == "first_restart" else attempts[-1]
    start = locate_attempt(response, target["attempt_text"])
    if start is None or start == 0:
        return None
    # If the restart cue sits just before the located attempt (judge put it in the previous attempt),
    # move the boundary back to the start of the sentence that contains the cue.
    window_start = max(0, start - lookback)
    window = response[window_start:start + 1]
    cues = list(RESTART_CUE.finditer(window))
    if cues:
        cue_abs = window_start + cues[-1].start()
        if cue_abs < start:
            ends = [m.end() for m in _SENT_START.finditer(response, 0, cue_abs)]
            sent_start = ends[-1] if ends else 0
            if sent_start > 0:
                return sent_start
    return start


def make_record(tokenizer, prompt: str, response: str, finished: bool, boundary: int | None) -> dict:
    prefix = chat_prefix(tokenizer, prompt)
    if boundary is None:
        context, target = prefix, response
    else:
        context, target = prefix + response[:boundary], response[boundary:]
    return {"segments": [{"label": False, "text": context},
                         {"label": True, "text": target + (EOT if finished else "")}]}
