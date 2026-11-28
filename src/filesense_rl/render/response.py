"""Parse a one-shot response: a bash script, or a clarifying question.

Rules (the prompt states the contract; these are the details):
- The script is the first fenced block labeled bash, sh, or shell; failing that, the first
  unlabeled block. Other blocks are ignored.
- A reply with no fenced block at all whose text contains "?" is a clarifying question.
  Anything else without a script (an empty block, only non-shell blocks) is a no-op.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_FENCE = re.compile(r"^[ \t]*```[ \t]*([\w+-]*)[ \t]*\n(.*?)^[ \t]*```[ \t]*$", re.M | re.S)
_SCRIPT_LANGS = {"bash", "sh", "shell"}


@dataclass(frozen=True)
class Response:
    script: str | None  # the script to run, or None
    prose: str  # the text outside code blocks
    fenced: bool = False  # the reply has at least one fenced code block

    @property
    def asks_question(self) -> bool:
        return not self.fenced and "?" in self.prose


def parse_response(text: str) -> Response:
    blocks = [(m.group(1).lower(), m.group(2), m.span()) for m in _FENCE.finditer(text)]
    chosen = next((b for b in blocks if b[0] in _SCRIPT_LANGS), None)
    if chosen is None:
        chosen = next((b for b in blocks if b[0] == ""), None)
    prose = text
    for _lang, _body, (start, end) in reversed(blocks):
        prose = prose[:start] + prose[end:]
    script = chosen[1] if chosen is not None else None
    if script is not None and not script.strip():
        script = None
    return Response(script=script, prose=prose.strip(), fenced=bool(blocks))


def script_response(script: str) -> str:
    """Format a script the way a model should reply with it (used by oracle solvers)."""
    body = script if script.endswith("\n") else script + "\n"
    return f"```bash\n{body}```\n"
