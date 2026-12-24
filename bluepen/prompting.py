"""Loads the prompt templates in ``bluepen/prompts`` and fills their placeholders."""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

from . import STOP

_DIR = Path(__file__).parent / "prompts"


@cache
def template(name: str) -> str:
    return (_DIR / f"{name}.txt").read_text().strip()


def fill(name: str, **values: object) -> str:
    """Replace ``{name}`` placeholders in one pass.

    Values are inserted literally, so braces inside user text are never re-expanded.
    ``{{`` and ``}}`` in a template mean literal braces.
    """
    values.setdefault("stop_sentinel", STOP)

    def sub(match: re.Match) -> str:
        token = match.group(0)
        if token == "{{":
            return "{"
        if token == "}}":
            return "}"
        key = match.group(1)
        if key not in values:
            raise KeyError(f"prompt {name!r} needs {key!r}")
        return str(values[key])

    return re.sub(r"\{\{|\}\}|\{(\w+)\}", sub, template(name))


def render_history(turns, assistant: str = "Assistant", user: str = "User") -> str:
    if not turns:
        return "(no turns yet)"
    # One line per utterance, so a question containing "\nUser: ..." cannot forge a user turn.
    flat = lambda text: " ".join(text.split())
    return "\n".join(f"{assistant}: {flat(t.question)}\n{user}: {flat(t.answer)}" for t in turns)
