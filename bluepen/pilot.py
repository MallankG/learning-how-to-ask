"""Pilot-study scoring (appendix G.3): predict a participant's book ratings from one conversation.

This module only scores collected data. The study itself needs real participants.
"""

from __future__ import annotations

import re

import numpy as np
from scipy import stats as sps

from .llm import ChatLLM, LLMError
from .prompting import render_history
from .schema import Turn
from .stats import paired_t

# The paper describes this evaluator but does not print its prompt, so the wording is ours.
RATING_SYSTEM = (
    "You predict how much a reader would like a book. Use only the observable reader interview and the "
    "displayed book information. Answer with exactly one integer from 1 (would strongly dislike) to 5 "
    "(would love), and nothing else.")
RATING_USER = """### OBSERVABLE READER INTERVIEW
{conversation}
### BOOK
Title: {title}
Author: {author}
Publication year: {year}
Genres: {genres}
Description: {description}
### REQUIRED OUTPUT
One integer from 1 to 5."""


def predict_rating(llm: ChatLLM, turns: list[Turn], book: dict, attempts: int = 3) -> int:
    user = RATING_USER.format(
        conversation=render_history(turns, "Interviewer", "Reader"), title=book["title"],
        author=book.get("author", ""), year=book.get("year", ""),
        genres=", ".join(book.get("genres", [])), description=book.get("description", ""))
    messages = [{"role": "system", "content": RATING_SYSTEM}, {"role": "user", "content": user}]
    for _ in range(attempts):
        match = re.fullmatch(r"\s*([1-5])\.?\s*", llm.chat(messages, temperature=0.0, max_tokens=5))
        if match:
            return int(match.group(1))
    raise LLMError("no valid rating")


def participant_metrics(predicted, actual) -> dict[str, float]:
    p, a = np.asarray(predicted, float), np.asarray(actual, float)
    err = np.abs(p - a)
    constant = np.ptp(p) == 0 or np.ptp(a) == 0  # rank correlation is undefined
    return {"mae": float(err.mean()), "rmse": float(np.sqrt((err**2).mean())),
            "exact": float((err == 0).mean()), "within_one": float((err <= 1).mean()),
            "spearman": float("nan") if constant else float(sps.spearmanr(p, a).statistic)}


def macro(per_participant: list[dict[str, float]]) -> dict[str, float]:
    """Every participant counts equally. Undefined correlations are skipped."""
    out = {}
    for k in per_participant[0]:
        v = np.array([m[k] for m in per_participant])
        out[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    return out


def compare_conditions(pred_a: dict[str, list], pred_b: dict[str, list], actual: dict[str, list]) -> dict:
    """``{participant: ratings}`` for two systems. The test is a - b on participant-level MAE."""
    people = sorted(actual)
    a = [participant_metrics(pred_a[p], actual[p]) for p in people]
    b = [participant_metrics(pred_b[p], actual[p]) for p in people]
    return {"a": macro(a), "b": macro(b),
            "mae_test": paired_t([m["mae"] for m in a], [m["mae"] for m in b], "two-sided")}
