"""The three tasks. Each module exposes the same small interface."""

from . import bookrec, exercise, mediq

TASKS = {"exercise": exercise, "mediq": mediq, "bookrec": bookrec}


def get_task(name: str):
    return TASKS[name]
