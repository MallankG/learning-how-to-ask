"""Builds the frozen user simulator and downstream evaluator from a config."""

from __future__ import annotations

import os

from .config import Config
from .llm import OpenAIChat


def make_backend(cfg: Config):
    """Returns (user, judge). ``judge`` also serves as the annotator when it is a real LLM."""
    if cfg.backend == "scripted":
        if cfg.task != "exercise":
            raise ValueError("the scripted backend only covers the exercise task")
        from .scripted import ScriptedJudge, ScriptedUser

        return ScriptedUser(), ScriptedJudge()
    if cfg.backend == "openai":
        from .simulator import LLMUser, TwoStepUser

        llm = OpenAIChat(cfg.llm_url, cfg.llm_model, os.environ.get(cfg.llm_key_env, "EMPTY"))
        return (TwoStepUser if cfg.two_step_user else LLMUser)(llm, cfg.sim_temperature), llm
    raise ValueError(f"unknown backend {cfg.backend!r}")
