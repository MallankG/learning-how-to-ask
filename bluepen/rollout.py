"""Multi-turn interaction between a policy and simulated users (paper section 2.1)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from .llm import ChatLLM, LLMError, parallel
from .policy import Policy, classify_turn
from .schema import Controls, Instance, Rollout, Turn
from .tasks import get_task

log = logging.getLogger(__name__)


@dataclass
class RolloutConfig:
    max_turns: int = 20
    max_new_tokens: int = 128
    token_budget: int = 4096
    temperature: float = 0.7
    workers: int = 64
    cap_penalty: float = 0.20


def shaped_reward(score: float, n_turns: int, violation: bool, cap: int = 20, cap_penalty: float = 0.20) -> float:
    """Section 4.2: length penalty after turn 12, cap penalty, and zero for a protocol violation."""
    if violation:
        return 0.0
    return score - min(0.02 * max(n_turns - 12, 0), 0.16) - cap_penalty * (n_turns >= cap)


Proposer = Callable[[list[Rollout]], list[list[int]]]


def default_proposer(policy: Policy, cfg: RolloutConfig) -> Proposer:
    def propose(active: list[Rollout]) -> list[list[int]]:
        prompts = [policy.encode(get_task(r.instance.task).policy_messages(r.instance, r.turns)) for r in active]
        return policy.generate(prompts, cfg.max_new_tokens, cfg.temperature)

    return propose


def step(rollouts: list[Rollout], proposer: Proposer, policy: Policy, user, cfg: RolloutConfig, seed: int) -> None:
    """Advance every active conversation by one model turn and one user reply."""
    active = [r for r in rollouts if r.status == "active"]
    asking: list[tuple[Rollout, str, list[int]]] = []
    for r, ids in zip(active, proposer(active)):
        text = policy.decode(ids)
        kind = classify_turn(text)
        if kind == "question":
            asking.append((r, text, ids))
        else:
            r.final_ids, r.final_text = ids, text
            r.status = "stopped" if kind == "stop" else "violation"

    def answer(item) -> Turn:
        r, text, _ = item
        # Offset by position so repeated conversations with one user do not share simulator noise.
        return user.reply(r.instance, r.controls, r.turns, text, seed=seed + r.metrics.get("_g", 0))

    for (r, _, ids), turn in zip(asking, parallel(answer, asking, cfg.workers)):
        if isinstance(turn, LLMError):
            log.warning("simulator failed for %s: %s", r.instance.uid, turn)
            r.status = "failed"
            continue
        turn.question_ids = ids
        r.turns.append(turn)
        if r.n_turns >= cfg.max_turns or sum(len(t.question_ids) for t in r.turns) >= cfg.token_budget:
            r.status = "cap"


def score(rollouts: list[Rollout], judge: ChatLLM, cfg: RolloutConfig) -> None:
    def one(r: Rollout):
        return get_task(r.instance.task).evaluate_turns(judge, r.instance, r.turns)

    todo = [r for r in rollouts if r.status != "failed"]
    for r, res in zip(todo, parallel(one, todo, cfg.workers)):
        if isinstance(res, LLMError):
            log.warning("evaluator failed for %s: %s", r.instance.uid, res)
            r.status = "failed"
            continue
        r.score, metrics = res
        r.metrics.update(metrics)
        r.reward = shaped_reward(r.score, r.n_turns, r.status == "violation", cfg.max_turns, cfg.cap_penalty)


def collect(policy: Policy, user, judge: ChatLLM, jobs: list[tuple[Instance, Controls]], cfg: RolloutConfig,
            seed: int, proposer: Proposer | None = None) -> list[Rollout]:
    """Run one conversation per job to completion, then score each transcript."""
    rollouts = [Rollout(inst, controls, metrics={"_g": g}) for g, (inst, controls) in enumerate(jobs)]
    proposer = proposer or default_proposer(policy, cfg)
    while any(r.status == "active" for r in rollouts):
        step(rollouts, proposer, policy, user, cfg, seed)
    score(rollouts, judge, cfg)
    for r in rollouts:
        r.metrics.pop("_g", None)
    return rollouts
