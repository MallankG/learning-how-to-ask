"""Held-out evaluation (Table 1) and the stopping intervention (Figure 3)."""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
from pathlib import Path

import torch

from . import STOP
from .backends import make_backend
from .config import Config
from .data import load, read_jsonl, write_jsonl
from .llm import LLMError, parallel
from .policy import Policy, classify_turn
from .prompted import PROPOSERS
from .rollout import collect, score, step
from .schema import Controls, Rollout, Turn
from .simulator import assign_controls
from .tasks import get_task
from .train import make_policy, rollout_config, rollout_stats

log = logging.getLogger(__name__)


def test_users(cfg: Config):
    return load(Path(cfg.data_dir) / "test.jsonl", cfg.eval_users)


def evaluate(cfg: Config, method: str, checkpoint: str | None, eval_dir: str | Path,
             policy: Policy | None = None) -> list[dict]:
    """Five runs per test user. Controls depend on (seed, user, run) but never on the method."""
    user, judge = make_backend(cfg)
    users, rcfg, out = test_users(cfg), rollout_config(cfg), Path(eval_dir) / method
    if method == "oracle":
        return _oracle(cfg, users, judge, out)
    policy = policy or make_policy(cfg, trainable=False, checkpoint=checkpoint)
    make = PROPOSERS.get(method)
    summaries = []
    for run in range(cfg.eval_runs):
        torch.manual_seed(cfg.seed + run)
        jobs = [(x, assign_controls(cfg.seed, x.uid, f"run{run}", cfg.cooperative)) for x in users]
        rollouts = collect(policy, user, judge, jobs, rcfg, cfg.seed + 7919 * run,
                           make(policy, rcfg) if make else None)
        write_jsonl(out / f"run{run}.jsonl", (r.record(method=method, run=run, task=cfg.task) for r in rollouts))
        summaries.append(rollout_stats(rollouts))
        log.info("%s run %d: %s", method, run, json.dumps(summaries[-1]))
    return summaries


def _oracle(cfg, users, judge, out: Path) -> list[dict]:
    task, summaries = get_task(cfg.task), []
    for run in range(cfg.eval_runs):
        rows = []
        for x, res in zip(users, parallel(lambda u: task.evaluate_oracle(judge, u), users, cfg.workers)):
            ok = not isinstance(res, LLMError)
            rows.append({"uid": x.uid, "turns": [], "status": "stopped" if ok else "failed",
                         "score": res[0] if ok else None, "metrics": res[1] if ok else {}, "reward": None,
                         "n_turns": None, "method": "oracle", "run": run, "task": cfg.task})
        write_jsonl(out / f"run{run}.jsonl", rows)
        good = [r["score"] for r in rows if r["score"] is not None]
        summaries.append({"score": sum(good) / max(1, len(good))})
    return summaries


FORCE = ("\n\n### CONTINUE\nThe interview is not over. Ask one more concise, useful question that has not been asked. "
         f"Do not output {STOP}.")


def _forced_proposer(policy: Policy, cfg, attempts: int = 4):
    def propose(active):
        out: list = [None] * len(active)
        for _ in range(attempts):
            todo = [i for i, x in enumerate(out) if x is None]
            if not todo:
                break
            prompts = []
            for i in todo:
                msgs = get_task(active[i].instance.task).policy_messages(active[i].instance, active[i].turns)
                msgs[-1] = {**msgs[-1], "content": msgs[-1]["content"] + FORCE}
                prompts.append(policy.encode(msgs))
            for i, ids in zip(todo, policy.generate(prompts, cfg.max_new_tokens, cfg.temperature)):
                if classify_turn(policy.decode(ids)) == "question":
                    out[i] = ids
        # A model that refuses to continue keeps its stop turn and is dropped from Q+1 / Q+2.
        return [x if x is not None else policy.tok(STOP)["input_ids"] for x in out]

    return propose


def stopping_study(cfg: Config, method: str, checkpoint: str | None, eval_dir: str | Path,
                   policy: Policy | None = None, runs: int = 1) -> dict:
    """Score prefixes at Q-2, Q-1, Q and forced continuations at Q+1, Q+2.

    Every offset is compared with Q on the same conversations. Only voluntary stops count.
    """
    user, judge = make_backend(cfg)
    policy = policy or make_policy(cfg, trainable=False, checkpoint=checkpoint)
    rcfg, users = rollout_config(cfg), {x.uid: x for x in test_users(cfg)}
    base: list[Rollout] = []
    for run in range(runs):
        for row in read_jsonl(Path(eval_dir) / method / f"run{run}.jsonl"):
            if row["status"] == "stopped" and row["n_turns"] >= 1 and row["uid"] in users:
                turns = [Turn(t["question"], t["answer"]) for t in row["turns"]]
                base.append(Rollout(users[row["uid"]], Controls(**row["controls"]), turns, status="stopped",
                                    score=row["score"]))
    result = {"method": method, "n": len(base), "offsets": {}}

    def compare(offset: int, items: list[Rollout], refs: list[Rollout]) -> None:
        pairs = [(a.score, b.score) for a, b in zip(items, refs) if a.score is not None]
        if pairs:
            a, b = (sum(x) / len(pairs) for x in zip(*pairs))
            result["offsets"][str(offset)] = {"score": a, "score_at_stop": b, "n": len(pairs),
                                              "change_pct": 100 * (a - b) / b}

    for back in (2, 1):
        kept = [r for r in base if r.n_turns >= back]
        cut = [Rollout(r.instance, r.controls, r.turns[: r.n_turns - back], status="stopped") for r in kept]
        score(cut, judge, rcfg)
        compare(-back, cut, kept)
    compare(0, base, base)
    live = [copy.deepcopy(r) for r in base]
    refs = base
    torch.manual_seed(cfg.seed)
    # Room for the two extra turns even when the natural stop came near the cap.
    fcfg = dataclasses.replace(rcfg, max_turns=rcfg.max_turns + 5)
    for ahead in (1, 2):
        for r in live:
            r.status, r.score = "active", None
        step(live, _forced_proposer(policy, rcfg), policy, user, fcfg, cfg.seed + ahead)
        kept = [(r, b) for r, b in zip(live, refs) if r.status in ("active", "cap")]
        live, refs = [r for r, _ in kept], [b for _, b in kept]
        score(live, judge, rcfg)
        compare(ahead, live, refs)
    path = Path(eval_dir) / "stopping" / f"{method}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    return result
