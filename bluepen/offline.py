"""Offline baselines: SFT, DPO and off-policy SDPO (paper section 4.1)."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from . import losses
from .backends import make_backend
from .config import Config
from .data import load
from .optim import MasterAdamW
from .policy import Policy, Sample, microbatches, pack, pack_length
from .rollout import collect
from .schema import Rollout
from .simulator import assign_controls
from .tasks import get_task
from .train import make_policy, rollout_config

log = logging.getLogger(__name__)

# Ours: the paper says only that the teacher "additionally receives this observed user response".
RESPONSE_TEACHER = ("### OBSERVED USER REPLY (teacher-only)\nThe user will answer the next question with:\n{answer}\n"
                    "Use this only to judge which question to ask. Never reveal or quote it.")


def turn_samples(policy: Policy, r: Rollout) -> list[Sample]:
    task = get_task(r.instance.task)
    turns = [(t, x.question_ids) for t, x in enumerate(r.turns)] + [(r.n_turns, r.final_ids)]
    return [Sample(policy.encode(task.policy_messages(r.instance, r.turns[:t])), ids) for t, ids in turns if ids]


def select(groups: list[list[Rollout]], n_rejected: int = 3) -> list[tuple[Rollout, list[Rollout]]]:
    """Best conversation per user, with the lowest-reward ones as rejected partners."""
    out = []
    for group in groups:
        ranked = sorted((r for r in group if r.valid and r.n_turns), key=lambda r: r.reward, reverse=True)
        if ranked:
            best = ranked[0]
            out.append((best, [r for r in ranked[1:][-n_rejected:] if r.reward < best.reward]))
    return out


def sample_conversations(cfg: Config, policy: Policy) -> list[list[Rollout]]:
    user, judge = make_backend(cfg)
    users = load(Path(cfg.data_dir) / "train.jsonl")[: cfg.extra.get("offline_users")]
    jobs = [(x, assign_controls(cfg.seed, x.uid, "offline", cfg.cooperative))
            for x in users for _ in range(cfg.offline_samples)]
    rcfg, done = rollout_config(cfg), []
    chunk = cfg.offline_samples * max(1, 256 // cfg.offline_samples)
    for s in range(0, len(jobs), chunk):
        done += collect(policy, user, judge, jobs[s:s + chunk], rcfg, cfg.seed + s)
        log.info("offline conversations %d/%d", len(done), len(jobs))
    return [done[g:g + cfg.offline_samples] for g in range(0, len(done), cfg.offline_samples)]


def _logp_sum(policy, samples, cfg, grad: bool):
    """Summed log-probability of all model turns of one conversation."""
    total = 0.0
    with torch.set_grad_enabled(grad):
        for batch in microbatches(pack(samples), cfg.micro_batch, cfg.micro_tokens, pack_length):
            total = total + sum(x.sum() for x in policy.response_logps(batch))
    return total


def train_offline(cfg: Config, groups: list[list[Rollout]] | None = None) -> Path:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    torch.manual_seed(cfg.seed)
    policy = make_policy(cfg)
    pairs = select(groups or sample_conversations(cfg, policy))
    if cfg.method == "dpo":
        items = [(c, r) for c, rs in pairs for r in rs]
        # Reference log-ratios come from the untouched initial model, before any update.
        with torch.no_grad():
            ref = {id(r): float(_logp_sum(policy, turn_samples(policy, r), cfg, False))
                   for r in {id(x): x for p in items for x in p}.values()}
    else:
        items = [c for c, _ in pairs]
    opt = MasterAdamW(policy.model.parameters(), cfg.offline_lr, cfg.weight_decay, grad_clip=cfg.grad_clip)
    rng = random.Random(cfg.seed)
    log_file = open(out / "metrics.jsonl", "w")
    step = 0
    for epoch in range(cfg.offline_epochs):
        rng.shuffle(items)
        for s in range(0, len(items), cfg.offline_batch):
            batch, value = items[s:s + cfg.offline_batch], 0.0
            if cfg.method == "sft":
                samples = [x for r in batch for x in turn_samples(policy, r)]
                n = sum(len(x.response) for x in samples)
                for mb in microbatches(pack(samples), cfg.micro_batch, cfg.micro_tokens, pack_length):
                    loss = -sum(x.sum() for x in policy.response_logps(mb)) / n
                    loss.backward()
                    value += float(loss.detach())
            elif cfg.method == "dpo":
                for chosen, rejected in batch:
                    value += _dpo_backward(policy, chosen, rejected, ref, cfg) / len(batch)
            elif cfg.method == "sdpo_offpolicy":
                value = _sdpo_backward(policy, batch, cfg)
            else:
                raise ValueError(f"unknown offline method {cfg.method!r}")
            norm = opt.step()
            step += 1
            log_file.write(json.dumps({"step": step, "epoch": epoch, "loss": value, "grad_norm": norm}) + "\n")
            log_file.flush()
    policy.save(str(out / "final"))
    log_file.close()
    return out / "final"


def _dpo_backward(policy, chosen, rejected, ref, cfg) -> float:
    """Conversation-level DPO. Two passes keep memory at one micro-batch."""
    cs, rs = turn_samples(policy, chosen), turn_samples(policy, rejected)
    lc, lr = float(_logp_sum(policy, cs, cfg, False)), float(_logp_sum(policy, rs, cfg, False))
    margin = cfg.dpo_beta * ((lc - ref[id(chosen)]) - (lr - ref[id(rejected)]))
    # d loss / d log p = -beta * sigmoid(-margin) for chosen, and the opposite sign for rejected.
    g = cfg.dpo_beta * float(torch.sigmoid(torch.tensor(-margin))) / cfg.offline_batch
    for samples, sign in ((cs, -1.0), (rs, 1.0)):
        for mb in microbatches(pack(samples), cfg.micro_batch, cfg.micro_tokens, pack_length):
            (sign * g * sum(x.sum() for x in policy.response_logps(mb))).backward()
    return float(-F.logsigmoid(torch.tensor(margin)))


def _sdpo_backward(policy, batch, cfg) -> float:
    """Distil from a self-teacher that sees the user's actual next reply."""
    jobs = []
    for r in batch:
        task = get_task(r.instance.task)
        for t, turn in enumerate(r.turns):
            n = policy.content_length(turn.question_ids)
            if n:
                msgs = task.policy_messages(r.instance, r.turns[:t])
                teacher = msgs + [{"role": "system", "content": RESPONSE_TEACHER.format(answer=turn.answer)}]
                ids = turn.question_ids[:n]
                jobs.append((Sample(policy.encode(msgs), ids), Sample(policy.encode(teacher), ids),
                             1.0 / (len(batch) * r.n_turns * n)))
    value = 0.0
    for mb in microbatches(jobs, cfg.micro_batch, cfg.micro_tokens, lambda j: len(j[1].prompt) + len(j[1].response)):
        with torch.no_grad():
            targets = [losses.teacher_target(x, cfg.top_k) for x in policy.response_logits([j[1] for j in mb])]
        loss = sum(j[2] * losses.distill_loss(x, *t).sum()
                   for j, x, t in zip(mb, policy.response_logits([j[0] for j in mb]), targets))
        loss.backward()
        value += float(loss.detach())
    return value
