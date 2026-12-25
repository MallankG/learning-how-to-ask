"""Online training: BluePen, GRPO and the Table 2 ablations (Algorithm 1)."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

from . import losses
from .backends import make_backend
from .config import Config
from .critique import VARIANTS, teacher_messages, write_critiques
from .data import load, write_jsonl
from .optim import MasterAdamW
from .policy import Policy, Sample, flatten, microbatches, pack, pack_length, release_memory
from .rollout import RolloutConfig, collect
from .schema import Rollout
from .simulator import assign_controls
from .tasks import get_task

log = logging.getLogger(__name__)


@dataclass
class TurnExample(Sample):
    """One generated model turn with everything both losses need."""

    advantage: float = 0.0
    use_grpo: bool = True
    # Distillation target for the first len(index) response tokens.
    index: torch.Tensor | None = None
    teacher_logp: torch.Tensor | None = None
    weight: float = 0.0


def rollout_config(cfg: Config) -> RolloutConfig:
    return RolloutConfig(cfg.max_turns, cfg.max_new_tokens, cfg.token_budget, cfg.temperature, cfg.workers,
                         cfg.cap_penalty)


def make_policy(cfg: Config, trainable: bool = True, checkpoint: str | None = None) -> Policy:
    return Policy(cfg.model, cfg.device, cfg.dtype, cfg.gen_batch, cfg.lora, checkpoint, trainable,
                  cfg.gradient_checkpointing and trainable, cfg.amp)


def build_examples(policy: Policy, groups: list[list[Rollout]]) -> tuple[list[TurnExample], dict]:
    """Turn conversations into per-turn examples with group-relative advantages."""
    examples, where = [], {}
    flat = 0
    for group in groups:
        adv = losses.group_advantages([r.reward if r.valid else None for r in group])
        for r, a in zip(group, adv):
            if r.valid:  # technical failures leave both losses
                task = get_task(r.instance.task)
                for t in range(r.n_turns + bool(r.final_ids)):
                    ids = r.turns[t].question_ids if t < r.n_turns else r.final_ids
                    if ids:
                        where[(flat, t)] = len(examples)
                        examples.append(TurnExample(
                            policy.encode(task.policy_messages(r.instance, r.turns[:t])), ids, a))
            flat += 1
    return examples, where


@torch.no_grad()
def attach_teacher(policy: Policy, rollouts: list[Rollout], examples: list[TurnExample], where: dict,
                   cfg: Config, variant: str) -> dict:
    """Critique every question, score it under the teacher, and store top-K targets and weights."""
    usable = {i for i, r in enumerate(rollouts) if r.valid}
    critiques = write_critiques(policy, rollouts, variant, cfg.critique_tokens)
    if cfg.distill_stop:  # section 6 study only
        for i, r in enumerate(rollouts):
            if r.status == "stopped":
                critiques[(i, r.n_turns)] = critiques.get((i, r.n_turns - 1), "") if r.n_turns else ""
    by_rollout: dict[int, list[int]] = {}
    jobs = []
    for (i, t), text in sorted(critiques.items()):
        if i not in usable or (i, t) not in where:
            continue
        ex = examples[where[(i, t)]]
        n = policy.content_length(ex.response)  # the end-of-turn marker is not a question token
        if n:
            by_rollout.setdefault(i, []).append(len(jobs))
            jobs.append((ex, Sample(policy.encode(teacher_messages(rollouts[i], t, text, variant)),
                                    ex.response[:n])))
    weights = losses.critique_weights([[len(jobs[j][1].response) for j in js] for js in by_rollout.values()])
    for js, ws in zip(by_rollout.values(), weights):
        for j, w in zip(js, ws):
            jobs[j][0].weight = w
    for batch in microbatches(jobs, cfg.micro_batch, cfg.micro_tokens,
                              lambda j: len(j[1].prompt) + len(j[1].response)):
        with policy.autocast():
            teacher = policy.response_logits([s for _, s in batch])
        for (ex, _), logits in zip(batch, teacher):
            ex.index, ex.teacher_logp = losses.teacher_target(logits, cfg.top_k)
        release_memory()
    return critiques


def compute_loss(policy: Policy, ref_model, examples: list[TurnExample], cfg: Config, backward: bool = True) -> dict:
    """Accumulate gradients of the joint objective over micro-batches."""
    n_tokens = sum(len(e.response) for e in examples) or 1
    totals = dict.fromkeys(("pg", "kl", "entropy", "crit", "gap", "gap_weight"), 0.0)
    for packs in microbatches(pack(examples), cfg.micro_batch, cfg.micro_tokens, pack_length):
        batch = flatten(packs)
        ref = [None] * len(batch)
        if ref_model is not None and cfg.kl_coef and cfg.grpo:
            with torch.no_grad():
                ref = policy.response_logits(packs, ref_model)
        loss = 0.0
        for ex, logits, ref_logits in zip(batch, policy.response_logits(packs), ref):
            tokens = torch.tensor(ex.response, device=logits.device)
            if cfg.grpo:
                ref_logits = None if ref_logits is None else ref_logits.to(logits.device)
                # Recomputed in the backward pass: vocabulary-sized intermediates would fill a small GPU.
                pg, kl, ent = checkpoint(losses.grpo_terms, logits, tokens, ex.advantage, ref_logits,
                                         use_reentrant=False)
                loss = loss + (pg + cfg.kl_coef * kl - cfg.entropy_coef * ent) / n_tokens
                for k, v in (("pg", pg), ("kl", kl), ("entropy", ent)):
                    totals[k] += float(v.detach()) / n_tokens
            if ex.index is not None and ex.weight:
                n = len(ex.index)
                token_loss = checkpoint(losses.distill_loss, logits[:n], ex.index, ex.teacher_logp,
                                        use_reentrant=False)
                loss = loss + (cfg.lam if cfg.grpo else 1.0) * ex.weight * token_loss.sum()
                totals["crit"] += ex.weight * float(token_loss.detach().sum())
                with torch.no_grad():  # Figure 7: |log p_T - log p_S| on sampled tokens in the top-K
                    hit = ex.index == tokens[:n, None]
                    student = losses.topk_with_tail(logits[:n], ex.index)
                    gap = ((ex.teacher_logp - student)[:, :-1].abs() * hit).sum()
                    totals["gap"] += ex.weight * float(gap)
                    totals["gap_weight"] += ex.weight * float(hit.sum())
        if backward and torch.is_tensor(loss) and loss.requires_grad:
            loss.backward()
        del loss
        release_memory()
    totals["teacher_gap"] = totals.pop("gap") / max(totals.pop("gap_weight"), 1e-12)
    return totals


def rollout_stats(rollouts: list[Rollout]) -> dict:
    ok = [r for r in rollouts if r.valid]
    n = len(ok) or 1
    return {
        "score": sum(r.score for r in ok) / n, "reward": sum(r.reward for r in ok) / n,
        "turns": sum(r.n_turns for r in ok) / n, "failed": len(rollouts) - len(ok),
        "violations": sum(r.status == "violation" for r in ok) / n, "capped": sum(r.status == "cap" for r in ok) / n,
        "sim_errors": sum(bool(t.sim_errors) for r in ok for t in r.turns) / max(1, sum(r.n_turns for r in ok)),
    }


def save_state(path: Path, cfg: Config, step: int, opt: MasterAdamW, rng: random.Random, order: list[int]) -> None:
    """Write everything needed to continue after `step`. A crash mid-write keeps the previous state."""
    tmp = path.with_suffix(".tmp")
    torch.save({"config": cfg.to_dict(), "step": step, "opt": opt.state_dict(), "order": order,
                "rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}, tmp)
    os.replace(tmp, path)


def load_state(path: Path, cfg: Config, opt: MasterAdamW, rng: random.Random) -> tuple[int, list[int]]:
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if state["config"] != cfg.to_dict():
        raise ValueError(f"{path} was written with different settings; delete it or use another out_dir")
    opt.load_state_dict(state["opt"])
    rng.setstate(state["rng"])
    torch.set_rng_state(state["torch_rng"].clone())
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["step"], list(state["order"])


def train(cfg: Config) -> Path:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    users = load(Path(cfg.data_dir) / "train.jsonl")
    monitor = get_task(cfg.task).monitor_subset(load(Path(cfg.data_dir) / "test.jsonl"))
    user, judge = make_backend(cfg)
    policy = make_policy(cfg)
    ref_model = None
    if cfg.kl_coef and cfg.grpo:
        ref_model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=getattr(torch, cfg.dtype))
        ref_model.to(cfg.ref_device).eval().requires_grad_(False)
    opt = MasterAdamW(policy.model.parameters(), cfg.lr, cfg.weight_decay, grad_clip=cfg.grad_clip)
    rcfg = rollout_config(cfg)
    order: list[int] = []
    done, state_path, metrics_path = 0, out / "state.pt", out / "metrics.jsonl"
    kept: list[str] = []
    if cfg.state_every and state_path.exists():
        done, order = load_state(state_path, cfg, opt, rng)
        kept = [x for x in metrics_path.read_text().splitlines() if json.loads(x)["step"] <= done]
        log.info("resuming after step %d", done)
    metrics_file = open(metrics_path, "w")
    metrics_file.writelines(x + "\n" for x in kept)

    def evaluate_monitor(step: int) -> None:
        jobs = [(x, assign_controls(cfg.seed, x.uid, "monitor", cfg.cooperative)) for x in monitor]
        stats = rollout_stats(collect(policy, user, judge, jobs, rcfg, cfg.seed))
        metrics_file.write(json.dumps({"step": step, "monitor": stats}) + "\n")
        metrics_file.flush()
        log.info("step %d monitor score %.3f turns %.2f", step, stats["score"], stats["turns"])

    if cfg.eval_every and not done:
        evaluate_monitor(0)
    for step in range(done + 1, cfg.steps + 1):
        t0 = time.time()
        while len(order) < cfg.users_per_step:
            order += rng.sample(range(len(users)), len(users))
        batch, order = order[:cfg.users_per_step], order[cfg.users_per_step:]
        jobs = [(users[i], assign_controls(cfg.seed, users[i].uid, f"step{step}", cfg.cooperative))
                for i in batch for _ in range(cfg.group_size)]
        rollouts = collect(policy, user, judge, jobs, rcfg, cfg.seed + 1000 * step)
        t1 = time.time()
        groups = [rollouts[g:g + cfg.group_size] for g in range(0, len(rollouts), cfg.group_size)]
        examples, where = build_examples(policy, groups)
        critiques = {}
        if cfg.method in VARIANTS:
            critiques = attach_teacher(policy, rollouts, examples, where, cfg, cfg.method)
        t2 = time.time()
        stats = compute_loss(policy, ref_model, examples, cfg)
        stats["grad_norm"] = opt.step()
        row = {"step": step, **rollout_stats(rollouts), **stats,
               "t_rollout": t1 - t0, "t_critique": t2 - t1, "t_update": time.time() - t2}
        metrics_file.write(json.dumps(row) + "\n")
        metrics_file.flush()
        log.info("step %d score %.3f reward %.3f turns %.2f crit %.4f gap %.3f (%.0fs)", step, row["score"], row["reward"],
                 row["turns"], row["crit"], row["teacher_gap"], time.time() - t0)
        write_jsonl(out / "rollouts" / f"step{step:04d}.jsonl", (
            r.record(critiques=[critiques.get((i, t), "") for t in range(r.n_turns)])
            for i, r in enumerate(rollouts)))
        if cfg.eval_every and step % cfg.eval_every == 0:
            evaluate_monitor(step)
        if cfg.save_every and step % cfg.save_every == 0 and step != cfg.steps:
            policy.save(str(out / f"checkpoint-{step}"))
        if cfg.state_every and step % cfg.state_every == 0 and step != cfg.steps:
            save_state(state_path, cfg, step, opt, rng, order)
    policy.save(str(out / "final"))
    state_path.unlink(missing_ok=True)
    metrics_file.close()
    return out / "final"
