"""Training objective: L = L_GRPO + lambda * L_crit (paper section 2.2, appendix A)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def group_advantages(rewards: list[float | None], eps: float = 1e-6) -> list[float]:
    """Eq. 4 with the appendix A.3 fallbacks. ``None`` marks a technical failure."""
    valid = [r for r in rewards if r is not None]
    if len(valid) < 2:
        return [0.0] * len(rewards)
    mean = sum(valid) / len(valid)
    std = math.sqrt(sum((r - mean) ** 2 for r in valid) / (len(valid) - 1))
    if std <= 1e-12:
        return [0.0] * len(rewards)
    return [0.0 if r is None else (r - mean) / (std + eps) for r in rewards]


def topk_with_tail(logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Log-probabilities of the selected tokens plus one bucket for everything else: (..., K+1)."""
    logp = F.log_softmax(logits, -1)
    rest = logp.scatter(-1, index, float("-inf")).logsumexp(-1, keepdim=True)
    return torch.cat([logp.gather(-1, index), rest], -1)


def jsd(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence in nats over the last dimension."""
    log_p, log_q = log_p.clamp_min(-60), log_q.clamp_min(-60)
    log_m = torch.logaddexp(log_p, log_q) - math.log(2)
    return 0.5 * ((log_p.exp() * (log_p - log_m)).sum(-1) + (log_q.exp() * (log_q - log_m)).sum(-1))


def teacher_target(logits: torch.Tensor, k: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher's top-K token ids and its (K+1)-way log-distribution, detached."""
    index = logits.topk(min(k, logits.shape[-1]), -1).indices
    return index, topk_with_tail(logits, index).detach()


def distill_loss(student_logits: torch.Tensor, index: torch.Tensor, teacher_logp: torch.Tensor) -> torch.Tensor:
    """Eq. 2 at each position; gradients reach only the student."""
    return jsd(topk_with_tail(student_logits, index), teacher_logp.detach())


def critique_weights(lengths: list[list[int]]) -> list[list[float]]:
    """Per-token weight 1 / (N+ |Q| |r|) for each usable question of each conversation."""
    n_plus = sum(1 for qs in lengths if qs)
    return [[1.0 / (n_plus * len(qs) * n) for n in qs] for qs in lengths]


def grpo_terms(logits: torch.Tensor, tokens: torch.Tensor, advantage: float,
               ref_logits: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Summed policy-gradient, KL(policy || reference) and entropy terms for one model turn."""
    logp = F.log_softmax(logits, -1)
    chosen = logp.gather(1, tokens[:, None])[:, 0]
    # One optimiser step per batch, so the importance ratio is exactly 1 and clipping never binds.
    pg = -(advantage * torch.exp(chosen - chosen.detach())).sum()
    p = logp.exp()
    entropy = -(p * logp).sum()
    kl = logp.new_zeros(()) if ref_logits is None else (p * (logp - F.log_softmax(ref_logits, -1))).sum()
    return pg, kl, entropy
