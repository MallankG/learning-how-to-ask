"""Training-free baselines (paper section 4.1).

The paper names these baselines but does not print their prompts, so the texts here are ours.
"""

from __future__ import annotations

from . import STOP
from .policy import Policy, classify_turn
from .prompting import render_history
from .rollout import Proposer, RolloutConfig, default_proposer
from .schema import Rollout
from .tasks import get_task

PROFILE_FIELDS = {
    "exercise": ["age and life stage", "injuries or physical limitations", "indoor or outdoor preference",
                 "social style", "motivation", "budget and finances", "daily routine", "interests"],
    "mediq": ["age and sex", "main complaint", "timeline", "associated symptoms", "medical history",
              "medications and exposures", "examination findings", "test results"],
    "bookrec": ["favourite genres", "favourite authors or books", "themes", "tone and style", "pacing and length",
                "format or series preference", "dislikes", "reasons for reading"],
}


def _generate(policy: Policy, chats: list[list[dict]], tokens: int, temperature: float) -> list[list[int]]:
    return policy.generate([policy.encode(c) for c in chats], tokens, temperature)


def profile_proposer(policy: Policy, cfg: RolloutConfig) -> Proposer:
    """Fill a fixed profile template from the conversation, then ask with the profile in view."""

    def propose(active: list[Rollout]) -> list[list[int]]:
        fills, chats = [], []
        for r in active:
            fields = "\n".join(f"- {f}:" for f in PROFILE_FIELDS[r.instance.task])
            fills.append([{"role": "system", "content": "You keep structured notes on an interview."},
                          {"role": "user", "content": f"### CONVERSATION\n{render_history(r.turns)}\n\n### PROFILE\n"
                           f"{fields}\n\nCopy the profile and fill each field from the conversation only, in a few "
                           "words. Write 'unknown' for anything not stated. Return only the profile."}])
        profiles = [policy.decode(x) for x in _generate(policy, fills, 200, 0.0)]
        for r, profile in zip(active, profiles):
            msgs = get_task(r.instance.task).policy_messages(r.instance, r.turns)
            chats.append(msgs + [{"role": "system", "content": f"### PROFILE SO FAR\n{profile}\nAsk about the most "
                                  f"useful unknown field. If the profile is sufficient, output only {STOP}"}])
        return _generate(policy, chats, cfg.max_new_tokens, cfg.temperature)

    return propose


def refine_proposer(policy: Policy, cfg: RolloutConfig, max_rounds: int = 5) -> Proposer:
    """Self-Refine: critique and rewrite each draft turn, up to five times."""
    base = default_proposer(policy, cfg)

    def propose(active: list[Rollout]) -> list[list[int]]:
        drafts = base(active)
        open_ = list(range(len(active)))
        for _ in range(max_rounds):
            if not open_:
                break
            msgs = {i: get_task(active[i].instance.task).policy_messages(active[i].instance, active[i].turns)
                    for i in open_}
            asks = [msgs[i] + [
                {"role": "assistant", "content": policy.decode(drafts[i])},
                {"role": "user", "content": "Critique your last message as the next interview turn in 1-2 sentences: is "
                 "it relevant, new, clear, and a single question, or should the interview end? If no change is "
                 "needed, reply with exactly: NO CHANGE"}] for i in open_]
            feedback = [policy.decode(x) for x in _generate(policy, asks, 80, 0.0)]
            still = [(i, a, f) for i, a, f in zip(open_, asks, feedback) if "NO CHANGE" not in f.upper()]
            rewrites = [a + [{"role": "assistant", "content": f},
                             {"role": "user", "content": "Rewrite the interview turn using that critique. Output only "
                              f"one concise question, or only {STOP} to end the interview."}] for _, a, f in still]
            if rewrites:
                for (i, _, _), new in zip(still, _generate(policy, rewrites, cfg.max_new_tokens, cfg.temperature)):
                    if classify_turn(policy.decode(new)) != "violation":
                        drafts[i] = new
            open_ = [i for i, _, _ in still]
        return drafts

    return propose


PROPOSERS = {"prompted_profile": profile_proposer, "self_refine": refine_proposer}
