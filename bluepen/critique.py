"""Privileged critiques and the critique-conditioned self-teacher context (appendix A.1, A.2, F.4)."""

from __future__ import annotations

from .policy import Policy
from .prompting import fill, render_history
from .schema import Rollout
from .tasks import get_task

VARIANTS = ("bluepen", "priv_only", "critique_only", "conv_critique")
NO_PRIVILEGE = "(not available)"

# The next two templates are ours: the paper describes these Table 2 ablations without prompts.
CONVERSATION_CRITIQUE = """### OBSERVABLE TASK
{observable_task_input}
### COMPLETED CONVERSATION
{completed_conversation}
Review this completed interview as a whole. Use the private context only to identify broad kinds of \
information the interviewer could have asked about. Never state a hidden detail or the correct outcome.
In one paragraph of 2-4 sentences, explain how well the questions elicited useful information and how \
the interview as a whole should have been different. Return only the critique."""
PRIVILEGED_TEACHER = """### PRIVATE USER INFORMATION (teacher-only; the user cannot see this)
{hidden}
Use this only to choose efficient questions that elicit useful information. Never reveal or quote it."""


def critic_messages(r: Rollout, t: int, variant: str = "bluepen") -> list[dict]:
    """Prompt asking the current model to critique question ``t`` with hindsight and f(u)."""
    task, inst = get_task(r.instance.task), r.instance
    system = fill(f"{inst.task}_critic_system",
                  original_system_instructions=task.policy_messages(inst, [])[0]["content"],
                  privileged_user_information=NO_PRIVILEGE if variant == "critique_only" else inst.hidden)
    observable = task.observable_task(inst)
    if variant == "conv_critique":
        user = CONVERSATION_CRITIQUE.format(observable_task_input=observable,
                                            completed_conversation=render_history(r.turns))
    else:
        turn = r.turns[t]
        user = fill(f"{inst.task}_critic_user", observable_task_input=observable,
                    completed_conversation=render_history(r.turns), turn_index=t + 1,
                    question_to_review=turn.question, immediate_user_response=turn.answer,
                    conversation_history_before_question=render_history(r.turns[:t]),
                    later_conversation=render_history(r.turns[t + 1:]) if t + 1 < r.n_turns
                    else "(the conversation ended here)")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def teacher_messages(r: Rollout, t: int, critique: str, variant: str = "bluepen") -> list[dict]:
    """The student's context plus one extra system message right before the sampled question."""
    base = get_task(r.instance.task).policy_messages(r.instance, r.turns[:t])
    if variant == "priv_only":
        feedback = PRIVILEGED_TEACHER.format(hidden=r.instance.hidden)
    else:
        feedback = fill(f"{r.instance.task}_teacher", critique=critique)
    return base + [{"role": "system", "content": feedback}]


def write_critiques(policy: Policy, rollouts: list[Rollout], variant: str = "bluepen",
                    max_new_tokens: int = 160) -> dict[tuple[int, int], str]:
    """Greedy critiques keyed by (rollout index, turn index). Empty critiques are dropped."""
    keys = [(i, t) for i, r in enumerate(rollouts) for t in range(r.n_turns)]
    if variant == "priv_only":
        return dict.fromkeys(keys, "")
    if variant == "conv_critique":
        asked = [(i, 0) for i, r in enumerate(rollouts) if r.n_turns]
    else:
        asked = keys
    prompts = [policy.encode(critic_messages(rollouts[i], t, variant)) for i, t in asked]
    texts = {k: policy.decode(ids) for k, ids in zip(asked, policy.generate(prompts, max_new_tokens, 0.0))}
    if variant == "conv_critique":
        texts = {(i, t): texts[(i, 0)] for i, t in keys}
    return {k: v for k, v in texts.items() if v}
