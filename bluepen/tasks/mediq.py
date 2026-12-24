"""MediQ: a doctor interviews a triage nurse, then a frozen model answers an MCQ (appendix E.2)."""

from __future__ import annotations

import json
import math
import random
import re

from ..llm import ChatLLM, LLMError
from ..prompting import fill, render_history
from ..schema import Instance, Turn

PRIMARY_METRIC = "score"
HF_FILES = ("medqa_dev_convo.jsonl", "medqa_test_convo.jsonl")
HF_URL = "https://huggingface.co/datasets/stellalisy/mediQ/resolve/main/{}"
NAMES = ("Attending Doctor", "Triage nurse")


def shuffled_options(inst: Instance, who: str) -> list[tuple[str, str]]:
    """Independent, deterministic option orders for the policy and the evaluator."""
    texts = list(inst.data["options"])
    random.Random(f"{inst.uid}-{who}").shuffle(texts)
    return [(chr(65 + i), t) for i, t in enumerate(texts)]


def _options(opts) -> str:
    return "\n".join(f"- {label}: {text}" for label, text in opts)


def observable_task(inst: Instance) -> str:
    return ("### TASK TARGET (FOR THIS CASE)\n"
            "A separate downstream evaluator will answer this multiple-choice question. Use it only to "
            "decide what case information to ask the nurse for:\n"
            f"{inst.data['question']}\nOptions:\n{_options(shuffled_options(inst, 'policy'))}")


def policy_messages(inst: Instance, turns: list[Turn]) -> list[dict]:
    return [{"role": "system", "content": fill("mediq_policy_system")},
            {"role": "user", "content": fill("mediq_policy_user",
                                             task_aware_block=observable_task(inst) + "\n",
                                             conversation_history=render_history(turns, *NAMES))}]


def _json_object(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError("no JSON object")
    obj = json.loads(m.group())
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    return obj


def parse_probs(text: str, labels: list[str]) -> dict[str, float]:
    obj = _json_object(text)
    if set(obj) != {"probabilities"} or set(obj["probabilities"]) != set(labels):
        raise ValueError("wrong keys")
    p = {k: float(v) for k, v in obj["probabilities"].items()}
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in p.values()) or abs(sum(p.values()) - 1) > 0.02:
        raise ValueError("not a distribution")
    z = sum(p.values())
    return {k: v / z for k, v in p.items()}


def evaluate(llm: ChatLLM, inst: Instance, conversation: str, attempts: int = 3) -> tuple[float, dict]:
    opts = shuffled_options(inst, "evaluator")
    labels = [label for label, _ in opts]
    gold = next(label for label, text in opts if text == inst.data["answer"])
    messages = [
        {"role": "system", "content": fill("mediq_evaluator_system", valid_labels=", ".join(labels))},
        {"role": "user", "content": fill("mediq_evaluator_user", conversation=conversation,
                                         question=inst.data["question"], options=_options(opts),
                                         valid_labels=", ".join(labels))}]
    for i in range(attempts):
        try:
            p = parse_probs(llm.chat(messages, temperature=0.0 if i == 0 else 0.7, max_tokens=200, seed=i), labels)
            return p[gold], {"probs": p, "gold": gold, "correct": float(max(p, key=p.get) == gold)}
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
    raise LLMError("no valid probability distribution")


def evaluate_turns(llm, inst, turns):
    return evaluate(llm, inst, render_history(turns, *NAMES))


def evaluate_oracle(llm, inst):
    return evaluate(llm, inst, f"{NAMES[1]}: {inst.hidden}")


def build(rows: list[dict], n_train: int = 800, n_test: int = 200, seed: int = 1234) -> dict:
    """1,272 dev + 1,273 test rows. Holding out 200 leaves the 2,345 the paper trains from."""
    insts = []
    for i, r in enumerate(rows):
        options = list(r["options"].values())
        if len(set(options)) != len(options) or r["answer"] not in options:
            continue
        insts.append(Instance(f"mq{i:05d}", "mediq", " ".join(r["context"]),
                              {"question": r["question"], "options": options, "answer": r["answer"]}))
    random.Random(seed).shuffle(insts)
    return {"test": insts[:n_test], "train": insts[n_test:n_test + n_train]}


def monitor_subset(test, n=32, seed=1234):
    return random.Random(seed).sample(test, min(n, len(test)))
