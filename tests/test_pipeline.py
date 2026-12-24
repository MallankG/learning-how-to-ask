"""Every task and variant, wired end to end with a tiny random model and a fake frozen LLM."""

import copy
import json
import re

import pytest
import torch
from test_training import policy  # noqa: F401  (fixture)

from bluepen import STOP, evaluate
from bluepen.config import Config
from bluepen.critique import VARIANTS
from bluepen.data import read_jsonl, save_split
from bluepen.prompted import PROPOSERS
from bluepen.rollout import RolloutConfig, collect
from bluepen.schema import Instance
from bluepen.simulator import LLMUser, assign_controls
from bluepen.train import attach_teacher, build_examples, compute_loss

HIDDEN = "ZEBRAFACT the person avoids dust and reads slowly."


class FakeLLM:
    """Answers simulator, evaluator and classifier prompts in the required formats."""

    def __init__(self):
        self.prompts = []

    def chat(self, messages, *, temperature=0.0, max_tokens=512, seed=None):
        text = "\n".join(m["content"] for m in messages)
        self.prompts.append(text)
        if "Atomic request count:" in text:
            return ("Atomic request count: 0\nPermitted request indices: []\nPermitted request count: 0\n"
                    "Permitted request texts: []\nResponse request supports: []\nGrounded fact count: 0\n"
                    "Response request dispositions: []\nResponse word count: 2\nResponse: Not sure.")
        if '"ranking"' in text:
            return json.dumps({"ranking": list(range(1, 11))})
        if '"probabilities"' in text:
            labels = re.search(r"Return probabilities for every label: ([A-Z, ]+)\.", text).group(1).split(", ")
            return json.dumps({"probabilities": {k: 1 / len(labels) for k in labels}})
        return "Unknown"


def instance(task: str, i: int = 0) -> Instance:
    book = {"asin": "a", "title": "T", "author": "A", "categories": ["Fiction"], "synopsis": "s"}
    data = {
        "exercise": {"strategy": 1},
        "mediq": {"question": "Best next step?", "options": ["w", "x", "y", "z"], "answer": "x"},
        "bookrec": {"candidate_sets": [{"gold": g, "books": [book] * 10} for g in range(1, 11)]},
    }[task]
    return Instance(f"u{i}", task, HIDDEN, data)


def scripted(policy, plans):  # noqa: F811
    def propose(active):
        return [policy.tok.encode_text(plans[r.metrics["_g"] % len(plans)][r.n_turns]) + [1] for r in active]
    return propose


@pytest.mark.parametrize("task", ["exercise", "mediq", "bookrec"])
def test_full_step_for_every_variant(policy, task):  # noqa: F811
    llm = FakeLLM()
    inst = instance(task)
    jobs = [(inst, assign_controls(1, inst.uid, "g"))] * 2
    rollouts = collect(policy, LLMUser(llm), llm, jobs, RolloutConfig(workers=2), 0,
                       scripted(policy, [["One?", "Two?", STOP], ["Only?", STOP]]))
    assert [r.n_turns for r in rollouts] == [2, 1]
    assert all(r.status == "stopped" and not r.turns[0].sim_errors for r in rollouts)
    want = {"exercise": 0.25 * 0.4, "mediq": 0.25, "bookrec": sum(1 / k for k in range(1, 11)) / 10}[task]
    assert rollouts[0].score == pytest.approx(want)
    # Hidden information goes to the simulator and never to the evaluator.
    assert all(("ZEBRAFACT" in p) == ("Atomic request count:" in p) for p in llm.prompts)
    for variant in VARIANTS:
        cfg = Config(task=task, method=variant, critique_tokens=6, top_k=8, micro_batch=2)
        examples, where = build_examples(policy, [rollouts])
        attach_teacher(policy, rollouts, examples, where, cfg, variant)
        stats = compute_loss(policy, None, examples, cfg)
        assert stats["entropy"] > 0
        if variant == "priv_only":
            assert stats["crit"] > 0
        policy.model.zero_grad()


def test_evaluation_oracle_and_stopping(policy, tmp_path, monkeypatch):  # noqa: F811
    llm = FakeLLM()
    monkeypatch.setattr(evaluate, "make_backend", lambda cfg: (LLMUser(llm), llm))
    save_split({"test": [instance("mediq", i) for i in range(3)]}, tmp_path / "data")
    cfg = Config(task="mediq", data_dir=str(tmp_path / "data"), eval_runs=2, workers=1)
    plans = scripted(policy, [["One?", "Two?", "Three?", STOP]])
    monkeypatch.setitem(PROPOSERS, "grpo", lambda p, c: plans)
    out = tmp_path / "eval"
    evaluate.evaluate(cfg, "grpo", None, out, policy)
    evaluate.evaluate(cfg, "oracle", None, out)
    rows = read_jsonl(out / "grpo" / "run1.jsonl")
    assert len(rows) == 3 and rows[0]["n_turns"] == 3 and rows[0]["score"] == pytest.approx(0.25)
    assert len(read_jsonl(out / "oracle" / "run0.jsonl")) == 3

    monkeypatch.setattr(evaluate, "_forced_proposer", lambda p, c: lambda active: [
        policy.tok.encode_text("More?") + [1] for _ in active])
    res = evaluate.stopping_study(cfg, "grpo", None, out, policy)
    assert set(res["offsets"]) == {"-2", "-1", "0", "1", "2"}
    assert all(v["n"] == 3 and v["change_pct"] == pytest.approx(0) for v in res["offsets"].values())


@pytest.mark.parametrize("method", list(PROPOSERS))
def test_prompted_baselines_return_one_turn_per_conversation(policy, method):  # noqa: F811
    from bluepen.schema import Rollout

    cfg = RolloutConfig(max_new_tokens=4)
    active = [Rollout(instance("bookrec", i), assign_controls(1, str(i), "g")) for i in range(2)]
    turns = PROPOSERS[method](policy, cfg)(active)
    assert len(turns) == 2 and all(1 <= len(t) for t in turns)


def test_resumed_training_matches_an_uninterrupted_run(policy, tmp_path, monkeypatch):  # noqa: F811
    from bluepen import train as T

    llm = FakeLLM()
    monkeypatch.setattr(T, "make_backend", lambda cfg: (LLMUser(llm), llm))
    monkeypatch.setattr(T, "make_policy", lambda cfg: copy.deepcopy(policy))
    monkeypatch.setattr(T.Policy, "save", lambda self, path: finals.append(
        [p.detach().clone() for p in self.model.parameters()]))
    save_split({s: [instance("mediq", i) for i in range(5)] for s in ("train", "test")}, tmp_path / "data")
    finals: list = []

    def run(name):
        cfg = Config(task="mediq", method="bluepen", data_dir=str(tmp_path / "data"), out_dir=str(tmp_path / name),
                     steps=3, users_per_step=2, group_size=2, max_turns=2, max_new_tokens=6, critique_tokens=4,
                     top_k=8, kl_coef=0.0, lr=1e-2, eval_every=0, save_every=0, state_every=1, workers=1)
        T.train(cfg)
        return [json.loads(x) for x in (tmp_path / name / "metrics.jsonl").read_text().splitlines()]

    whole = run("whole")
    real, calls = T.save_state, []

    def crash_after_second(*args):
        real(*args)
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(T, "save_state", crash_after_second)
    with pytest.raises(KeyboardInterrupt):
        run("cut")
    assert (tmp_path / "cut" / "state.pt").exists() and len(finals) == 1
    resumed = run("cut")
    assert [r["step"] for r in resumed] == [1, 2, 3]
    assert not (tmp_path / "cut" / "state.pt").exists()
    assert all(torch.equal(a, b) for a, b in zip(*finals))
    assert any(not torch.equal(a, b) for a, b in zip(finals[0], policy.model.parameters()))
    assert resumed[-1]["pg"] == whole[-1]["pg"] and resumed[-1]["crit"] == whole[-1]["crit"]
