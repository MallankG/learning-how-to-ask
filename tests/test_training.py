"""Losses, example building and one real training step on a tiny random model."""

import copy
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from bluepen import STOP, losses
from bluepen.config import Config, load_config
from bluepen.critique import critic_messages, teacher_messages
from bluepen.optim import MasterAdamW
from bluepen.policy import Policy, Sample, classify_turn, microbatches, pack
from bluepen.rollout import RolloutConfig, collect, shaped_reward
from bluepen.schema import Controls, Instance, Rollout, Turn
from bluepen.train import attach_teacher, build_examples, compute_loss

# ---------------------------------------------------------------- pure functions

def test_advantages_match_eq4_and_fallbacks():
    adv = losses.group_advantages([1.0, 2.0, 3.0])
    assert adv == pytest.approx([-1, 0, 1], abs=1e-5)  # sample std is 1
    assert losses.group_advantages([1.0, None, 3.0])[1] == 0.0
    assert losses.group_advantages([1.0, None]) == [0.0, 0.0]
    assert losses.group_advantages([0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0]


def test_reward_shaping():
    assert shaped_reward(0.8, 12, False) == 0.8
    assert shaped_reward(0.8, 15, False) == pytest.approx(0.74)
    assert shaped_reward(0.8, 20, False) == pytest.approx(0.8 - 0.16 - 0.20)
    assert shaped_reward(0.8, 3, True) == 0.0
    assert shaped_reward(0.8, 8, False, cap=8, cap_penalty=0.0) == 0.8


def test_topk_tail_is_a_distribution_and_tail_is_exact():
    logits = torch.randn(4, 50)
    index, logp = losses.teacher_target(logits, 8)
    assert logp.shape == (4, 9)
    assert logp.exp().sum(-1) == pytest.approx(torch.ones(4))
    p = logits.softmax(-1)
    assert logp[:, -1].exp() == pytest.approx(1 - p.gather(1, index).sum(-1), abs=1e-5)


def test_jsd_against_definition_and_bounds():
    p, q = torch.randn(3, 9).log_softmax(-1), torch.randn(3, 9).log_softmax(-1)
    m = (p.exp() + q.exp()) / 2
    want = 0.5 * (p.exp() * (p - m.log())).sum(-1) + 0.5 * (q.exp() * (q - m.log())).sum(-1)
    assert losses.jsd(p, q) == pytest.approx(want, abs=1e-6)
    assert losses.jsd(p, p).abs().max() < 1e-6
    far = torch.tensor([[0.0, float("-inf")]]), torch.tensor([[float("-inf"), 0.0]])
    assert float(losses.jsd(*far)) == pytest.approx(math.log(2), abs=1e-4)


def test_distill_gradient_moves_student_to_teacher_only():
    teacher = torch.randn(5, 30, requires_grad=True)
    student = torch.randn(5, 30, requires_grad=True)
    index, target = losses.teacher_target(teacher, 6)
    opt = torch.optim.Adam([student], lr=0.05)
    first = losses.distill_loss(student, index, target).sum()
    for _ in range(100):
        opt.zero_grad()
        loss = losses.distill_loss(student, index, target).sum()
        loss.backward()
        opt.step()
    assert loss < 0.05 * first
    assert teacher.grad is None


def test_critique_weights_follow_appendix_a3():
    w = losses.critique_weights([[4, 2], [5], []])
    assert w[0] == pytest.approx([1 / (2 * 2 * 4), 1 / (2 * 2 * 2)])
    assert 4 * w[0][0] + 2 * w[0][1] == pytest.approx(5 * w[1][0]) == pytest.approx(0.5)
    assert w[2] == []


def test_classify_turn():
    assert classify_turn(STOP) == "stop"
    assert classify_turn(f"How old are you? {STOP}") == "violation"
    assert classify_turn("") == "violation"
    assert classify_turn("How old are you?") == "question"


def test_config_overrides(tmp_path):
    (tmp_path / "c.yaml").write_text("lr: 5e-7\nsteps: 3\n")
    cfg = load_config(tmp_path / "c.yaml", ["lam=0.2", "method=grpo"])
    assert (cfg.lr, cfg.steps, cfg.lam, cfg.method) == (5e-7, 3, 0.2, "grpo")
    with pytest.raises(ValueError):
        load_config(None, ["nope=1"])


def test_master_adamw_keeps_updates_bf16_would_lose():
    p = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    opt = MasterAdamW([p], lr=5e-7)
    for _ in range(20):
        p.grad = torch.ones_like(p)
        opt.step()
    assert opt.master[0].detach() == pytest.approx(torch.full((8,), 1 - 20 * 5e-7), abs=1e-6)
    assert p.grad is None


# ---------------------------------------------------------------- tiny end-to-end

class CharTokenizer:
    """Bytes plus an end-of-turn token, with a minimal chat template."""

    pad_token_id = 0

    def encode_text(self, text):
        return [b + 2 for b in text.encode()]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.encode_text(text)}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "".join(f"<{m['role']}>{m['content']}\n" for m in messages) + "<assistant>"

    def decode(self, ids, skip_special_tokens=True):
        return bytes(i - 2 for i in ids if i >= 2).decode(errors="replace")


@pytest.fixture
def policy():
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=258, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, max_position_embeddings=16384)).eval()
    p = Policy.__new__(Policy)
    p.checkpointing = p.amp = False
    p.tok, p.model, p.device, p.gen_batch, p.eot, p.lora = CharTokenizer(), model, "cpu", 8, 1, False
    return p


INST = Instance("u1", "exercise", "I SECRETLY dislike rain and I live on a boat.", {"strategy": 1})


def make_rollout(policy, questions, reward, status="stopped"):
    turns = [Turn(q, "Not sure.", policy.tok.encode_text(q) + [1]) for q in questions]
    r = Rollout(INST, Controls(1, 1, 1, 0), turns, policy.tok.encode_text(STOP) + [1], STOP, status)
    r.score = r.reward = reward
    return r


def test_response_logps_ignore_padding_and_match_full_forward(policy):
    a, b = Sample([5, 6, 7], [8, 9, 1]), Sample(list(range(10, 40)), [3, 1])
    together = policy.response_logps([a, b])
    for s, got in zip([a, b], together):
        ids = torch.tensor([s.prompt + s.response])
        lp = F.log_softmax(policy.model(ids).logits[0].float(), -1)
        want = torch.stack([lp[len(s.prompt) - 1 + k, t] for k, t in enumerate(s.response)])
        assert got.detach() == pytest.approx(want.detach(), abs=1e-4)


def test_teacher_sees_critique_but_never_hidden_info(policy):
    r = make_rollout(policy, ["Do you like rain?", "Where?"], 0.5)
    assert "SECRETLY" in str(critic_messages(r, 0))
    assert "SECRETLY" not in str(critic_messages(r, 0, "critique_only"))
    teacher = teacher_messages(r, 1, "Too broad.")
    assert "SECRETLY" not in str(teacher)
    assert teacher[-1]["role"] == "system" and "Too broad." in teacher[-1]["content"]
    assert teacher[:-1] == __import__("bluepen.tasks", fromlist=["x"]).get_task("exercise").policy_messages(
        INST, r.turns[:1])
    assert "SECRETLY" in str(teacher_messages(r, 1, "", "priv_only"))


def test_joint_loss_masks_stop_tokens_and_drops_failures(policy):
    good, bad = make_rollout(policy, ["A?", "Longer one?"], 0.9), make_rollout(policy, ["B?"], 0.1)
    silent, failed = make_rollout(policy, [], 0.3), make_rollout(policy, ["C?"], None, "failed")
    rollouts = [good, bad, silent, failed]
    examples, where = build_examples(policy, [rollouts])
    assert len(examples) == 3 + 2 + 1  # turns plus the stop turn; the failed conversation is gone
    cfg = Config(critique_tokens=4, micro_batch=2, top_k=8)
    attach_teacher(policy, rollouts, examples, where, cfg, "bluepen")
    stops = [examples[where[(0, 2)]], examples[where[(1, 1)]], examples[where[(2, 0)]]]
    assert all(e.index is None and e.advantage != 0 for e in stops[:2])
    asked = [e for e in examples if e.index is not None]
    if len(asked) == 3:  # a random model can emit an empty critique, which is dropped
        assert sum(e.weight * len(e.index) for e in asked) == pytest.approx(1.0)
        assert all(len(e.index) == len(e.response) - 1 for e in asked)


def test_training_step_raises_good_and_lowers_bad(policy):
    ref = copy.deepcopy(policy.model).requires_grad_(False)
    groups = [[make_rollout(policy, ["Good?"], 1.0), make_rollout(policy, ["Awful"], 0.0)]]
    examples, _ = build_examples(policy, groups)
    before = [float(x.sum()) for x in policy.response_logps(examples)]
    cfg = Config(micro_batch=2)
    opt = MasterAdamW(policy.model.parameters(), lr=1e-3)
    for _ in range(5):
        stats = compute_loss(policy, ref, examples, cfg)
        opt.step()
    after = [float(x.sum()) for x in policy.response_logps(examples)]
    assert after[0] > before[0] and after[2] < before[2]
    assert stats["kl"] > 0


def test_microbatching_does_not_change_gradients(policy):
    examples, _ = build_examples(policy, [[make_rollout(policy, ["One?", "Two two?"], 1.0),
                                           make_rollout(policy, ["Three?"], 0.2)]])
    grads = []
    for size in (1, 8):
        policy.model.zero_grad()
        compute_loss(policy, None, examples, Config(micro_batch=size))
        grads.append(torch.cat([p.grad.flatten() for p in policy.model.parameters() if p.grad is not None]))
    assert grads[0] == pytest.approx(grads[1], abs=1e-5)


def test_gradient_checkpointing_is_active_and_exact(policy):
    examples, _ = build_examples(policy, [[make_rollout(policy, ["One?"], 1.0), make_rollout(policy, ["Two?"], 0.2)]])
    calls = []
    policy.model.model.layers[0].self_attn.register_forward_hook(lambda *_: calls.append(1))
    grads = []
    for policy.checkpointing in (False, True):
        if policy.checkpointing:
            policy.model.gradient_checkpointing_enable({"use_reentrant": False})
        policy.model.zero_grad()
        calls.clear()
        compute_loss(policy, None, examples, Config(micro_batch=8))
        grads.append((len(calls), torch.cat([p.grad.flatten() for p in policy.model.parameters() if p.grad is not None])))
    assert (grads[0][0], grads[1][0]) == (1, 2)  # the layer runs again in the backward pass
    assert grads[0][1] == pytest.approx(grads[1][1], abs=1e-6)


def test_microbatches_cover_everything_within_budget():
    samples = [Sample([0] * n, [1]) for n in (3, 50, 7, 20, 20)]
    batches = list(microbatches(samples, 2, 60))
    assert sorted(len(s.prompt) for b in batches for s in b) == [3, 7, 20, 20, 50]
    assert all(len(b) <= 2 for b in batches)


def test_collect_statuses(policy):
    """Scripted proposer: one stop, one violation, one that never stops."""
    scripts = [["Q1?", STOP], [f"Q1? {STOP}"], ["Q?"] * 10]

    class User:
        def reply(self, inst, controls, turns, question, seed=0):
            return Turn(question, "ok")

    judge = SimpleNamespace(chat=lambda *a, **k: "Unknown")
    jobs = [(Instance(str(i), "exercise", "x", {"strategy": 1}), Controls(0, 0, 0, 0)) for i in range(3)]

    def proposer(active):
        return [policy.tok.encode_text(scripts[int(r.instance.uid)][r.n_turns]) + [1] for r in active]

    rs = collect(policy, User(), judge, jobs, RolloutConfig(max_turns=4), 0, proposer)
    assert [r.status for r in rs] == ["stopped", "violation", "cap"]
    assert [r.n_turns for r in rs] == [1, 0, 4]
    assert rs[1].reward == 0.0 and rs[0].reward == rs[0].score
    assert rs[2].reward == pytest.approx(rs[2].score - 0.20)


def test_packed_turns_give_the_same_logits(policy):
    a = Sample([5, 6, 7], [8, 9, 1])
    b = Sample([5, 6, 7, 8, 9, 1, 20, 21], [30, 1])
    other = Sample([4, 4, 4, 4], [2, 1])
    packs = pack([a, b, other])
    assert [len(p) for p in packs] == [2, 1]
    for x, y in zip(policy.response_logits(packs), policy.response_logits([a, b, other])):
        assert x.detach() == pytest.approx(y.detach(), abs=1e-4)


@pytest.mark.parametrize("method", ["sft", "dpo", "sdpo_offpolicy"])
def test_offline_methods_favour_the_best_conversation(policy, method, tmp_path, monkeypatch):
    from bluepen import offline

    monkeypatch.setattr(offline, "make_policy", lambda cfg: policy)
    monkeypatch.setattr(Policy, "save", lambda self, path: None)
    good = make_rollout(policy, ["Good one?"], 1.0)
    group = [good, make_rollout(policy, ["Bad"], 0.0), make_rollout(policy, ["Worse"], 0.1)]
    gap = lambda: float(policy.response_logps(offline.turn_samples(policy, good))[0].sum().detach()
                        - policy.response_logps(offline.turn_samples(policy, group[1]))[0].sum().detach())
    before, start = gap(), copy.deepcopy(policy.model.state_dict())
    offline.train_offline(Config(method=method, out_dir=str(tmp_path), offline_lr=1e-3, offline_epochs=5,
                                 micro_batch=2), [group])
    if method == "sdpo_offpolicy":  # its target is a distribution, not a preferred conversation
        assert any((v != start[k]).any() for k, v in policy.model.state_dict().items())
    else:
        assert gap() > before


def test_offline_selection():
    from bluepen.offline import select

    rs = [SimpleNamespace(valid=True, n_turns=1, reward=x) for x in (0.1, 0.9, 0.3, 0.2, 0.8)]
    [(best, rejected)] = select([rs])
    assert best.reward == 0.9 and sorted(r.reward for r in rejected) == [0.1, 0.2, 0.3]


def test_self_distillation_only_uses_no_reward_terms(policy):
    r = make_rollout(policy, ["Why?"], 0.4)
    examples, where = build_examples(policy, [[r]])
    cfg = Config(grpo=False, distill_stop=True, critique_tokens=4, top_k=8, method="priv_only")
    attach_teacher(policy, [r], examples, where, cfg, "priv_only")
    assert examples[where[(0, 1)]].index is not None  # stop tokens are distilled only when asked
    stats = compute_loss(policy, None, examples, cfg)
    assert stats["pg"] == stats["kl"] == 0 and stats["crit"] > 0
