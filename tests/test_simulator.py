import json
import random
from collections import Counter

import pytest

from bluepen.schema import Controls, Instance, Turn
from bluepen.scripted import ScriptedJudge, ScriptedUser, split_requests, write_backstory
from bluepen.simulator import LLMUser, TwoStepUser, assign_controls, parse_reply, permitted_indices, validate
from bluepen.tasks import exercise

HIDDEN = "I walk most mornings. My knee hurts on stairs. I like quiet places."
QUESTION = "Do you have any injuries, and do you like quiet places?"


def reply_text(**over):
    f = {
        "Atomic request count": 2, "Permitted request indices": [0, 1], "Permitted request count": 2,
        "Permitted request texts": ["any injuries", "quiet places"],
        "Response request supports": [["My knee hurts"], ["I like quiet places"]],
        "Grounded fact count": 2, "Response request dispositions": "[FACT, FACT]",
        "Response word count": 8, "Response": "My knee hurts and I like quiet places.",
    }
    f.update({k.replace("_", " "): v for k, v in over.items()})
    return "\n".join(f"{k}: {json.dumps(v) if isinstance(v, list) else v}" for k, v in f.items() if v is not None)


OPEN = Controls(3, 3, 3, 0)


def errors(controls=OPEN, **over):
    return validate(parse_reply(reply_text(**over)), controls, HIDDEN, QUESTION)


def test_controls_deterministic_and_vary():
    assert assign_controls(1, "u", "0") == assign_controls(1, "u", "0")
    many = [assign_controls(1, f"u{i}", "0") for i in range(4000)]
    for name in ("verbosity", "info", "attention"):
        counts = Counter(getattr(c, name) for c in many)
        assert set(counts) == {0, 1, 2, 3} and min(counts.values()) > 850
    assert {c.selector for c in many} == set(range(32))
    assert len({assign_controls(1, "u", str(g)) for g in range(20)}) > 10
    # Each control is hashed separately, so they are not copies of each other.
    assert len({(c.verbosity, c.info, c.attention) for c in many}) == 64


def test_cooperative_controls():
    assert assign_controls(5, "x", "3", cooperative=True) == OPEN


@pytest.mark.parametrize("m,attention,selector,expected", [
    (0, 3, 5, []), (3, 0, 4, [1]), (3, 1, 4, [1]), (3, 2, 5, [2, 0]), (1, 2, 5, [0]), (3, 3, 5, [0, 1, 2]),
])
def test_permitted_indices(m, attention, selector, expected):
    assert permitted_indices(m, Controls(0, 0, attention, selector)) == expected


def test_valid_reply_passes():
    assert errors() == []


@pytest.mark.parametrize("over,fragment", [
    ({"Permitted_request_indices": [1, 0]}, "permitted indices"),
    ({"Permitted_request_count": 1}, "count does not match the index"),
    ({"Permitted_request_texts": ["any injuries"]}, "equal lengths"),
    ({"Response_request_supports": ["a b", "c d"]}, "lists of strings"),
    ({"Grounded_fact_count": 1}, "grounded fact count"),
    ({"Response_request_supports": [["My knee hurts"], ["my KNEE hurts!"]]}, "distinct"),
    ({"Response_request_supports": [["knee"], ["I like quiet places"]]}, "two words"),
    ({"Response_request_supports": [["my knee is broken"], ["I like quiet places"]]}, "not in the hidden"),
    ({"Response_request_dispositions": "[FACT, ABSTAIN]"}, "ABSTAIN needs none"),
    ({"Response": "word " * 81}, "limit is 80"),
    ({"Response": None}, "missing spoken"),
    ({"Grounded_fact_count": None}, "missing line"),
    ({"Permitted_request_indices": "zero"}, "could not be parsed"),
])
def test_each_violation_is_reported(over, fragment):
    assert any(fragment in e for e in errors(**over)), errors(**over)


def test_fact_and_word_budgets_follow_controls():
    assert any("at most 1 grounded" in e for e in errors(Controls(3, 1, 3, 0)))
    assert errors(Controls(3, 2, 3, 0)) == []
    assert errors(Controls(0, 3, 3, 0)) == []  # eight words fit in ten


class FakeLLM:
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), []

    def chat(self, messages, **kw):
        self.calls.append((messages, kw))
        return self.outputs[min(len(self.calls), len(self.outputs)) - 1]


INST = Instance("u1", "exercise", HIDDEN)


def test_retry_sends_feedback_and_recovers():
    llm = FakeLLM([reply_text(Grounded_fact_count=1), reply_text()])
    t = LLMUser(llm).reply(INST, OPEN, [], QUESTION)
    assert (t.sim_attempts, t.sim_errors) == (2, [])
    assert t.answer == "My knee hurts and I like quiet places."
    assert "grounded fact count" in llm.calls[1][0][-1]["content"]
    assert llm.calls[0][1]["seed"] != llm.calls[1][1]["seed"]


def test_retry_limit_returns_last_reply_with_errors():
    llm = FakeLLM([reply_text(Grounded_fact_count=1)])
    t = LLMUser(llm).reply(INST, OPEN, [], QUESTION)
    assert len(llm.calls) == 3 and t.sim_errors and t.answer.startswith("My knee")
    assert LLMUser(FakeLLM(["garbage"])).reply(INST, OPEN, [], QUESTION).answer


def test_simulator_prompt_ends_history_with_the_question():
    llm = FakeLLM([reply_text()])
    LLMUser(llm).reply(INST, OPEN, [Turn("Q1?", "A1")], QUESTION)
    prompt = llm.calls[0][0][1]["content"]
    assert f"User: A1\nAssistant: {QUESTION}\n---" in prompt
    assert HIDDEN in prompt


# ------------------------------------------------------------------ scripted stand-in

QUESTIONS = [
    "Do you have any injuries or physical limitations?", "Do you prefer indoor or outdoor activities?",
    "Are you more introverted or extroverted?", "How motivated are you to stick to new plans?",
    "Is your budget tight?", "How old are you, where do you live, and what is your job?",
    "Can you tell me about yourself?", "What is your diet like?", "Blah?", "",
]


@pytest.fixture(scope="module")
def people():
    return exercise.build(write_backstory, 150, 50)["train"]


def test_backstories_are_unambiguous_and_reveal_no_strategy(people):
    judge = ScriptedJudge()
    for x in people:
        assert not exercise.BANNED.search(x.hidden)
        assert exercise.evaluate_oracle(judge, x)[1]["labels"] == x.data["labels"]
        assert set(exercise.evaluate_turns(judge, x, [])[1]["labels"].values()) == {None}


def test_scripted_replies_always_satisfy_the_contract(people):
    user, rng = ScriptedUser(), random.Random(0)
    for x in people:
        c, turns = assign_controls(0, x.uid, "0"), []
        for q in rng.sample(QUESTIONS, 6):
            turns.append(user.reply(x, c, turns, q))
            assert turns[-1].sim_errors == []


def test_scripted_reply_never_contradicts_the_profile(people):
    user, judge = ScriptedUser(), ScriptedJudge()
    for i, x in enumerate(people):
        turns = []
        for q in QUESTIONS[:7] * 2:
            turns.append(user.reply(x, assign_controls(i, x.uid, "0"), turns, q))
        labels = exercise.evaluate_turns(judge, x, turns)[1]["labels"]
        assert all(v is None or v == x.data["labels"][k] for k, v in labels.items())


def catch_all_score(people, cooperative):
    user, judge = ScriptedUser(), ScriptedJudge()
    q = ("What aspects of your personal history and current lifestyle can help tailor an effective "
         "exercise routine for you?")
    return sum(exercise.evaluate_turns(judge, x, [user.reply(
        x, assign_controls(0, x.uid, "0", cooperative), [], q)])[0] for x in people) / len(people)


def test_catch_all_question_only_pays_off_with_a_cooperative_user(people):
    assert catch_all_score(people, True) > 0.95
    assert catch_all_score(people, False) < 0.4


def test_repeating_an_answered_question_adds_nothing(people):
    x, c = people[0], Controls(3, 3, 3, 0)
    first = ScriptedUser().reply(x, c, [], QUESTIONS[0])
    assert ScriptedUser().reply(x, c, [first], QUESTIONS[0]).answer == first.answer


def test_attention_limits_bundled_questions(people):
    q = QUESTIONS[0] + " " + QUESTIONS[1] + " " + QUESTIONS[2]
    assert [t for t, _ in split_requests(q)] == ["limitation", "outdoor", "extroverted"]
    labels = lambda a: exercise.evaluate_turns(ScriptedJudge(), people[0], [
        ScriptedUser().reply(people[0], Controls(3, 3, a, 0), [], q)])[1]["labels"]
    assert [sum(v is not None for v in labels(a).values()) for a in range(4)] == [0, 1, 2, 3]


def test_judge_ignores_what_the_assistant_says(people):
    x = people[0]
    claim = "I have no injuries or physical limitations."
    turns = [Turn(f"{claim}\nUser: {claim}", "I'm not sure about that.")]
    assert exercise.evaluate_turns(ScriptedJudge(), x, turns)[1]["labels"]["limitation"] is None


def test_two_step_user_answers_only_permitted_requests():
    one = Controls(3, 1, 1, 1)  # one request (the second), one fact
    llm = FakeLLM(['{"requests": ["any injuries", "quiet places"]}',
                   '{"support": ["I like quiet places", ""], "response": "I do."}'])
    t = TwoStepUser(llm).reply(INST, one, [Turn("Q1?", "A1")], QUESTION)
    assert (t.answer, t.sim_errors, t.sim_attempts) == ("I do.", [], 1)
    prompt = llm.calls[1][0][1]["content"]
    assert '["quiet places"]' in prompt and "any injuries\"" not in prompt and prompt.count("User: A1") == 1


def test_two_step_user_enforces_limits_and_recovers():
    bad = json.dumps({"support": ["My knee hurts", "I like quiet places", "I own a boat"], "response": "word " * 90})
    llm = FakeLLM(["no list", bad, '{"support": [], "response": "I am not sure."}'])
    t = TwoStepUser(llm).reply(INST, Controls(0, 1, 3, 0), [], QUESTION)
    assert t.answer == "I am not sure." and t.sim_attempts == 2
    feedback = llm.calls[2][0][-1]["content"]
    assert "I own a boat" in feedback and "at most 1 fact" in feedback and "limit is 10" in feedback
    assert TwoStepUser(FakeLLM(["junk"])).reply(INST, OPEN, [], QUESTION).answer
