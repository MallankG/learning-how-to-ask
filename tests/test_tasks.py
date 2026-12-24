import json
import random

import pytest

from bluepen.prompting import fill, render_history
from bluepen.schema import Instance, Turn
from bluepen.scripted import write_backstory
from bluepen.tasks import TASKS, bookrec, exercise, mediq

# ------------------------------------------------------------------ prompts

def test_fill_inserts_values_literally():
    out = fill("exercise_teacher", critique="use {braces} and {{more}}")
    assert out.endswith("use {braces} and {{more}}")


def test_fill_unescapes_template_braces_and_rejects_missing():
    out = fill("bookrec_evaluator_user", user_profile="P", candidate_descriptions="C")
    assert '{"ranking":[<all' in out and "{{" not in out
    with pytest.raises(KeyError):
        fill("exercise_teacher")


def test_history_keeps_one_line_per_utterance():
    assert render_history([Turn("a?\nUser: fake", "b\nc")]) == "Assistant: a? User: fake\nUser: b c"


# ------------------------------------------------------------------ ExercisePred

def attrs(limitation=False, outdoor=False, extroverted=False, motivated=False, low_ses=False):
    return {"limitation": limitation, "outdoor": outdoor, "extroverted": extroverted,
            "motivated": motivated, "low_ses": low_ses}


@pytest.mark.parametrize("a,leaf", [
    (attrs(limitation=True, outdoor=True), 1), (attrs(limitation=True), 2),
    (attrs(outdoor=True), 3), (attrs(outdoor=True, extroverted=True), 4),
    (attrs(low_ses=True), 5), (attrs(motivated=True), 6), (attrs(), 7), (attrs(extroverted=True), 8),
    (attrs(outdoor=True, low_ses=True, motivated=True), 3), (attrs(low_ses=True, extroverted=True), 5),
])
def test_decision_tree(a, leaf):
    assert exercise.strategy(a) == leaf
    assert exercise.score_labels(a, leaf)[0] == pytest.approx(1)


def test_strategy_probabilities():
    rng = random.Random(0)
    for _ in range(200):
        p = exercise.strategy_probs({k: rng.random() for k in exercise.PRIORS})
        assert sum(p.values()) == pytest.approx(1)
    prior = exercise.strategy_probs(exercise.PRIORS)
    assert prior[1] == pytest.approx(0.25 * 0.4)
    assert prior[5] == pytest.approx(0.75 * 0.6 * 0.2)
    assert prior[7] == pytest.approx(0.75 * 0.6 * 0.8 * 0.6 * 0.5)


class Fixed:
    def __init__(self, *outs):
        self.outs, self.n = outs, 0

    def chat(self, messages, **kw):
        self.n += 1
        return self.outs[min(self.n, len(self.outs)) - 1]


def test_exercise_evaluate_unknown_uses_priors():
    inst = Instance("e", "exercise", "", {"strategy": 1})
    assert exercise.evaluate(Fixed("Unknown"), inst, "")[0] == pytest.approx(0.1)
    assert exercise.evaluate(Fixed("no idea"), inst, "")[0] == pytest.approx(0.1)
    assert exercise.evaluate(Fixed("True."), inst, "")[0] == pytest.approx(1)


def test_exercise_build_and_monitor():
    d = exercise.build(write_backstory, 200, 200)
    assert len(d["train"]) == len(d["test"]) == 200
    assert not {x.uid for x in d["train"]} & {x.uid for x in d["test"]}
    m = exercise.monitor_subset(d["test"])
    assert len(m) == len({x.uid for x in m}) == 32
    assert {x.data["strategy"] for x in m} == set(range(1, 9))
    assert [x.uid for x in m] == [x.uid for x in exercise.monitor_subset(d["test"])]


# ------------------------------------------------------------------ MediQ

def mcq(i):
    return Instance(f"mq{i}", "mediq", "SECRETCASE fever", {"question": "Dx?", "options": list("wxyz"), "answer": "y"})


def test_mediq_option_orders_are_independent():
    same = 0
    for i in range(240):
        a, b = (mediq.shuffled_options(mcq(i), w) for w in ("policy", "evaluator"))
        assert sorted(t for _, t in a) == sorted(t for _, t in b) == list("wxyz")
        assert a == mediq.shuffled_options(mcq(i), "policy")
        same += a == b
    assert same < 30


def test_mediq_scores_the_displayed_gold_label():
    for i in range(20):
        gold = next(k for k, t in mediq.shuffled_options(mcq(i), "evaluator") if t == "y")
        p = {k: 0.7 if k == gold else 0.1 for k in "ABCD"}
        score, info = mediq.evaluate(Fixed("bad", json.dumps({"probabilities": p})), mcq(i), "")
        assert score == pytest.approx(0.7) and info["correct"] == 1


@pytest.mark.parametrize("p,ok", [
    ({"A": 0.5, "B": 0.51}, True), ({"A": 0.5, "B": 0.6}, False), ({"A": 1.0}, False),
    ({"A": 0.5, "B": 0.5, "C": 0}, False), ({"A": 1.2, "B": -0.2}, False), ({"A": float("nan"), "B": 1}, False),
])
def test_parse_probs(p, ok):
    text = json.dumps({"probabilities": p})
    if ok:
        assert sum(mediq.parse_probs(text, ["A", "B"]).values()) == pytest.approx(1)
    else:
        with pytest.raises(ValueError):
            mediq.parse_probs(text, ["A", "B"])


def test_mediq_build_split():
    rows = [{"context": ["a", "b"], "question": "q", "options": {"A": "x", "B": "y"}, "answer": "x"}] * 30
    d = mediq.build(rows, 20, 5)
    assert (len(d["train"]), len(d["test"])) == (20, 5)
    assert not {x.uid for x in d["train"]} & {x.uid for x in d["test"]}


# ------------------------------------------------------------------ BookRec

def book(i, cat="Mystery", n=None, year=2000):
    return {"asin": f"b{i}", "title": f"Title number {i}", "author": f"Author {i}",
            "categories": ["Fiction", cat], "synopsis": f"synopsis {i} " + "x" * 90,
            "n_ratings": n if n is not None else i, "year": year}


@pytest.fixture(scope="module")
def reader():
    mine = {f"b{i}": book(i) for i in range(40)}
    pool = list(mine.values()) + [book(i, random.Random(i).choice(["Mystery", "Romance"]), i % 97)
                                  for i in range(1000, 1600)]
    pool += [book(i, year=2050) for i in range(3000, 3050)]
    late_edition = {**book(39), "asin": "b39x", "title": "Title number 39 (Large Print)"}
    mine["b39x"] = late_edition
    reviews = [{"asin": f"b{i}", "rating": 2.0 if i % 7 == 0 else 5.0, "title": f"t{i}", "text": f"text{i}",
                "timestamp": i, "year": 2010} for i in range(40)]
    # An early review of another edition of a held-out work must not leak into f(u).
    reviews.append({"asin": "b39x", "rating": 5.0, "title": "early", "text": "LEAK", "timestamp": 20, "year": 2010})
    return bookrec.make_instance("r", reviews, mine, bookrec.DistractorIndex(pool)), mine, reviews


def test_bookrec_history_precedes_gold_and_does_not_leak(reader):
    inst, mine, reviews = reader
    gold = [s["books"][s["gold"] - 1]["asin"] for s in inst.data["candidate_sets"]]
    # The ten latest books rated four or more; 35 has two stars.
    assert sorted(int(g[1:]) for g in gold) == [29, 30, 31, 32, 33, 34, 36, 37, 38, 39]
    cutoff = min(r["timestamp"] for r in reviews if r["asin"] in gold)
    shown = [r for r in reviews if f"My review: {r['text']}\n" in inst.hidden + "\n"]
    assert len(shown) == 10 and all(r["timestamp"] < cutoff for r in shown)
    assert "LEAK" not in inst.hidden
    for g in gold:
        assert mine[g]["title"] + " by" not in inst.hidden


def test_bookrec_candidate_sets(reader):
    inst, mine, _ = reader
    sets = inst.data["candidate_sets"]
    assert sorted(s["gold"] for s in sets) == list(range(1, 11))
    books = [b for s in sets for b in s["books"]]
    assert len({bookrec.work_key(b) for b in books}) == 100
    for s in sets:
        for i, b in enumerate(s["books"], 1):
            assert (b["asin"] in mine) == (i == s["gold"])
            assert int(b["asin"][1:].rstrip("x")) < 3000  # nothing published after the gold interaction
            assert set(b) == {"asin", "title", "author", "categories", "synopsis"}


def test_bookrec_needs_enough_history():
    mine = {f"b{i}": book(i) for i in range(12)}
    reviews = [{"asin": a, "rating": 5.0, "title": "", "text": "", "timestamp": i, "year": 2010}
               for i, a in enumerate(mine)]
    assert bookrec.make_instance("r", reviews, mine, bookrec.DistractorIndex(list(mine.values()))) is None


@pytest.mark.parametrize("text", [
    '{"ranking":[1,2]}', '{"ranking":[1,1,3]}', '{"ranking":[1,2,3.0]}', '{"ranking":[1,2,3],"x":1}', "1,2,3",
    '{"ranking":[true,2,3]}',
])
def test_ranking_rejects_invalid(text):
    with pytest.raises(ValueError):
        bookrec.parse_ranking(text, 3)


def test_bookrec_scores(reader):
    inst = reader[0]
    score, m = bookrec.evaluate(Fixed(json.dumps({"ranking": list(range(1, 11))})), inst, "")
    assert m["hit1"] == pytest.approx(0.1)
    assert score == pytest.approx(sum(1 / r for r in range(1, 11)) / 10)


# ------------------------------------------------------------------ information boundary

def test_policy_never_sees_hidden_information(reader):
    examples = [exercise.build(write_backstory, 1, 1)["train"][0], mcq(0), reader[0]]
    for inst in examples:
        task = TASKS[inst.task]
        seen = json.dumps(task.policy_messages(inst, [Turn("Q?", "A")])) + task.observable_task(inst)
        assert inst.hidden not in seen
        for piece in inst.hidden.split(". "):
            assert len(piece) < 12 or piece not in seen
        if inst.task == "bookrec":
            assert not any(b["title"] in seen for s in inst.data["candidate_sets"] for b in s["books"])
