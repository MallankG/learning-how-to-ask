import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import jensenshannon

from bluepen import analysis, pilot, stats


def row(uid, questions, **extra):
    turns = [{"question": q, "answer": "ok", "n_tokens": len(q.split())} for q in questions]
    return {"uid": uid, "turns": turns, "n_turns": len(turns), "status": "stopped", "score": 0.5,
            "metrics": {}, "task": "exercise", **extra}


def test_question_words_drop_stopwords_keep_numbers_and_repeats():
    c = analysis.question_words(row("u", ["What's your favourite sport?", "Which sport, at 40?"]))
    assert c == Counter({"sport": 2, "favourite": 1, "40": 1})


def test_pairwise_jsd_matches_scipy():
    docs = [Counter("aab"), Counter("abcc"), Counter("xyz"), Counter("aab")]
    vocab = sorted(set().union(*docs))
    p = np.array([[d[w] / sum(d.values()) for w in vocab] for d in docs])
    want = [[jensenshannon(x, y, base=2) ** 2 for y in p] for x in p]
    assert analysis.pairwise_jsd(docs) == pytest.approx(np.nan_to_num(want), abs=1e-9)


def test_lexical_diversity_extremes():
    # Same user repeats exactly, different users share nothing: maximal diversity.
    runs = [[row("a", ["apple?"]), row("b", ["banana?"])]] * 2
    assert analysis.lexical_diversity(runs)["mean"] == pytest.approx(1)
    # Users swap words between runs: same-user divergence exceeds different-user divergence.
    runs = [[row("a", ["apple?"]), row("b", ["banana?"])], [row("a", ["banana?"]), row("b", ["apple?"])]]
    assert analysis.lexical_diversity(runs)["mean"] == pytest.approx(-1)


def test_lexical_diversity_matches_direct_definition():
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(8)]
    runs = [[row(u, [" ".join(rng.choice(vocab, 6)) + "?"]) for u in "abcd"] for _ in range(3)]
    runs[1].append(row("e", ["w1?"]))  # not present in every run
    runs[0][0]["turns"] = []  # user a has an empty run and must drop out
    words = [{r["uid"]: analysis.question_words(r) for r in run} for run in runs]

    def d(x, y):
        return analysis.pairwise_jsd([x, y])[0, 1]

    vals = []
    for r, s in ((0, 1), (0, 2), (1, 2)):
        for u in "bcd":
            diff = [(d(words[r][u], words[s][v]) + d(words[r][v], words[s][u])) / 2 for v in "bcd" if v != u]
            vals.append(np.mean(diff) - d(words[r][u], words[s][u]))
    got = analysis.lexical_diversity(runs)
    assert set(got["per_user"]) == set("bcd") and got["mean"] == pytest.approx(np.mean(vals))
    kernel, _ = analysis.lexical_kernel(runs, runs)
    assert stats.lexical_swap_test(kernel, 200)["p"] == 1  # identical methods


def test_length_and_bundling():
    rows = [row("a", ["Do you run?", "Do you swim and do you cycle?"]), row("b", ["Age? Job?"])]
    analysis.add_rule_based_counts(rows)
    assert [r["request_counts"] for r in rows] == [[1, 2], [2]]
    assert analysis.bundling_rate([rows]) == pytest.approx(2 / 3)
    assert analysis.question_length([rows]) == pytest.approx((3 + 7 + 2) / 3)
    m = analysis.conversation_scores([rows], "bundling", ["a", "b", "zz"])
    assert m[:2, 0].tolist() == [0.5, 1.0] and np.isnan(m[2, 0])


class FakeAnnotator:
    """First answer to every request type is malformed, so retries are exercised."""

    def __init__(self):
        self.calls = Counter()

    def chat(self, messages, **kw):
        payload = json.loads(messages[1]["content"])
        kind = "types" if "current_question" in payload else "requests"
        self.calls[kind] += 1
        if self.calls[kind] == 1:
            return "not json"
        if kind == "requests":
            return "```json\n" + json.dumps({"turns": [
                {"turn_index": t["turn_index"], "atomic_requests": [
                    {"request_index": i, "text": "x", "redundant": False, "redundant_with": None}
                    for i in range(1, t["text"].count("?") + 1)]}
                for t in payload["interviewer_turns"]]}) + "\n```"
        return json.dumps({"requests": [
            {"request_index": r["request_index"], "answer_format": "yes_no", "option_count": 0,
             "information_sought": ["preference_goal", "reason_explanation"],
             "dialogue_function": "topic_introduction", "evidence": payload["current_question"][:3]}
            for r in payload["atomic_requests"]]})


def test_llm_annotation():
    rows = [row("a", ["Age? Job?", "Run?"])]
    analysis.annotate_rows(FakeAnnotator(), rows, workers=1)
    assert rows[0]["request_counts"] == [2, 1]
    dist = analysis.question_type_distributions([rows])
    assert dist["n_requests"] == 3 and dist["redundant_pct"] == 0
    assert dist["answer_format"]["yes_no"] == 100
    assert dist["information_sought"]["preference_goal"] == 50


def test_annotation_failure_is_missing_not_zero():
    class Broken:
        def chat(self, *a, **k):
            return "{}"

    rows = [row("a", ["Age?"])]
    analysis.annotate_rows(Broken(), rows)
    assert rows[0]["request_counts"] == [None]
    assert analysis.bundling_rate([rows]) is None and analysis.question_type_distributions([rows]) is None


@pytest.mark.parametrize("change", [
    {"answer_format": "nope"}, {"information_sought": []}, {"information_sought": ["other", "hypothetical"]},
    {"evidence": "absent"}, {"option_count": 2}])
def test_type_validation_rejects(change):
    good = {"request_index": 1, "answer_format": "yes_no", "information_sought": ["other"],
            "dialogue_function": "other", "option_count": 0, "evidence": "Do you"}
    analysis._check_types({"requests": [good]}, [{"request_index": 1}], "Do you run?")
    with pytest.raises(ValueError):
        analysis._check_types({"requests": [{**good, **change}]}, [{"request_index": 1}], "Do you run?")


def test_pilot_metrics():
    m = pilot.participant_metrics([1, 2, 5, 4], [1, 3, 2, 4])
    assert m["mae"] == 1 and m["rmse"] == pytest.approx(np.sqrt(2.5))
    assert m["exact"] == 0.5 and m["within_one"] == 0.75 and m["spearman"] == pytest.approx(0.4)
    r = pilot.compare_conditions({"p": [1, 2], "q": [3, 3]}, {"p": [2, 2], "q": [1, 1]}, {"p": [1, 2], "q": [3, 4]})
    assert r["a"]["mae"] == 0.25 and r["b"]["mae"] == 1.5 and r["mae_test"]["diff"] == -1.25


def test_analyze_cli(tmp_path):
    rng = np.random.default_rng(0)
    for k, method in enumerate(["prompted", "grpo", "bluepen", "oracle"]):
        (tmp_path / method).mkdir()
        for run in range(2):
            rows = [row(f"u{i}", [] if method == "oracle" else [f"topic{i} number{rng.integers(3)}?"],
                        method=method, run=run) for i in range(12)]
            for r in rows:
                r["score"] = 0.1 * k + 0.05 * rng.random()
            (tmp_path / method / f"run{run}.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    script = Path(__file__).parents[1] / "scripts" / "analyze.py"
    subprocess.run([sys.executable, script, tmp_path, "--permutations", "200"], check=True)
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["test"]["baseline"] == "grpo" and s["test"]["significant"] and "turns" not in s["methods"]["oracle"]
    md = (tmp_path / "summary.md").read_text()
    assert "| **" in md.split("BluePen")[1] and "| n/a |" in md
    a = json.loads((tmp_path / "analysis.json").read_text())
    assert "oracle" not in a["methods"] and a["tests"]["length"]["grpo"]["p_holm"] == 1
    assert (tmp_path / "summary.png").stat().st_size > 5000
