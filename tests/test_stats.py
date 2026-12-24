import itertools
import math

import numpy as np
import pytest

from bluepen import stats


def brute_statistic(x, y):
    return np.mean([(p > q) + 0.5 * (p == q) for p in x.ravel() for q in y.ravel()])


def test_run_mean_std_and_user_means():
    x = np.array([[0.0, 1.0], [1.0, 2.0], [np.nan, 3.0]])
    mean, std = stats.run_mean_std(x)
    assert mean == pytest.approx(1.25) and std == pytest.approx(1.5 / math.sqrt(2))
    assert stats.user_means(x).tolist() == [0.5, 1.5, 3.0]
    assert np.isnan(stats.user_means(np.array([[np.nan, np.nan]]))[0])


def test_paired_t_by_hand():
    # diffs 1, 2, 3: mean 2, sd 1, t = 2 * sqrt(3); with 2 df, p = 1/2 - t / (2 sqrt(2 + t^2))
    r = stats.paired_t([1, 2, 3, np.nan], [0, 0, 0, 5], "greater")
    t = 2 * math.sqrt(3)
    p = 0.5 - t / (2 * math.sqrt(2 + t * t))
    assert r["n"] == 3 and r["t"] == pytest.approx(t) and r["p"] == pytest.approx(p)
    two = stats.paired_t([1, 2, 3], [0, 0, 0])
    assert two["p"] == pytest.approx(2 * p)
    half = 4.30265273 / math.sqrt(3)
    assert two["ci95"] == pytest.approx([2 - half, 2 + half])
    assert stats.paired_t([1, 1], [0, 0])["p"] is None


def test_strongest_baseline_is_chosen_by_mean():
    rng = np.random.default_rng(0)
    base = rng.random((30, 5))
    scores = {"bluepen": base + 0.2 + 0.01 * rng.random((30, 5)), "grpo": base + 0.1, "sft": base, "oracle": base + 9}
    r = stats.compare_to_strongest(scores, "bluepen", ["sft", "grpo"])
    assert r["baseline"] == "grpo" and r["significant"]
    assert stats.compare_to_strongest(scores, "missing", ["sft"]) is None


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.9, 0.8]).tolist() == [1.0, 1.0]


@pytest.mark.parametrize("alternative", ["greater", "less"])
def test_swap_test_matches_full_enumeration(alternative):
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 6, (5, 3)).astype(float), rng.integers(0, 5, (5, 3)).astype(float)
    r = stats.swap_test(a, b, alternative, n_perm=40_000)
    sign = 1 if alternative == "greater" else -1
    observed = brute_statistic(sign * a, sign * b)
    assert r["statistic"] == pytest.approx(observed)
    hits = []
    for s in itertools.product([False, True], repeat=5):
        s = np.array(s)[:, None]
        hits.append(brute_statistic(sign * np.where(s, b, a), sign * np.where(s, a, b)) >= observed - 1e-12)
    assert r["p"] == pytest.approx(np.mean(hits), abs=0.01)


def test_swap_test_plus_one_and_missing_users():
    a = np.arange(40.0).reshape(20, 2) + 100
    b = np.arange(40.0).reshape(20, 2)
    a[0, 0] = np.nan
    r = stats.swap_test(a, b, n_perm=200)
    assert r["n_users"] == 19 and r["statistic"] == 1 and r["p"] == pytest.approx(1 / 201)


def test_lexical_scores_and_test_match_brute_force():
    rng = np.random.default_rng(2)
    n = 5
    flat = rng.random((2 * n, 2 * n))
    kernel = ((flat + flat.T) / 2).reshape(2, n, 2, n).transpose(0, 2, 1, 3)

    def scores(pick):
        return np.array([np.mean([kernel[pick[u], pick[v], u, v] for v in range(n) if v != u])
                         - kernel[pick[u], pick[u], u, u] for u in range(n)])

    picks = [np.array(s) for s in itertools.product([0, 1], repeat=n)]
    for s in picks:
        assert stats.lexical_scores(kernel, s[None].astype(float))[0] == pytest.approx(scores(s))
    dist = np.array([brute_statistic(scores(s), scores(1 - s)) for s in picks])
    r = stats.lexical_swap_test(kernel, n_perm=20_000)
    assert r["statistic"] == pytest.approx(dist[0])
    assert r["p"] == pytest.approx(np.mean(dist >= dist[0] - 1e-12), abs=0.015)
