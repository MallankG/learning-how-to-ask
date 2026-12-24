"""Statistical tests from appendix C (simulated evaluation) and appendix G.3 (pilot).

Score matrices are always ``users x runs``; missing scores are NaN.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

N_PERMUTATIONS = 50_000


def run_mean_std(scores: np.ndarray) -> tuple[float, float]:
    """Average over users within each run, then mean and sample std over runs."""
    runs = np.nanmean(np.asarray(scores, float), axis=0)
    return float(runs.mean()), float(runs.std(ddof=1)) if len(runs) > 1 else 0.0


def user_means(scores: np.ndarray) -> np.ndarray:
    """Average each user over runs. A user with no valid run becomes NaN."""
    x = np.asarray(scores, float)
    n = np.isfinite(x).sum(axis=1)
    return np.where(n > 0, np.nansum(x, axis=1) / np.maximum(n, 1), np.nan)


def paired_t(a: np.ndarray, b: np.ndarray, alternative: str = "two-sided") -> dict:
    """Paired t-test on per-user values, with the 95% interval of the mean difference a - b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = np.isfinite(a) & np.isfinite(b)
    diff = a[keep] - b[keep]
    n, mean = len(diff), float(diff.mean()) if len(diff) else float("nan")
    if n < 2 or np.ptp(diff) == 0:  # the t statistic is undefined
        return {"n": n, "diff": mean, "t": None, "p": None, "ci95": None}
    test = stats.ttest_rel(a[keep], b[keep], alternative=alternative)
    ci = stats.ttest_rel(a[keep], b[keep]).confidence_interval(0.95)
    return {"n": n, "diff": mean, "t": float(test.statistic), "p": float(test.pvalue),
            "ci95": [float(ci.low), float(ci.high)]}


def compare_to_strongest(scores: dict[str, np.ndarray], method: str, baselines: list[str]) -> dict | None:
    """One-sided paired t-test of ``method`` against the baseline with the highest mean score.

    All matrices must share the same user order.
    """
    baselines = [b for b in baselines if b in scores and b != method]
    if method not in scores or not baselines:
        return None
    best = max(baselines, key=lambda b: run_mean_std(scores[b])[0])
    test = paired_t(user_means(scores[method]), user_means(scores[best]), "greater")
    return {"method": method, "baseline": best, **test,
            "significant": test["p"] is not None and test["p"] < 0.05}


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    out = np.empty(len(p))
    out[order] = np.minimum(stepped, 1.0)
    return out


# ------------------------------------------------------------- label-swap permutation tests

def _wins(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """users x users matrix: summed over runs, how often x beats y (ties count one half)."""
    gt = x[:, None, :, None] > y[None, :, None, :]
    eq = x[:, None, :, None] == y[None, :, None, :]
    return (gt + 0.5 * eq).sum(axis=(2, 3))


def _swaps(n_users: int, n_perm: int, seed: int, chunk: int):
    rng = np.random.default_rng(seed)
    for start in range(0, n_perm, chunk):
        yield rng.integers(0, 2, (min(chunk, n_perm - start), n_users)).astype(float)


def _p_value(exceed: int, n_perm: int) -> float:
    return (1 + exceed) / (1 + n_perm)


def swap_test(a: np.ndarray, b: np.ndarray, alternative: str = "greater",
              n_perm: int = N_PERMUTATIONS, seed: int = 0) -> dict:
    """One-sided permutation test of P(a > b) + P(a = b) / 2 over all conversation pairs.

    Method labels are swapped within a user, moving all of the user's runs together. The statistic
    is a quadratic form in the swap vector, so no permutation re-ranks the scores.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    a, b = a[keep], b[keep]
    if len(a) == 0:
        return {"n_users": 0, "statistic": None, "p": None}
    if alternative == "less":
        a, b = -a, -b
    ab, aa, bb, ba = _wins(a, b), _wins(a, a), _wins(b, b), _wins(b, a)
    total = a.size * b.size
    observed = ab.sum() / total
    exceed = 0
    for s in _swaps(len(a), n_perm, seed, 5000):
        k = 1 - s  # s=1: this user's labels are swapped
        t = ((k @ ab) * k + (k @ aa) * s + (s @ bb) * k + (s @ ba) * s).sum(axis=1) / total
        exceed += int((t >= observed - 1e-12).sum())
    return {"n_users": len(a), "statistic": float(observed), "p": _p_value(exceed, n_perm)}


def lexical_scores(kernel: np.ndarray, pick: np.ndarray) -> np.ndarray:
    """Per-user diversity when user u contributes method ``pick[..., u]``.

    ``kernel[m, n, u, v]`` is the run-averaged divergence between (method m, user u) and
    (method n, user v). The score is the different-user mean minus the same-user value.
    """
    n = kernel.shape[-1]
    diag = np.arange(n)
    same = kernel[:, :, diag, diag]
    off = kernel.copy()
    off[:, :, diag, diag] = 0
    s, k = pick, 1 - pick
    by_method = [(k @ off[m, 0].T + s @ off[m, 1].T) / (n - 1) - same[m, m] for m in (0, 1)]
    return k * by_method[0] + s * by_method[1]


def lexical_swap_test(kernel: np.ndarray, n_perm: int = N_PERMUTATIONS, seed: int = 0) -> dict:
    """``swap_test`` for lexical diversity (method 0 greater than method 1).

    Comparison pools change when labels move, so every permutation recomputes all user scores.
    """
    n = kernel.shape[-1]
    if n < 2:
        return {"n_users": n, "statistic": None, "p": None}

    def statistic(s):
        x, y = lexical_scores(kernel, s), lexical_scores(kernel, 1 - s)
        # Rounding keeps swap-equivalent scores tied despite float noise.
        x, y = np.round(x, 10)[:, :, None], np.round(y, 10)[:, None, :]
        return ((x > y).sum(axis=(1, 2)) + 0.5 * (x == y).sum(axis=(1, 2))) / n**2

    observed = float(statistic(np.zeros((1, n)))[0])
    exceed = sum(int((statistic(s) >= observed - 1e-12).sum()) for s in _swaps(n, n_perm, seed, 250))
    return {"n_users": n, "statistic": observed, "p": _p_value(exceed, n_perm)}
