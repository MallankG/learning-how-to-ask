"""Conversation analyses: what the questions look like (section 5, appendices B.2 and F.5).

A *run* is a list of rows written by ``Rollout.record()``. ``runs`` is a list of such runs.
"""

from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np

from .llm import ChatLLM, LLMError, parallel
from .prompting import template

STOPWORDS = frozenset("""
a about above after again against all am an and any are aren't as at be because been before being below
between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each
few for from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers
herself him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself just let's me
more most mustn't my myself no nor not now of off on once only or other ought our ours ourselves out over own
same shan't she she'd she'll she's should shouldn't so some such than that that's the their theirs them
themselves then there there's these they they'd they'll they're they've this those through to too under
until up very was wasn't we we'd we'll we're we've were weren't what what's when when's where where's which
while who who's whom why why's will with won't would wouldn't you you'd you'll you're you've your yours
yourself yourselves
""".replace("'", "").split())


# ------------------------------------------------------------------------- lexical diversity

def question_words(row: dict) -> Counter:
    text = " ".join(t["question"] for t in row["turns"]).lower().replace("’", "").replace("'", "")
    return Counter(w for w in re.findall(r"[^\W_]+", text) if w not in STOPWORDS)


def pairwise_jsd(counts: list[Counter]) -> np.ndarray:
    """Jensen-Shannon divergence in bits between all pairs of nonempty word distributions.

    Words used by only one side contribute exactly half their mass, so only shared words need work.
    """
    out = np.ones((len(counts), len(counts)))
    postings: dict[str, list[tuple[int, float]]] = {}
    for i, c in enumerate(counts):
        total = sum(c.values())
        for w, n in c.items():
            postings.setdefault(w, []).append((i, n / total))
    for items in postings.values():
        idx = np.array([i for i, _ in items])
        p = np.array([x for _, x in items])[:, None]
        q, s = p.T, p + p.T
        out[np.ix_(idx, idx)] += 0.5 * (p * np.log2(2 * p / s) + q * np.log2(2 * q / s) - s)
    return np.clip(out, 0, 1)


def _words_by_user(runs: list[list[dict]]) -> dict[str, list[Counter]]:
    """Users with a nonempty question-word distribution in every run."""
    maps = [{r["uid"]: question_words(r) for r in run} for run in runs]
    shared = set.intersection(*(set(m) for m in maps)) if maps else set()
    return {u: [m[u] for m in maps] for u in sorted(shared) if all(m[u] for m in maps)}


def lexical_kernel(*methods: list[list[dict]]) -> tuple[np.ndarray, list[str]]:
    """``kernel[m, n, u, v]``: divergence averaged over ordered pairs of different runs.

    That average covers each unordered run pair with both assignments of the two users.
    """
    words = [_words_by_user(runs) for runs in methods]
    n_runs = len(methods[0])
    if n_runs < 2 or any(len(m) != n_runs for m in methods):
        raise ValueError("lexical diversity needs the same number of runs, at least two, per method")
    users = sorted(set.intersection(*(set(w) for w in words)))
    m, u = len(methods), len(users)
    if not u:
        return np.zeros((m, m, 0, 0)), users
    d = pairwise_jsd([c for w in words for x in users for c in w[x]]).reshape(m, u, n_runs, m, u, n_runs)
    off = 1 - np.eye(n_runs)
    return np.einsum("murnvs,rs->mnuv", d, off) / off.sum(), users


def lexical_diversity(runs: list[list[dict]]) -> dict:
    """Different-user minus same-user divergence, per user and averaged. Negatives are kept."""
    from .stats import lexical_scores

    kernel, users = lexical_kernel(runs)
    if len(users) < 2:
        return {"mean": None, "per_user": {}}
    scores = lexical_scores(np.tile(kernel, (2, 2, 1, 1)), np.zeros((1, len(users))))[0]
    return {"mean": float(scores.mean()), "per_user": dict(zip(users, map(float, scores)))}


# ----------------------------------------------------------------- question length and bundling

def question_length(runs: list[list[dict]]) -> float | None:
    """Mean policy tokens per question, pooled over all questions."""
    n = [t["n_tokens"] for run in runs for r in run for t in r["turns"]]
    return float(np.mean(n)) if n else None


_CLAUSE = re.compile(
    r"\b(?:and|or|also)\s+(?:also\s+)?(?:how|what|when|where|which|who|why|do|does|did|are|is|have|has|can|"
    r"could|would|will)\b", re.IGNORECASE)


def rule_based_request_count(question: str) -> int:
    """Crude offline stand-in for the LLM annotator: question marks plus joined question clauses.

    It misses bundles such as "genres and authors", so it undercounts and is not comparable with
    the paper's bundling numbers.
    """
    parts = [p for p in question.split("?")[:-1] if re.search(r"\w", p)] or [question]
    return sum(1 + len(_CLAUSE.findall(p)) for p in parts)


def add_rule_based_counts(rows: list[dict]) -> None:
    for r in rows:
        r["request_counts"] = [rule_based_request_count(t["question"]) for t in r["turns"]]


def bundling_rate(runs: list[list[dict]]) -> float | None:
    """Share of annotated turns that hold more than one atomic request."""
    n = [c for run in runs for r in run for c in r.get("request_counts") or [] if c is not None]
    return float(np.mean([c > 1 for c in n])) if n else None


def _mean(values) -> float:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else float("nan")


def conversation_scores(runs: list[list[dict]], metric: str, users: list[str]) -> np.ndarray:
    """users x runs matrix of per-conversation ``length`` or ``bundling`` (NaN if no questions)."""
    fn = {"length": lambda r: _mean(t["n_tokens"] for t in r["turns"]),
          "bundling": lambda r: _mean(None if c is None else float(c > 1)
                                      for c in r.get("request_counts") or [])}[metric]
    maps = [{r["uid"]: fn(r) for r in run} for run in runs]
    return np.array([[m.get(u, float("nan")) for m in maps] for u in users], float)


# ---------------------------------------------------------------------------- LLM annotation

ANSWER_FORMATS = ("broad_open", "focused_free", "specific_fact", "yes_no", "explicit_alternatives",
                  "rating_ordering", "other")
INFORMATION = ("fact_state_constraint", "preference_goal", "example_episode", "usual_behavior_context",
               "reason_explanation", "comparison_tradeoff", "hypothetical", "other")
FUNCTIONS = ("topic_introduction", "followup_elaboration", "clarification", "confirmation", "other")


def _json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object")
    obj = json.loads(match.group())
    if not isinstance(obj, dict):
        raise TypeError("not a JSON object")
    return obj


def _ask(llm: ChatLLM, system: str, payload: dict, check, attempts: int):
    messages = [{"role": "system", "content": template(system)},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    for i in range(attempts):
        raw = llm.chat(messages, temperature=0.0 if i == 0 else 0.7, max_tokens=4096, seed=i)
        try:
            return check(_json(raw))
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    raise LLMError(f"no valid {system} output")


def _check_requests(obj: dict, n_turns: int) -> list[list[dict]]:
    turns = obj["turns"]
    if [t["turn_index"] for t in turns] != list(range(1, n_turns + 1)):
        raise ValueError("turn indices changed")
    seen = set()
    for t in turns:
        for i, a in enumerate(t["atomic_requests"], 1):
            if a["request_index"] != i or not str(a["text"]).strip() or not isinstance(a["redundant"], bool):
                raise ValueError("bad request")
            ref = a["redundant_with"]
            if a["redundant"] != (ref is not None) \
                    or (ref is not None and (ref["turn_index"], ref["request_index"]) not in seen):
                raise ValueError("bad redundancy reference")
            seen.add((t["turn_index"], i))
    return [t["atomic_requests"] for t in turns]


def _check_types(obj: dict, requests: list[dict], question: str) -> list[dict]:
    out = obj["requests"]
    if [r["request_index"] for r in out] != [r["request_index"] for r in requests]:
        raise ValueError("requests changed")
    for r in out:
        info = r["information_sought"]
        if r["answer_format"] not in ANSWER_FORMATS or r["dialogue_function"] not in FUNCTIONS:
            raise ValueError("unknown label")
        if not isinstance(info, list) or not info or not set(info) <= set(INFORMATION) \
                or ("other" in info and len(info) > 1):
            raise ValueError("bad information_sought")
        if (r["answer_format"] == "explicit_alternatives") != (r["option_count"] >= 2):
            raise ValueError("bad option_count")
        if not r["evidence"] or r["evidence"] not in question:
            raise ValueError("evidence is not a quote")
    return out


def annotate_conversation(llm: ChatLLM, row: dict, conversation_id: str, attempts: int = 3) -> dict:
    """Atomic requests for the whole conversation, then question types turn by turn.

    ``requests`` is None if decomposition failed; an entry of ``types`` is None if that turn failed.
    """
    turns = row["turns"]
    if not turns:
        return {"requests": [], "types": []}
    try:
        requests = _ask(llm, "annotate_requests_system", {
            "conversation_id": conversation_id,
            "interviewer_turns": [{"turn_index": i, "text": t["question"]} for i, t in enumerate(turns, 1)],
        }, lambda o: _check_requests(o, len(turns)), attempts)
    except LLMError:
        return {"requests": None, "types": [None] * len(turns)}
    types: list[list[dict] | None] = []
    for i, (turn, reqs) in enumerate(zip(turns, requests)):
        if not reqs:
            types.append([])
            continue
        payload = {
            "prior_dialogue": [{"turn_index": j, "assistant": t["question"], "user": t["answer"]}
                               for j, t in enumerate(turns[:i], 1)],
            "current_question": turn["question"],
            "atomic_requests": [{"request_index": r["request_index"], "text": r["text"]} for r in reqs]}
        try:
            types.append(_ask(llm, "annotate_types_system", payload,
                              lambda o, r=reqs, q=turn["question"]: _check_types(o, r, q), attempts))
        except LLMError:
            types.append(None)
    return {"requests": requests, "types": types}


def annotate_rows(llm: ChatLLM, rows: list[dict], workers: int = 32) -> None:
    """Adds ``annotation`` and ``request_counts`` to each row in place. Methods are not revealed."""
    ids = [f"c{i:06d}" for i in range(len(rows))]
    for row, ann in zip(rows, parallel(lambda x: annotate_conversation(llm, *x), list(zip(rows, ids)), workers)):
        if isinstance(ann, LLMError):
            ann = {"requests": None, "types": [None] * len(row["turns"])}
        row["annotation"] = ann
        reqs = ann["requests"]
        row["request_counts"] = [None] * len(row["turns"]) if reqs is None else [len(r) for r in reqs]


def question_type_distributions(runs: list[list[dict]]) -> dict | None:
    """Figure 5: percentage of labels per dimension over all annotated atomic requests.

    A request may carry several information labels, so those are normalised by label count.
    """
    counts = {"answer_format": Counter(), "information_sought": Counter(), "dialogue_function": Counter()}
    n = redundant = n_req = 0
    for run in runs:
        for row in run:
            ann = row.get("annotation") or {}
            for reqs in ann.get("requests") or []:
                n_req += len(reqs)
                redundant += sum(r["redundant"] for r in reqs)
            for r in (x for turn in ann.get("types") or [] for x in turn or []):
                n += 1
                counts["answer_format"][r["answer_format"]] += 1
                counts["dialogue_function"][r["dialogue_function"]] += 1
                counts["information_sought"].update(set(r["information_sought"]))
    if not n:
        return None
    labels = {"answer_format": ANSWER_FORMATS, "information_sought": INFORMATION, "dialogue_function": FUNCTIONS}
    out = {k: {x: 100 * c[x] / sum(c.values()) for x in labels[k]} for k, c in counts.items()}
    return {**out, "n_requests": n, "redundant_pct": 100 * redundant / n_req}
