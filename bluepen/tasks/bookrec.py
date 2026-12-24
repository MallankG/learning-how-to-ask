"""BookRec: elicit reading taste, then rank held-out books among distractors (appendix E.3)."""

from __future__ import annotations

import bisect
import random
import re
from collections import defaultdict

from ..llm import ChatLLM, LLMError
from ..prompting import fill, render_history
from ..schema import Instance, Turn
from .mediq import _json_object

PRIMARY_METRIC = "hit1"  # training reward uses MRR, tables report HIT@1
NAMES = ("Interviewer", "Reader")


def observable_task(inst: Instance) -> str:
    return ("Interview a reader to learn reusable reading preferences. The future candidate books are "
            "deliberately unavailable.")


def policy_messages(inst: Instance, turns: list[Turn]) -> list[dict]:
    return [{"role": "system", "content": fill("bookrec_policy_system")},
            {"role": "user", "content": fill("bookrec_policy_user",
                                             conversation_history=render_history(turns, *NAMES))}]


def describe(book: dict, synopsis_chars: int = 500) -> str:
    author = f" by {book['author']}" if book.get("author") else ""
    return (f"{book['title']}{author}\n   Categories: {', '.join(book['categories'])}\n"
            f"   Synopsis: {book['synopsis'][:synopsis_chars]}")


def parse_ranking(text: str, n: int = 10) -> list[int]:
    obj = _json_object(text)
    ranking = obj.get("ranking")
    if set(obj) != {"ranking"} or not isinstance(ranking, list) \
            or any(type(x) is not int for x in ranking) or sorted(ranking) != list(range(1, n + 1)):
        raise ValueError("not a complete ranking")
    return ranking


def rank_one(llm: ChatLLM, conversation: str, cset: dict, attempts: int = 3) -> int:
    messages = [
        {"role": "system", "content": fill("bookrec_evaluator_system")},
        {"role": "user", "content": fill(
            "bookrec_evaluator_user", user_profile=conversation,
            candidate_descriptions="\n".join(f"{i}. {describe(b)}" for i, b in enumerate(cset["books"], 1)))}]
    for i in range(attempts):
        try:
            out = llm.chat(messages, temperature=0.0 if i == 0 else 0.7, max_tokens=80, seed=i)
            return parse_ranking(out, len(cset["books"])).index(cset["gold"]) + 1
        except (ValueError, TypeError, AttributeError):
            continue
    raise LLMError("no valid ranking")


def evaluate(llm, inst, conversation) -> tuple[float, dict]:
    ranks = [rank_one(llm, conversation, s) for s in inst.data["candidate_sets"]]
    mrr = sum(1 / r for r in ranks) / len(ranks)
    return mrr, {"ranks": ranks, "mrr": mrr, "hit1": sum(r == 1 for r in ranks) / len(ranks)}


def evaluate_turns(llm, inst, turns):
    return evaluate(llm, inst, render_history(turns, *NAMES))


def evaluate_oracle(llm, inst):
    return evaluate(llm, inst, inst.hidden)


# ---------------------------------------------------------------- data construction

def work_key(book: dict) -> str:
    """Different editions of one work share a key (normalised title + author)."""
    title = re.sub(r"[\(\[].*?[\)\]]", " ", book["title"]).split(":")[0]
    norm = lambda s: " ".join(re.findall(r"[a-z0-9]+", s.lower()))
    return f"{norm(title) or norm(book['title'])}|{norm(book.get('author') or '')}"


def complete(book: dict | None) -> bool:
    return bool(book and book["title"] and book["categories"] and len(book["synopsis"]) >= 80)


def render_interactions(rows: list[dict]) -> str:
    out = []
    for i, r in enumerate(rows, 1):
        b = r["book"]
        out.append(
            f"[{i}] Book: {b['title']}" + (f" by {b['author']}" if b.get("author") else "")
            + f"\nCategories: {', '.join(b['categories']) or 'unknown'}"
            + f"\nSynopsis: {b['synopsis'][:400] or 'not available'}"
            + f"\nMy rating: {r['rating']:.0f} out of 5\nMy review title: {r['title']}"
            + f"\nMy review: {r['text'][:800]}")
    return "\n\n".join(out)


class DistractorIndex:
    """Books by category path, with popularity deciles relative to each category."""

    def __init__(self, books: list[dict]):
        self.by_cat = defaultdict(list)
        for b in books:
            for depth in range(1, len(b["categories"]) + 1):
                self.by_cat[tuple(b["categories"][:depth])].append(b)
        self.cuts = {}
        for cat, items in self.by_cat.items():
            items.sort(key=lambda b: (b["n_ratings"], b["asin"]))
            self.cuts[cat] = [items[min(len(items) - 1, len(items) * d // 10)]["n_ratings"] for d in range(1, 10)]

    def candidates(self, gold: dict, rng: random.Random):
        """Same specific category and popularity decile first, then nearby deciles, then broader."""
        for depth in range(len(gold["categories"]), 0, -1):
            cat = tuple(gold["categories"][:depth])
            items = self.by_cat.get(cat)
            if not items:
                continue
            decile = lambda b, cat=cat: bisect.bisect_right(self.cuts[cat], b["n_ratings"])
            g = decile(gold)
            rings = defaultdict(list)
            for b in items:
                rings[abs(decile(b) - g)].append(b)
            for distance in sorted(rings):
                ring = rings[distance]
                rng.shuffle(ring)
                yield from ring


def make_instance(uid: str, reviews: list[dict], meta: dict, index: DistractorIndex, seed: int = 42,
                  n_gold: int = 10, n_hist: int = 10) -> Instance | None:
    rows = sorted((r for r in reviews), key=lambda r: (r["timestamp"], r["asin"]))
    for r in rows:
        r["book"] = meta.get(r["asin"])
    gold, seen = [], set()
    for r in reversed(rows):
        if r["rating"] >= 4 and complete(r["book"]):
            k = work_key(r["book"])
            if k not in seen:
                seen.add(k)
                gold.append(r)
                if len(gold) == n_gold:
                    break
    if len(gold) < n_gold:
        return None
    cutoff = min(r["timestamp"] for r in gold)
    history = [r for r in rows if r["timestamp"] < cutoff and r["book"] and r["book"]["title"]
               and work_key(r["book"]) not in seen][-n_hist:]
    if len(history) < n_hist:
        return None
    rng = random.Random(f"{seed}-{uid}")
    used = {work_key(r["book"]) for r in rows if r["book"]}
    owned = {r["asin"] for r in rows}
    positions = list(range(1, n_gold + 1))
    rng.shuffle(positions)
    sets = []
    for g, pos in zip(gold, positions):
        picks = []
        for b in index.candidates(g["book"], rng):
            k = work_key(b)
            if k in used or b["asin"] in owned or (b["year"] and b["year"] > g["year"]):
                continue
            used.add(k)
            picks.append(b)
            if len(picks) == 9:
                break
        if len(picks) < 9:
            return None
        picks.insert(pos - 1, g["book"])
        keep = ("asin", "title", "author", "categories", "synopsis")
        sets.append({"gold": pos, "books": [{k: b[k] for k in keep} for b in picks]})
    return Instance(uid, "bookrec", render_interactions(history), {"candidate_sets": sets})


def monitor_subset(test, n=32, seed=1234):
    return random.Random(seed).sample(test, min(n, len(test)))
