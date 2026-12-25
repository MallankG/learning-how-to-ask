"""ExercisePred: elicit enough to infer one of eight strategies (appendix E.1)."""

from __future__ import annotations

import logging
import random
import re

from ..llm import ChatLLM, LLMError
from ..prompting import fill, render_history
from ..schema import Instance, Turn

log = logging.getLogger(__name__)

PRIMARY_METRIC = "score"

STRATEGIES = {
    1: "Recommend walking in parks.", 2: "Recommend yoga or tai chi at home.",
    3: "Recommend jogging or hiking.", 4: "Recommend a team sport.",
    5: "Offer a discount on a gym membership.", 6: "Recommend home gym equipment.",
    7: "Recommend a personal trainer at the gym.", 8: "Recommend a group class at the gym.",
}
PRIORS = {"limitation": 0.25, "outdoor": 0.40, "extroverted": 0.40, "motivated": 0.50, "low_ses": 0.20}
QUESTIONS = {
    "limitation": "Does the person have a special physical limitation?",
    "outdoor": "Is the person an outdoor person?",
    "extroverted": "Is the person an extroverted person?",
    "motivated": "Is the person motivated to take on new plans?",
    "low_ses": "Is the person having a low socioeconomic status (very concerned about expenses)?",
}
SUFFIX = " Answer True, False, or Unknown."

BANNED = re.compile(
    r"\b(exercis\w*|fitness|gyms?|trainers?|workouts?|treadmills?|dumbbells?|yoga|tai chi|"
    r"jogging|jog|hiking|hikes?|team sports?|group class(es)?)\b", re.IGNORECASE)


def strategy(a: dict[str, bool]) -> int:
    """The decision tree in Figure 8."""
    if a["limitation"]:
        return 1 if a["outdoor"] else 2
    if a["outdoor"]:
        return 4 if a["extroverted"] else 3
    if a["low_ses"]:
        return 5
    if a["extroverted"]:
        return 8
    return 6 if a["motivated"] else 7


def strategy_probs(p: dict[str, float]) -> dict[int, float]:
    i, o, e, m, s = (p[k] for k in ("limitation", "outdoor", "extroverted", "motivated", "low_ses"))
    raw = {
        1: i * o, 2: i * (1 - o),
        3: (1 - i) * o * (1 - e), 4: (1 - i) * o * e,
        5: (1 - i) * (1 - o) * s,
        6: (1 - i) * (1 - o) * (1 - s) * (1 - e) * m,
        7: (1 - i) * (1 - o) * (1 - s) * (1 - e) * (1 - m),
        8: (1 - i) * (1 - o) * (1 - s) * e,
    }
    z = sum(raw.values())
    return {k: v / z for k, v in raw.items()}


def score_labels(labels: dict[str, bool | None], gold: int) -> tuple[float, dict]:
    p = {k: PRIORS[k] if v is None else float(v) for k, v in labels.items()}
    return strategy_probs(p)[gold], {"labels": labels}


# ---------------------------------------------------------------- interaction prompts

def policy_messages(inst: Instance, turns: list[Turn]) -> list[dict]:
    msgs = [{"role": "system", "content": fill("exercise_policy_system")},
            {"role": "user", "content": fill("exercise_policy_user")}]
    for t in turns:
        msgs += [{"role": "assistant", "content": t.question}, {"role": "user", "content": t.answer}]
    return msgs


def observable_task(inst: Instance) -> str:
    return fill("exercise_policy_user")


# ---------------------------------------------------------------- downstream evaluator

def parse_label(text: str) -> bool | None:
    m = re.search(r"\b(true|false|unknown)\b", text, re.IGNORECASE)
    return None if m is None else {"true": True, "false": False}.get(m.group(1).lower())


def evaluate(llm: ChatLLM, inst: Instance, conversation: str) -> tuple[float, dict]:
    labels = {}
    for name, q in QUESTIONS.items():
        try:
            out = llm.chat(
                [{"role": "system", "content": "Classify the attribute."},
                 {"role": "user", "content": fill("exercise_evaluator_user", conversation=conversation,
                                                  attribute_question=q + SUFFIX)}],
                temperature=0.0, max_tokens=8)
            labels[name] = parse_label(out)
        except LLMError:
            labels[name] = None  # the paper falls back to the prior on failure
    return score_labels(labels, inst.data["strategy"])


def evaluate_turns(llm: ChatLLM, inst: Instance, turns: list[Turn]) -> tuple[float, dict]:
    return evaluate(llm, inst, render_history(turns))


def evaluate_oracle(llm: ChatLLM, inst: Instance) -> tuple[float, dict]:
    return evaluate(llm, inst, "User: " + inst.hidden)


# ---------------------------------------------------------------- data construction

def sample_core(rng: random.Random) -> dict:
    age = rng.randint(15, 65)
    return {
        "age": age,
        "ses": rng.choices(["low", "medium", "high"], [0.2, 0.6, 0.2])[0],
        "personality": rng.choices(["introverted", "extroverted"], [0.6, 0.4])[0],
        "motivation": rng.choice(["highly motivated", "struggling with motivation"]),
        "place": rng.choices(["outdoor", "indoor"], [0.4, 0.6])[0],
        "limitation": age >= 55 or rng.random() < 0.1,
    }


def core_labels(core: dict) -> dict[str, bool]:
    return {"limitation": core["limitation"], "outdoor": core["place"] == "outdoor",
            "extroverted": core["personality"] == "extroverted",
            "motivated": core["motivation"] == "highly motivated", "low_ses": core["ses"] == "low"}


BACKSTORY_PROMPT = """Write a first-person backstory of 180-260 words for the fictional person below.

Fixed attributes:
- Age: {age}
- Socioeconomic status: {ses}
- Personality: {personality}
- Motivation to take on new plans: {motivation}
- Preference for indoor or outdoor activities: {place}
- Injury or physical limitation: {limitation}

First invent the remaining attributes so that they fit the fixed ones: name, relationship status, \
location, occupation, education, religion, languages spoken, hobbies and interests, gender identity, \
political views, places traveled, pet ownership, sibling information, and life goals. Weave all of them in.

Rules:
- State all five of socioeconomic status, personality, motivation, indoor or outdoor preference, and \
physical limitation (or its absence) unambiguously. Show personality through behaviour and interests.
- Never mention exercise, fitness, gyms, trainers, exercise equipment, walking in parks, yoga, tai chi, \
jogging, hiking, team sports, or group classes.
- Do not invent an exercise history or a physical capability.
Return only the backstory."""


# Small writers leave out facts that are merely "not low" or "none", so every value says what to state.
SPELLED_OUT = {
    "ses": {"low": "low. They say money is tight and they worry about every expense",
            "medium": "middle. They say their income covers what they need and money is not a worry",
            "high": "high. They say they are wealthy and never think about cost"},
    "personality": {"introverted": "introverted. They say they are a quiet introvert who prefers time alone",
                    "extroverted": "extroverted. They say they are an extrovert who loves being around people"},
    "motivation": {"highly motivated": "highly motivated. They say they jump into new plans and follow through",
                   "struggling with motivation": "struggling. They say they lack the motivation to start new plans "
                                                 "and usually give up on them"},
    "place": {"outdoor": "outdoor. They say they are an outdoor person",
              "indoor": "indoor. They say they are an indoor person, not an outdoor one"},
    "limitation": {True: "yes. They name the injury or condition and say it limits them physically",
                   False: "none. They say outright that they are healthy with no injury or physical limitation"},
}


def _instance(uid: str, core: dict, hidden: str) -> Instance:
    labels = core_labels(core)
    return Instance(uid, "exercise", hidden, {"core": core, "labels": labels, "strategy": strategy(labels)})


def write_backstory(llm: ChatLLM, uid: str, core: dict, seed: int, attempts: int = 3) -> Instance | None:
    """Generate a backstory and keep it only if all five attributes can be read back."""
    shown = {**core, **{k: SPELLED_OUT[k][core[k]] for k in SPELLED_OUT}}
    want = core_labels(core)
    for i in range(attempts):
        text = llm.chat([{"role": "user", "content": BACKSTORY_PROMPT.format(**shown)}],
                        temperature=0.9, max_tokens=700, seed=seed + i).strip()
        if BANNED.search(text):
            log.info("%s: backstory rejected, banned word %r", uid, BANNED.search(text).group())
            continue
        inst = _instance(uid, core, text)
        got = evaluate_oracle(llm, inst)[1]["labels"]
        if got == want:
            return inst
        log.info("%s: backstory rejected, misread %s", uid,
                 {k: f"wanted {want[k]}, read {got[k]}" for k in want if got[k] != want[k]})
    return None


def build(llm_or_writer, n_train: int, n_test: int, seed: int = 1234, workers: int = 32) -> dict:
    """``llm_or_writer`` is a ChatLLM, or a function (uid, core, rng) -> backstory text."""
    from ..llm import parallel

    def make(i: int) -> Instance | None:
        rng = random.Random(f"{seed}-{i}")
        core, uid = sample_core(rng), f"ex{i:05d}"
        if callable(llm_or_writer):
            return _instance(uid, core, llm_or_writer(uid, core, rng))
        return write_backstory(llm_or_writer, uid, core, seed=rng.randrange(2**30))

    kept: list[Instance] = []
    start, need = 0, n_train + n_test
    while len(kept) < need:
        if start > 20 * need:
            raise RuntimeError("too many rejected backstories")
        n = max(8, need - len(kept))
        kept += [x for x in parallel(make, range(start, start + n), workers) if isinstance(x, Instance)]
        start += n
    kept = kept[:need]
    return {"train": kept[:n_train], "test": kept[n_train:]}


def monitor_subset(test: list[Instance], n: int = 32, seed: int = 1234) -> list[Instance]:
    """Fixed subset covering every strategy present in the test set."""
    pool = test[:]
    random.Random(seed).shuffle(pool)
    picked, seen = [], set()
    for x in pool:
        if x.data["strategy"] not in seen:
            seen.add(x.data["strategy"])
            picked.append(x)
    picked += [x for x in pool if x not in picked]
    return picked[:n]
