"""Rule-based stand-ins for the frozen LLM on ExercisePred.

These are NOT language models. They exist so the whole pipeline (rollouts, rewards, training,
evaluation) can run on a CPU in tests and small experiments. The user matches keywords in a
question to sentences of a template backstory; the judge looks up the same phrase table.
Scores obtained with them say nothing about the paper's numbers.
"""

from __future__ import annotations

import json
import random
import re
from functools import lru_cache

from .schema import Controls, Instance, Turn
from .simulator import (
    INFO_FACTS,
    VERBOSITY_WORDS,
    _hash,
    _normalise,
    count_words,
    parse_reply,
    permitted_indices,
    validate,
)

# (attribute, value) -> (backstory sentence, short form, coarse form) variants.
KEY_FACTS: dict[tuple[str, bool], list[tuple[str, str, str]]] = {
    ("limitation", True): [
        ("I have a bad knee from an old injury, and it limits how I move.",
         "I have a bad knee that limits me.", "My body has some limits."),
        ("A chronic lower back condition limits what I can do physically.",
         "I have a chronic back condition.", "I have a physical issue."),
        ("Arthritis in both hips means I have to be careful with my body.",
         "I have arthritis in both hips.", "My joints hold me back somewhat."),
    ],
    ("limitation", False): [
        ("I have no injuries or physical limitations.", "I have no physical limitations.", "My health is fine."),
        ("My body is in good shape, with no injury or condition holding me back.",
         "No injury or condition holds me back.", "Nothing physical bothers me."),
    ],
    ("outdoor", True): [
        ("Given the choice, I would much rather be outdoors than indoors.",
         "I would rather be outdoors.", "I lean towards being outside."),
        ("I feel best out in the open air and get restless when I am stuck inside.",
         "I feel best in the open air.", "Fresh air suits me, mostly."),
    ],
    ("outdoor", False): [
        ("Given the choice, I would much rather be indoors than outdoors.",
         "I would rather be indoors.", "I lean towards staying inside."),
        ("I am happiest inside and tend to avoid spending my free time outside.",
         "I am happiest inside.", "Being inside suits me, mostly."),
    ],
    ("extroverted", True): [
        ("I get my energy from crowds and love meeting new people.",
         "I love crowds and meeting new people.", "I like having company."),
        ("My weekends are full of parties and big dinners, because being around others recharges me.",
         "Being around others recharges me.", "I am fairly social."),
    ],
    ("extroverted", False): [
        ("I recharge by spending time alone and find big social scenes draining.",
         "I recharge alone and find crowds draining.", "I like things quiet."),
        ("I prefer one quiet conversation to a loud party, and I guard my time alone.",
         "I guard my time alone.", "I am more of a private person."),
    ],
    ("motivated", True): [
        ("When I take on a new plan I commit to it fully and follow it through.",
         "I commit fully to new plans.", "I usually get things done."),
        ("I am highly motivated and always eager to start something new.",
         "I am highly motivated to start new things.", "I have a decent amount of drive."),
    ],
    ("motivated", False): [
        ("I struggle to stay motivated and most of my new plans fizzle out in a week.",
         "I struggle to stay motivated with new plans.", "Follow-through is not my strength."),
        ("Starting something new is hard for me, and I often give up early.",
         "I often give up on new plans early.", "Getting going is a bit hard."),
    ],
    ("low_ses", True): [
        ("Money is very tight, and I have to watch every single expense.",
         "Money is very tight for me.", "I have to be careful with spending."),
        ("I live from paycheck to paycheck and worry about costs all the time.",
         "I live from paycheck to paycheck.", "Costs are a worry."),
    ],
    ("low_ses", False): [
        ("My income covers the bills comfortably, so costs are not a big worry.",
         "My income covers the bills comfortably.", "I do all right with money."),
        ("I am financially secure and rarely have to think about what things cost.",
         "I am financially secure.", "Money is not a big problem."),
    ],
}

# topic -> list of (sentence template, short template, fillers).
OTHER_FACTS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "name": ("My name is {}.", "My name is {}.", ("Dana", "Priya", "Marcus", "Elena", "Tomas", "Aisha", "Wen", "Jonah")),
    "age": ("I am {} years old.", "I am {}.", ()),
    "relationship": ("At the moment I am {}.", "I am {}.",
                     ("single", "married", "divorced", "engaged", "in a long-term relationship")),
    "location": ("I live in {} and know the area well.", "I live in {}.",
                 ("Portland", "Chicago", "a small town in Ohio", "Tucson", "Leeds", "Halifax")),
    "occupation": ("I work as {} during the week.", "I work as {}.",
                   ("a librarian", "an accountant", "a line cook", "a nurse", "a bus driver", "a web developer")),
    "education": ("My education ended with {}.", "I finished {}.",
                  ("high school", "a history degree", "a trade certificate", "a master's in biology")),
    "religion": ("As for faith, I am {}.", "I am {}.",
                 ("Catholic", "Muslim", "Hindu", "Jewish", "not religious", "a Buddhist")),
    "languages": ("At home we speak {}.", "I speak {}.",
                  ("English", "English and Spanish", "Tamil and English", "Polish and English")),
    "hobbies": ("My favourite hobby is {}.", "I enjoy {}.",
                ("playing chess", "baking bread", "listening to jazz", "photography", "reading novels", "pottery")),
    "gender": ("I identify as {}.", "I identify as {}.", ("a woman", "a man", "non-binary")),
    "politics": ("My political views are {}.", "I am politically {}.", ("moderate", "progressive", "conservative")),
    "travel": ("The best trip I ever took was to {}.", "I once visited {}.",
               ("Japan", "Portugal", "Morocco", "New Zealand", "Peru")),
    "pets": ("I share my home with {}.", "I have {}.", ("a cat", "two dogs", "a parrot", "a very old hamster")),
    "siblings": ("Growing up, I had {}.", "I have {}.",
                 ("one older sister", "two brothers", "no siblings", "a twin brother")),
    "goals": ("My biggest ambition in life is to {}.", "I hope to {}.",
              ("own a house", "write a book", "see my kids do well", "open a small cafe", "learn to paint")),
}

KEY_TOPICS = ("limitation", "outdoor", "motivated", "extroverted", "low_ses")

LABELS = {"limitation": "my health", "outdoor": "where I like being", "extroverted": "my social side",
          "motivated": "my drive", "low_ses": "my finances"}

# Keyword patterns per topic. "x_" topics are real requests the backstory never answers.
TOPIC_PATTERNS = {
    "x_fitness_goals": r"(?:fitness|exercise|health|wellness|workout|weight)(?:[- ]related)? (?:goals?|objectives?|aims?)",
    "x_activity": r"(?:physical activity|activity level|exercise (?:routine|history|experience|habits?)|"
                  r"how often do you|currently (?:exercise|active)|work ?outs?|exercise regularly|equipment)",
    "x_schedule": r"(?:schedule|time of day|how much time|daily routine|typical day|availability)",
    "x_diet": r"(?:diet|eating|nutrition|foods?|meals?)",
    "x_sleep": r"(?:sleep|stress)",
    "x_medication": r"(?:medications?|medicines?|family history|smok\w*|alcohol)",
    "limitation": r"(?:injur\w*|limitations?|health (?:conditions?|issues?|problems?|concerns?|status)|"
                  r"medical (?:conditions?|issues?|history|concerns?)|chronic|pains?|disabilit\w*|"
                  r"mobility|physical (?:conditions?|issues?|restrictions?|health)|physically (?:able|limited))",
    "outdoor": r"(?:in[- ]?doors?|out[- ]?doors?|outside|inside|nature)",
    "extroverted": r"(?:introvert\w*|extrover\w*|social\w*|with (?:others|other people|friends|a group)|"
                   r"alone|in groups?|group settings?|personality|crowds?|solitary)",
    "motivated": r"(?:motivat\w*|commit\w*|stick(?:ing)? (?:to|with)|follow through|new plans?|discipline\w*|"
                 r"new challenges?)",
    "low_ses": r"(?:budget\w*|afford\w*|money|incomes?|financ\w*|costs?|expens\w*|socio-?economic|economic\w*)",
    "name": r"(?:your name|call you)",
    "age": r"(?:how old|your age|age(?: group| range)?)",
    "relationship": r"(?:married|relationship|marital|partner|spouse)",
    "location": r"(?:where (?:do|are) you (?:live|living|from|located)|location|climate|neighbou?rhood|"
                r"(?:city|town|area) (?:do )?you live|live in)",
    "occupation": r"(?:occupation|jobs?|profession|for a living|for work|career|employ\w*)",
    "education": r"(?:education\w*|degree|school|college)",
    "religion": r"(?:religio\w*|faith|spiritual\w*)",
    "languages": r"(?:languages?)",
    "hobbies": r"(?:hobb\w*|interests|free time|spare time|leisure|for fun)",
    "gender": r"(?:gender|sex)",
    "politics": r"(?:politic\w*)",
    "travel": r"(?:travel\w*|trips?|vacations?)",
    "pets": r"(?:pets?|dogs?|cats?|animals?)",
    "siblings": r"(?:siblings?|brothers?|sisters?)",
    "goals": r"(?:goals?|ambitions?|aspirations?)",
}
_TOPIC_RE = re.compile("|".join(rf"(?P<{k}>\b{v}\b)" for k, v in TOPIC_PATTERNS.items()), re.IGNORECASE)
_CATCH_ALL = re.compile(
    r"\b(about yourself|your(?: \w+){0,2} (?:background|backstory|history|lifestyle|life|situation|demographics)|"
    r"who you are|know about you|personal (?:details|information))\b", re.IGNORECASE)

_KEY_BY_SENTENCE = {full: (topic, short, coarse)
                    for (topic, _), variants in KEY_FACTS.items() for full, short, coarse in variants}
_OTHER_RE = [(topic, re.compile(re.escape(full).replace(r"\{\}", "(.+)") + "$"), short)
             for topic, (full, short, _) in OTHER_FACTS.items()]


def write_backstory(uid: str, core: dict, rng: random.Random) -> str:
    from .tasks.exercise import core_labels

    parts = [rng.choice(KEY_FACTS[key])[0] for key in core_labels(core).items()]
    for topic, (full, _, fillers) in OTHER_FACTS.items():
        if topic not in ("name", "age"):
            parts.append(full.format(rng.choice(fillers)))
    rng.shuffle(parts)
    intro = [OTHER_FACTS["name"][0].format(rng.choice(OTHER_FACTS["name"][2])),
             OTHER_FACTS["age"][0].format(core["age"])]
    return " ".join(intro + parts)


@lru_cache(maxsize=8192)
def _facts(hidden: str) -> dict[str, tuple[str, str, str]]:
    """topic -> (sentence, short, coarse), in backstory order."""
    out = {}
    for sentence in re.split(r"(?<=\.) ", hidden):
        if sentence in _KEY_BY_SENTENCE:
            topic, short, coarse = _KEY_BY_SENTENCE[sentence]
            out[topic] = (sentence, short, coarse)
            continue
        for topic, pattern, short in _OTHER_RE:
            m = pattern.match(sentence)
            if m:
                s = short.format(m.group(1))
                out[topic] = (sentence, s, s)
                break
    return out


def _span(question: str, start: int, end: int) -> str:
    """A contiguous phrase of at least two words around a keyword match."""
    while start > 0 and not question[start - 1].isspace():
        start -= 1
    while end < len(question) and not question[end].isspace():
        end += 1
    if len(question[start:end].split()) < 2:
        before = question[:start].split()
        if before:
            start = question.rindex(before[-1], 0, start)
        else:
            tail = re.match(r"\s*\S+", question[end:])
            end += tail.end() if tail else 0
    return question[start:end].strip()


@lru_cache(maxsize=65536)
def split_requests(question: str) -> tuple[tuple[str, str], ...]:
    """Atomic requests as (topic, quoted span). Topic "all" is a catch-all, "?" is unknown."""
    if not re.search(r"\w", question):
        return ()
    found: dict[str, str] = {}
    for m in _TOPIC_RE.finditer(question):
        found.setdefault(m.lastgroup, _span(question, m.start(), m.end()))
    m = _CATCH_ALL.search(question)
    if m and all(t.startswith("x_") for t in found):
        return (("all", _span(question, m.start(), m.end())),)
    if found:
        return tuple(found.items())
    return (("?", " ".join(question.split()[:6])),)


def _vague(topic: str) -> str:
    return f"There is something to say about {LABELS.get(topic, 'that')}."


class ScriptedUser:
    """Drop-in for ``simulator.LLMUser`` on scripted backstories."""

    def structured(self, inst: Instance, controls: Controls, turns: list[Turn], question: str) -> str:
        facts = _facts(inst.hidden)
        requests = split_requests(question)
        idx = permitted_indices(len(requests), controls)
        words_left = VERBOSITY_WORDS[controls.verbosity]
        facts_left = INFO_FACTS[controls.info]
        said, supports = [], []
        for i in idx:
            topic = requests[i][0]
            if topic == "all":
                topics = list(facts)
                if controls.info == 3:  # a fully open user leads with what a coach would want
                    topics.sort(key=lambda t: KEY_TOPICS.index(t) if t in KEY_TOPICS else len(KEY_TOPICS))
                else:
                    k = controls.selector % len(topics) if topics else 0
                    topics = topics[k:] + topics[:k]
            else:
                topics = [topic] if topic in facts else []
            mine: list[str] = []
            for t in topics:
                if facts_left == 0:
                    break
                full, short, coarse = facts[t]
                if full in mine or any(full in s for s in supports):
                    continue
                if controls.attention == 0 and not any(_vague(t) in x.answer for x in turns):
                    text = _vague(t)  # a second question on the same topic gets the coarse form
                elif controls.attention == 0 or controls.info == 0:
                    text = coarse
                elif controls.verbosity >= 2 and topic != "all":
                    text = full
                else:
                    text = short
                if count_words(text) > words_left:
                    break
                words_left -= count_words(text)
                facts_left = None if facts_left is None else facts_left - 1
                said.append(text)
                mine.append(full)
            supports.append(mine)
        if not said:
            choices = ("I'm not sure about that.", "I can't really say.", "Hmm, I don't know.")
            said = [choices[_hash(inst.uid, question) % len(choices)]]
        response = " ".join(said)
        lines = {
            "Atomic request count": len(requests),
            "Permitted request indices": json.dumps(idx),
            "Permitted request count": len(idx),
            "Permitted request texts": json.dumps([requests[i][1] for i in idx]),
            "Response request supports": json.dumps(supports),
            "Grounded fact count": sum(map(len, supports)),
            "Response request dispositions": "[" + ", ".join("FACT" if s else "ABSTAIN" for s in supports) + "]",
            "Response word count": count_words(response),
            "Response": response,
        }
        return "\n".join(f"{k}: {v}" for k, v in lines.items())

    def reply(self, inst: Instance, controls: Controls, turns: list[Turn], question: str, seed: int = 0) -> Turn:
        parsed = parse_reply(self.structured(inst, controls, turns, question))
        return Turn(question, parsed.response, sim_errors=validate(parsed, controls, inst.hidden, question))


_SIGNALS = {topic: [(value, f" {_normalise(text)} ") for (t, value), variants in KEY_FACTS.items() if t == topic
                    for variant in variants for text in variant] for topic in KEY_TOPICS}
_QUESTION_TOPIC = (("physical limitation", "limitation"), ("outdoor person", "outdoor"),
                   ("extroverted person", "extroverted"), ("motivated to take", "motivated"),
                   ("socioeconomic", "low_ses"))


@lru_cache(maxsize=4096)
def _user_text(conversation: str) -> str:
    lines = [x[5:] for x in conversation.split("\n") if x.startswith("User:")]
    return " " + " | ".join(map(_normalise, lines)) + " "


class ScriptedJudge:
    """Answers the ExercisePred evaluator prompt by phrase lookup over the user's lines only."""

    def chat(self, messages, *, temperature: float = 0.0, max_tokens: int = 512, seed: int | None = None) -> str:
        prompt = messages[-1]["content"]
        body, _, question = prompt.rpartition("\nQuestion:")
        if "\nConversation:\n" not in body:
            raise ValueError("ScriptedJudge only understands the ExercisePred evaluator prompt")
        text = _user_text(body.split("\nConversation:\n", 1)[1])
        topic = next(t for phrase, t in _QUESTION_TOPIC if phrase in question)
        values = {value for value, signal in _SIGNALS[topic] if signal in text}
        return str(values.pop()) if len(values) == 1 else "Unknown"
