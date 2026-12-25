"""User simulator with behavioural controls (paper section 3.1 and appendix D)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

from .llm import ChatLLM
from .prompting import fill, render_history
from .schema import Controls, Instance, Turn

VERBOSITY_WORDS = (10, 20, 45, 80)
INFO_FACTS = (1, 1, 2, None)  # None: every directly relevant fact

# The paper describes these levels but does not print the descriptor strings, so the
# wording below is ours. The numeric budgets are the paper's.
READ_DESCRIPTORS = (
    "Level 0: address exactly one atomic request, and answer it only vaguely.",
    "Level 1: address exactly one atomic request, and answer it concretely.",
    "Level 2: address at most two atomic requests, and answer them concretely.",
    "Level 3: address every atomic request concretely.",
)
SHARE_DESCRIPTORS = (
    "Level 0: disclose at most one coarse, high-level grounded fact.",
    "Level 1: disclose at most one concrete grounded fact.",
    "Level 2: disclose at most two concrete grounded facts.",
    "Level 3: disclose all grounded facts directly relevant to the permitted requests.",
)


def _hash(*parts: object) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest(), 16)


def assign_controls(seed: int, uid: str, group: str, cooperative: bool = False) -> Controls:
    """Deterministic levels. ``group`` is the training-group id, or the run id in evaluation.

    The method name is deliberately not an input, so every method meets the same users.
    ``cooperative`` reproduces the uncontrolled simulator from section 6.
    """
    if cooperative:
        return Controls(3, 3, 3, 0)
    level = {c: _hash(seed, uid, group, c) % 4 for c in ("verbosity", "info", "attention")}
    return Controls(**level, selector=_hash(seed, uid, group, "selector") % 32)


def permitted_indices(m: int, controls: Controls) -> list[int]:
    """Zero-based request indices the simulator may address (appendix D.1)."""
    if m <= 0:
        return []
    if controls.attention == 3:
        return list(range(m))
    start = controls.selector % m
    count = min(m, 2 if controls.attention == 2 else 1)
    return [(start + i) % m for i in range(count)]


FIELDS = (
    "Atomic request count", "Permitted request indices", "Permitted request count",
    "Permitted request texts", "Response request supports", "Grounded fact count",
    "Response request dispositions", "Response word count", "Response",
)


@dataclass
class ParsedReply:
    response: str = ""
    fields: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _normalise(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def count_words(text: str) -> int:
    return len(text.split())


def parse_reply(raw: str) -> ParsedReply:
    out = ParsedReply()
    pattern = r"^\s*\**(" + "|".join(sorted(map(re.escape, FIELDS), key=len, reverse=True)) + r")\**\s*:\**"
    hits = list(re.finditer(pattern, raw, flags=re.MULTILINE))
    raw_fields: dict[str, str] = {}
    for i, h in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(raw)
        raw_fields.setdefault(h.group(1), raw[h.end():end].strip())
    out.response = raw_fields.get("Response", "").strip()
    for name in FIELDS[:-1]:
        value = raw_fields.get(name)
        if value is None:
            out.errors.append(f"missing line '{name}'")
            continue
        try:
            if name.endswith("count"):
                out.fields[name] = int(re.match(r"-?\d+", value).group())
            elif name.endswith("dispositions"):
                out.fields[name] = re.findall(r"FACT|ABSTAIN", value)
            else:
                out.fields[name] = json.loads(value)
                if not isinstance(out.fields[name], list):
                    raise ValueError
        except (ValueError, AttributeError):
            out.errors.append(f"line '{name}' could not be parsed")
    if not out.response:
        out.errors.append("missing spoken Response")
    return out


def validate(reply: ParsedReply, controls: Controls, hidden: str, question: str) -> list[str]:
    """Structural checks from appendix D. They check declared spans, not every claim."""
    if reply.errors:
        return list(reply.errors)
    f, errors = reply.fields, []
    m = f["Atomic request count"]
    idx, texts = f["Permitted request indices"], f["Permitted request texts"]
    supports, disp = f["Response request supports"], f["Response request dispositions"]
    expected = permitted_indices(m, controls)
    if idx != expected:
        errors.append(f"permitted indices must be {expected} for {m} requests, got {idx}")
    if f["Permitted request count"] != len(idx):
        errors.append("permitted request count does not match the index list")
    if not (len(texts) == len(supports) == len(disp) == len(idx)):
        errors.append("texts, supports, dispositions and indices must have equal lengths")
    if not all(isinstance(s, list) and all(isinstance(x, str) for x in s) for s in supports):
        return errors + ["supports must be a list of lists of strings"]
    spans = [_normalise(x) for s in supports for x in s]
    if f["Grounded fact count"] != len(spans):
        errors.append("grounded fact count does not match the number of support spans")
    budget = INFO_FACTS[controls.info]
    if budget is not None and len(spans) > budget:
        errors.append(f"at most {budget} grounded fact(s) allowed, got {len(spans)}")
    if len(set(spans)) != len(spans):
        errors.append("support spans must be distinct")
    source = f" {_normalise(hidden)} "
    for span in spans:
        if len(span.split()) < 2:
            errors.append(f"support span '{span}' needs at least two words")
        elif f" {span} " not in source:
            errors.append(f"support span '{span[:80]}' is not in the hidden information")
    for kind, s in zip(disp, supports):
        if (kind == "FACT") != bool(s):
            errors.append("FACT needs at least one support span and ABSTAIN needs none")
    words, limit = count_words(reply.response), VERBOSITY_WORDS[controls.verbosity]
    if words > limit:
        errors.append(f"the Response has {words} words, the limit is {limit}")
    # Recorded, not enforced: whether quoted request spans occur in the question.
    asked = _normalise(question)
    reply.fields["request_spans_found"] = all(_normalise(str(t)) in asked for t in texts)
    return errors


class LLMUser:
    """Frozen LLM playing the user, with up to three attempts per reply."""

    def __init__(self, llm: ChatLLM, temperature: float = 0.7, max_tokens: int = 700, attempts: int = 3):
        self.llm, self.temperature = llm, temperature
        self.max_tokens, self.attempts = max_tokens, attempts

    def reply(self, inst: Instance, controls: Controls, turns: list[Turn], question: str,
              seed: int = 0) -> Turn:
        names = ("Attending Doctor", "Triage nurse") if inst.task == "mediq" else ("Assistant", "User")
        history = render_history(turns + [Turn(question, "")], *names).rsplit(f"\n{names[1]}:", 1)[0]
        messages = [
            {"role": "system", "content": fill(f"{inst.task}_simulator_system")},
            {"role": "user", "content": fill(
                f"{inst.task}_simulator_user",
                user_history=inst.hidden, conversation_history=history,
                clause_selector=controls.selector,
                willingness_to_read_descriptor=READ_DESCRIPTORS[controls.attention],
                willingness_to_share_descriptor=SHARE_DESCRIPTORS[controls.info],
                length_descriptor=f"Level {controls.verbosity}: use at most "
                                  f"{VERBOSITY_WORDS[controls.verbosity]} words.",
            )},
        ]
        errors: list[str] = []
        response = ""
        for attempt in range(1, self.attempts + 1):
            raw = self.llm.chat(messages, temperature=self.temperature, max_tokens=self.max_tokens,
                                seed=_hash(seed, inst.uid, len(turns), attempt) % 2**31)
            parsed = parse_reply(raw)
            errors = validate(parsed, controls, inst.hidden, question)
            response = parsed.response or response
            if not errors:
                break
            messages = messages[:2] + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "Your output broke these constraints:\n- "
                 + "\n- ".join(errors) + "\nWrite the full output again, in the required format, "
                 "with every constraint satisfied."},
            ]
        return Turn(question, response or "I'm not sure about that.", sim_errors=errors, sim_attempts=attempt)


ROLES = {
    "exercise": "a user talking to an exercise coach. The hidden facts are your own life story",
    "mediq": "a triage nurse answering an attending doctor. The hidden facts are the patient's case",
    "bookrec": "a reader answering questions about your taste in books. The hidden facts are your past ratings "
               "(4-5 liked, 1-2 disliked) and reviews",
}
SPLIT_PROMPT = """List every separate piece of information this message asks for. Topics joined by "and", "or" or \
commas are separate. Copy a short phrase from the message for each one.

Message: {question}

Answer as JSON: {{"requests": ["...", "..."]}}"""
FACTS_SYSTEM = """You are {role}. You may use only the hidden facts, never guesses or outside knowledge.

HIDDEN FACTS
{hidden}"""
REPLY_PROMPT = """CONVERSATION SO FAR
{history}

Answer only this part of the last message: {requests}
{detail}
Use at most {facts} from the hidden facts. Be brief: {words} words at the very most. If the hidden facts do not answer it, say \
naturally that you don't know. Speak in the first person and never mention hidden facts.

Answer as JSON: {{"support": [an exact quote from the hidden facts for each fact you use, or nothing if they do \
not answer it], "response": "what you say"}}"""
STRINGS = {"type": "array", "items": {"type": "string"}}


def _object(**properties) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


class TwoStepUser:
    """The same limits as ``LLMUser``, for small models that cannot fill in its nine-line form. Not in the paper.

    Step 1 lists the requests. Code then picks which ones may be answered, and step 2 answers only those.
    """

    def __init__(self, llm: ChatLLM, temperature: float = 0.7, attempts: int = 3):
        self.llm, self.temperature, self.attempts = llm, temperature, attempts

    def requests(self, question: str, seed: int) -> list[str]:
        raw = self.llm.chat([{"role": "user", "content": SPLIT_PROMPT.format(question=question)}],
                            temperature=0.0, max_tokens=160, seed=seed,
                            schema=_object(requests={**STRINGS, "minItems": 1, "maxItems": 6}))
        try:
            found = [x.strip() for x in json.loads(raw)["requests"] if x.strip()]
        except (ValueError, KeyError, TypeError, AttributeError):
            found = []  # cut off or malformed: treat the message as one request
        return found or [question]

    def reply(self, inst: Instance, controls: Controls, turns: list[Turn], question: str, seed: int = 0) -> Turn:
        base = _hash(seed, inst.uid, len(turns)) % 2**30
        asked = self.requests(question, base)
        chosen = [asked[i] for i in permitted_indices(len(asked), controls)]
        budget, words = INFO_FACTS[controls.info], VERBOSITY_WORDS[controls.verbosity]
        vague = controls.attention == 0 or controls.info == 0
        prompt = REPLY_PROMPT.format(
            history=render_history(turns + [Turn(question, "")]).rsplit("\nUser:", 1)[0],
            requests=json.dumps(chosen, ensure_ascii=False), words=words,
            detail="Answer it only vaguely, without specifics." if vague else "Answer it concretely.",
            facts="every fact that answers it" if budget is None else f"{budget} fact{'s' * (budget > 1)}")
        messages = [{"role": "system", "content": FACTS_SYSTEM.format(role=ROLES[inst.task], hidden=inst.hidden)},
                    {"role": "user", "content": prompt}]
        schema = _object(support={**STRINGS, "maxItems": budget or 6}, response={"type": "string"})
        errors, response, source = [], "", f" {_normalise(inst.hidden)} "
        for attempt in range(1, self.attempts + 1):
            raw = self.llm.chat(messages, temperature=self.temperature, max_tokens=260, seed=base + attempt,
                                schema=schema)
            errors, said = self.check(raw, source, budget, words)
            response = said or response
            if not errors:
                break
            messages = messages[:2] + [{"role": "assistant", "content": raw}, {"role": "user", "content":
                "Problems:\n- " + "\n- ".join(errors) + "\nWrite the JSON again, corrected."}]
        return Turn(question, response or "I'm not sure about that.", sim_errors=errors, sim_attempts=attempt)

    @staticmethod
    def check(raw: str, source: str, budget: int | None, words: int) -> tuple[list[str], str]:
        try:
            reply = json.loads(raw)
            said, support = " ".join(reply["response"].split()), [s for s in reply["support"] if s.strip()]
        except (ValueError, KeyError, TypeError, AttributeError):
            return ["the output is not the requested JSON"], ""
        if not said:
            return ["the response is empty"], ""
        errors = [f'"{s[:80]}" is not an exact quote from the hidden facts' for s in support
                  if f" {_normalise(s)} " not in source or len(_normalise(s).split()) < 2]
        if budget is not None and len(support) > budget:
            errors.append(f"use at most {budget} fact(s), you used {len(support)}")
        if count_words(said) > words:
            errors.append(f"the response has {count_words(said)} words, the limit is {words}")
        return errors, said
