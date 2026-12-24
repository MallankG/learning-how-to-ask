"""Plain data containers shared by every stage."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Instance:
    """One user. ``hidden`` is f(u); the policy must never see it."""

    uid: str
    task: str
    hidden: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Instance:
        return cls(**d)


@dataclass(frozen=True)
class Controls:
    """Simulator behaviour, each level in 0..3, fixed for a whole conversation."""

    verbosity: int
    info: int
    attention: int
    selector: int


@dataclass
class Turn:
    question: str
    answer: str
    question_ids: list[int] = field(default_factory=list)
    sim_errors: list[str] = field(default_factory=list)
    sim_attempts: int = 1


@dataclass
class Rollout:
    instance: Instance
    controls: Controls
    turns: list[Turn] = field(default_factory=list)
    # Tokens of the final model turn that ended the conversation, if there was one.
    final_ids: list[int] = field(default_factory=list)
    final_text: str = ""
    status: str = "active"  # active | stopped | cap | violation | failed
    score: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    reward: float | None = None

    @property
    def n_turns(self) -> int:
        return len(self.turns)

    @property
    def valid(self) -> bool:
        return self.status != "failed" and self.reward is not None

    def record(self, **extra) -> dict:
        return {
            "uid": self.instance.uid,
            "controls": asdict(self.controls),
            "turns": [
                {"question": t.question, "answer": t.answer, "n_tokens": len(t.question_ids),
                 "sim_errors": t.sim_errors, "sim_attempts": t.sim_attempts}
                for t in self.turns
            ],
            "status": self.status,
            "final_text": self.final_text,
            "score": self.score,
            "metrics": self.metrics,
            "reward": self.reward,
            "n_turns": self.n_turns,
            **extra,
        }
