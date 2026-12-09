"""Data passed between the planner, the image provider, the critic and the API."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Brief:
    """What the user asked for. `must_include` is an optional checklist the critic scores against."""

    text: str
    style: str = "default"  # name of a reference picture under STYLE_PREFIX, e.g. "starry-night"
    aspect_ratio: str = "1:1"
    must_include: list[str] = field(default_factory=list)
    avoid: list[str] = field(default_factory=list)
    seed: int | None = None


@dataclass
class Plan:
    prompt: str
    negative_prompt: str
    aspect_ratio: str
    fidelity: float  # how strongly to copy the reference style, 0..1 (Style Guide only)
    checklist: list[str]
    rationale: str


@dataclass
class Critique:
    scores: dict[str, float]  # subject, composition, style, quality, brief_fit (0..10)
    overall: float
    missing: list[str]  # checklist items not visible in the image
    issues: list[str]
    revised_prompt: str
    revised_negative_prompt: str


@dataclass
class Round:
    index: int
    plan: Plan
    image_key: str
    seed: int | None
    critique: Critique | None
    image_seconds: float
    critic_seconds: float


@dataclass
class Usage:
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    image_calls: int = 0

    def add_llm(self, input_tokens: int, output_tokens: int) -> None:
        self.llm_calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens


@dataclass
class Result:
    job_id: str
    brief: Brief
    rounds: list[Round]
    best_round: int
    passed: bool
    stop_reason: str  # passed | max_rounds | blocked | no_improvement | critic_unavailable
    usage: Usage
    total_seconds: float

    @property
    def best(self) -> Round:
        return self.rounds[self.best_round]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["best_image_key"] = self.best.image_key
        return d


class ImageBlocked(Exception):
    """The image model's safety filter refused the prompt."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class BriefRejected(ValueError):
    """The brief failed input validation before any model was called."""
