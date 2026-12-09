"""Planner and critic: the two Claude steps around the image model."""
from __future__ import annotations

import json
from dataclasses import asdict

from .llm import JsonLLM, LLMUnavailable
from .prompts import CRITIC_SYSTEM, CRITIQUE_SCHEMA, PLAN_SCHEMA, PLANNER_SYSTEM, SCORE_WEIGHTS
from .schemas import Brief, Critique, Plan, Usage

DEFAULT_NEGATIVE = "blurry, low quality, watermark, signature, garbled text, extra limbs, deformed"


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def plan(llm: JsonLLM, brief: Brief, effort: str, usage: Usage) -> Plan:
    """Brief -> prompt plan. Falls back to the raw brief if Claude is unavailable."""
    text = "<input>" + json.dumps({"brief": asdict(brief)}) + "</input>"
    try:
        reply = llm.call(system=PLANNER_SYSTEM, text=text, schema=PLAN_SCHEMA, effort=effort, max_tokens=4000)
    except LLMUnavailable as e:
        return Plan(
            prompt=brief.text,
            negative_prompt=", ".join([DEFAULT_NEGATIVE, *brief.avoid]),
            aspect_ratio=brief.aspect_ratio,
            fidelity=0.5,
            checklist=brief.must_include or [brief.text],
            rationale=f"planner unavailable, used the brief as written ({e})",
        )
    usage.add_llm(reply.input_tokens, reply.output_tokens)
    d = reply.data
    checklist = list(dict.fromkeys([*d["checklist"], *brief.must_include]))  # never drop a must_include item
    return Plan(
        prompt=d["prompt"].strip(),
        negative_prompt=d["negative_prompt"].strip() or DEFAULT_NEGATIVE,
        aspect_ratio=brief.aspect_ratio,
        fidelity=_clamp(d["fidelity"], 0.0, 1.0),
        checklist=checklist,
        rationale=d["rationale"],
    )


def overall(scores: dict[str, float]) -> float:
    return round(sum(SCORE_WEIGHTS[k] * _clamp(scores[k], 0, 10) for k in SCORE_WEIGHTS), 2)


def critique(llm: JsonLLM, brief: Brief, p: Plan, image_png: bytes, effort: str, usage: Usage) -> Critique:
    """Image + brief -> scores, missing checklist items and a revised prompt. Raises LLMUnavailable."""
    text = "<input>" + json.dumps(
        {
            "brief": brief.text,
            "checklist": p.checklist,
            "avoid": brief.avoid,
            "prompt": p.prompt,
            "negative_prompt": p.negative_prompt,
        }
    ) + "</input>"
    reply = llm.call(
        system=CRITIC_SYSTEM, text=text, schema=CRITIQUE_SCHEMA, effort=effort, images=[image_png], max_tokens=6000
    )
    usage.add_llm(reply.input_tokens, reply.output_tokens)
    d = reply.data
    scores = {k: _clamp(v, 0, 10) for k, v in d["scores"].items()}
    return Critique(
        scores=scores,
        overall=overall(scores),
        missing=d["missing"],
        issues=d["issues"],
        revised_prompt=d["revised_prompt"].strip() or p.prompt,
        revised_negative_prompt=d["revised_negative_prompt"].strip() or p.negative_prompt,
    )
