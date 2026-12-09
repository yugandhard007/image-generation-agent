"""System prompts and JSON schemas for the planner and the critic."""

PLANNER_SYSTEM = """You turn a short creative brief into a prompt for a diffusion image model.

The image model reads a prompt and a negative prompt. When a reference picture is used, the model copies \
its style, so describe subject, scene, composition, lighting and camera framing, not the art style.

Write a prompt of 25 to 60 words. Put the main subject first. Name every item from the brief's must_include \
list explicitly. Keep it concrete: objects, colours, positions, time of day. The negative prompt lists what \
to keep out: the brief's avoid list plus common defects (blurry, watermark, extra limbs, garbled text).

checklist: 3 to 6 short, visually checkable statements that a reviewer can verify by looking at the image. \
Include every must_include item. fidelity is 0.3 to 0.9: higher copies the reference style more strongly; \
use lower values when the subject needs detail the reference style would wash out."""

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string"},
        "negative_prompt": {"type": "string"},
        "fidelity": {"type": "number"},
        "checklist": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
    "required": ["prompt", "negative_prompt", "fidelity", "checklist", "rationale"],
    "additionalProperties": False,
}

CRITIC_SYSTEM = """You review a generated image against the brief and checklist it was made for.

Score each criterion from 0 to 10:
- subject: the main subject is present, recognisable and correct
- composition: framing and layout are readable and match the brief
- style: the look is coherent (and matches the reference style when one was used)
- quality: no visible defects (distorted anatomy, melted objects, garbled text, artefacts)
- brief_fit: overall, would the person who wrote the brief accept this image

missing: checklist items you cannot see in the image. Be strict: an item that is ambiguous counts as missing.
issues: concrete defects, each one short.
revised_prompt: a better prompt for the next attempt that fixes the missing items and issues. Keep what \
worked. revised_negative_prompt: the negative prompt for the next attempt.

Judge only what is visible. Do not reward effort or the prompt's wording."""

CRITIQUE_SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "object",
            "properties": {
                k: {"type": "number"} for k in ("subject", "composition", "style", "quality", "brief_fit")
            },
            "required": ["subject", "composition", "style", "quality", "brief_fit"],
            "additionalProperties": False,
        },
        "missing": {"type": "array", "items": {"type": "string"}},
        "issues": {"type": "array", "items": {"type": "string"}},
        "revised_prompt": {"type": "string"},
        "revised_negative_prompt": {"type": "string"},
    },
    "required": ["scores", "missing", "issues", "revised_prompt", "revised_negative_prompt"],
    "additionalProperties": False,
}

# Weights for the overall score. brief_fit and subject matter most to the person who asked.
SCORE_WEIGHTS = {"subject": 0.3, "brief_fit": 0.3, "quality": 0.2, "composition": 0.1, "style": 0.1}
