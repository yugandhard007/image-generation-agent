"""Claude as a JSON-returning function: one call in, one schema-valid dict out.

The planner and the critic both go through `JsonLLM.call`. Structured outputs
(`output_config.format`) guarantee the reply is JSON that matches the schema, so
there is no regex parsing of model text anywhere in the agent.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any, Protocol

from .config import Settings


class LLMUnavailable(RuntimeError):
    """Claude declined or could not answer; the agent falls back to a safe path."""


@dataclass
class LLMReply:
    data: dict[str, Any]
    input_tokens: int
    output_tokens: int


class JsonLLM(Protocol):
    def call(
        self,
        *,
        system: str,
        text: str,
        schema: dict[str, Any],
        effort: str,
        images: list[bytes] | None = None,
        max_tokens: int = 4000,
    ) -> LLMReply: ...


class ClaudeJsonLLM:
    """Claude via Claude in Amazon Bedrock (default) or the Claude API."""

    def __init__(self, settings: Settings):
        import anthropic  # imported lazily so the offline tests need no SDK

        self._errors = anthropic
        if settings.llm_backend == "bedrock":
            self.client = anthropic.AnthropicBedrockMantle(aws_region=settings.region)
            self.model = settings.claude_model
        else:
            # Credentials: `ant auth login`, or ANTHROPIC_API_KEY
            self.client = anthropic.Anthropic()
            self.model = settings.claude_model.removeprefix("anthropic.")

    def call(self, *, system, text, schema, effort, images=None, max_tokens=4000) -> LLMReply:
        content: list[dict[str, Any]] = []
        for n, png in enumerate(images or [], start=1):
            if len(images) > 1:
                content.append({"type": "text", "text": f"Image {n}:"})
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.standard_b64encode(png).decode("ascii"),
                    },
                }
            )
        content.append({"type": "text", "text": text})
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": content}],
                output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            )
        except self._errors.APIStatusError as e:  # 4xx/5xx after the SDK's own retries
            raise LLMUnavailable(f"Claude API error {e.status_code}: {e.message}") from e
        except self._errors.APIConnectionError as e:
            raise LLMUnavailable(f"Could not reach Claude: {e}") from e

        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None) if response.stop_details else None
            raise LLMUnavailable(f"Claude declined (category: {category})")
        if response.stop_reason == "max_tokens":
            raise LLMUnavailable("Claude reply was cut off at max_tokens")
        body = next(b.text for b in response.content if b.type == "text")
        return LLMReply(json.loads(body), response.usage.input_tokens, response.usage.output_tokens)


class FakeJsonLLM:
    """Deterministic stand-in used by tests, CI and the offline demo.

    Planner: copies the brief into a prompt. Critic: reports the first checklist
    item as missing until round `pass_on_round` of each brief, so the refine loop runs.
    """

    def __init__(self, pass_on_round: int = 2):
        self.pass_on_round = pass_on_round
        self.critic_calls = 0

    def call(self, *, system, text, schema, effort, images=None, max_tokens=4000) -> LLMReply:
        payload = json.loads(text.split("<input>", 1)[1].split("</input>", 1)[0])
        if images and len(images) == 2:  # pairwise judge: always picks the image shown second (pure position bias)
            return LLMReply({"winner": "2", "reason": "offline judge"}, 1500, 40)
        if not images:  # planner: a new brief starts, so the critic counter starts again
            self.critic_calls = 0
            brief = payload["brief"]
            checklist = brief.get("must_include") or [brief["text"]]
            return LLMReply(
                {
                    "prompt": f"{brief['text']}, detailed, clear subject, balanced composition",
                    "negative_prompt": ", ".join(["blurry", "watermark", "text"] + brief.get("avoid", [])),
                    "fidelity": 0.6,
                    "checklist": checklist,
                    "rationale": "offline planner",
                },
                120,
                80,
            )
        self.critic_calls += 1
        checklist = payload["checklist"]
        passed = self.critic_calls >= self.pass_on_round
        missing = [] if passed else checklist[:1]
        score = 8.6 if passed else 6.2
        return LLMReply(
            {
                "scores": {k: score for k in ("subject", "composition", "style", "quality", "brief_fit")},
                "missing": missing,
                "issues": [] if passed else [f"'{missing[0]}' is not visible"],
                "revised_prompt": payload["prompt"] + (", " + missing[0] + " clearly visible" if missing else ""),
                "revised_negative_prompt": payload["negative_prompt"],
            },
            900,
            150,
        )
