"""The agent loop: plan -> generate -> critique -> refine, keeping the best image.

    brief ──► planner (Claude) ──► image model (Bedrock) ──► critic (Claude, sees the image)
                                        ▲                          │
                                        └──── revised prompt ◄─────┘  until pass, no gain, or max rounds

The loop is code-driven on purpose: the steps are always the same, so a fixed
workflow is cheaper, faster and easier to test than letting a model choose tools.
"""
from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace

from . import planner
from .config import Settings
from .image_providers import ImageProvider, ImageRequest
from .llm import JsonLLM, LLMUnavailable
from .schemas import Brief, ImageBlocked, Plan, Result, Round, Usage
from .store import Store, put_json

ProgressFn = Callable[[str, dict], None]
MIN_GAIN = 0.25  # a refinement round must raise the overall score by at least this much


@dataclass
class ImageAgent:
    llm: JsonLLM
    images: ImageProvider
    store: Store
    settings: Settings

    def _style_image(self, style: str) -> bytes | None:
        if not self.images.needs_style_image:
            return None
        for ext in ("jpg", "png", "jpeg", "webp"):
            key = f"{self.settings.style_prefix}{style}.{ext}"
            if self.store.exists(key):
                return self.store.get(key)
        raise FileNotFoundError(f"No reference picture for style '{style}' under {self.settings.style_prefix}")

    def run(self, brief: Brief, job_id: str | None = None, progress: ProgressFn | None = None) -> Result:
        job_id = job_id or uuid.uuid4().hex[:12]
        say = progress or (lambda event, data: None)
        started = time.perf_counter()
        usage = Usage()
        style_image = self._style_image(brief.style)

        current: Plan = planner.plan(self.llm, brief, self.settings.planner_effort, usage)
        say("planned", {"prompt": current.prompt, "checklist": current.checklist})

        rounds: list[Round] = []
        seed = brief.seed
        stop_reason = "max_rounds"
        for i in range(self.settings.max_rounds):
            t0 = time.perf_counter()
            try:
                img = self.images.generate(
                    ImageRequest(
                        prompt=current.prompt,
                        negative_prompt=current.negative_prompt,
                        aspect_ratio=current.aspect_ratio,
                        seed=seed,
                        fidelity=current.fidelity,
                        style_image=style_image,
                    )
                )
            except ImageBlocked as e:
                if not rounds:
                    raise
                stop_reason = "blocked"
                say("blocked", {"round": i, "reason": e.reason})
                break
            usage.image_calls += 1
            image_seconds = time.perf_counter() - t0
            seed = img.seed if seed is None else seed  # same seed on later rounds: only the prompt changes
            key = f"output-images/{job_id}/round-{i}.png"
            self.store.put(key, img.png, "image/png")
            say("generated", {"round": i, "image_key": key, "seconds": round(image_seconds, 1)})

            t1 = time.perf_counter()
            try:
                crit = planner.critique(self.llm, brief, current, img.png, self.settings.critic_effort, usage)
            except LLMUnavailable as e:
                rounds.append(Round(i, current, key, img.seed, None, image_seconds, 0.0))
                stop_reason = "critic_unavailable"
                say("critic_unavailable", {"round": i, "error": str(e)})
                break
            rounds.append(Round(i, current, key, img.seed, crit, image_seconds, time.perf_counter() - t1))
            say("critiqued", {"round": i, "overall": crit.overall, "missing": crit.missing, "issues": crit.issues})

            if crit.overall >= self.settings.pass_score and not crit.missing:
                stop_reason = "passed"
                break
            if i > 0 and crit.overall < _best_score(rounds[:-1]) + MIN_GAIN:
                stop_reason = "no_improvement"
                break
            current = replace(current, prompt=crit.revised_prompt, negative_prompt=crit.revised_negative_prompt)

        best = max(range(len(rounds)), key=lambda j: _score(rounds[j]))
        best_crit = rounds[best].critique
        result = Result(
            job_id=job_id,
            brief=brief,
            rounds=rounds,
            best_round=best,
            passed=bool(best_crit and best_crit.overall >= self.settings.pass_score and not best_crit.missing),
            stop_reason=stop_reason,
            usage=usage,
            total_seconds=round(time.perf_counter() - started, 2),
        )
        put_json(self.store, f"jobs/{job_id}/result.json", result.to_dict())
        say("done", {"best_round": best, "passed": result.passed, "stop_reason": stop_reason})
        return result


def _score(r: Round) -> float:
    return r.critique.overall if r.critique else -1.0


def _best_score(rounds: list[Round]) -> float:
    return max((_score(r) for r in rounds), default=-1.0)


def build_agent(settings: Settings | None = None) -> ImageAgent:
    from .image_providers import make_provider
    from .llm import ClaudeJsonLLM, FakeJsonLLM
    from .store import LocalStore, S3Store

    settings = settings or Settings()
    llm = FakeJsonLLM() if settings.llm_backend == "fake" else ClaudeJsonLLM(settings)
    store = S3Store(settings.bucket) if settings.bucket else LocalStore(settings.local_dir)
    return ImageAgent(llm=llm, images=make_provider(settings.image_provider, settings), store=store, settings=settings)
