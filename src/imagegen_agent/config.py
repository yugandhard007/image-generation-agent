"""Runtime settings, read from environment variables so the same code runs locally and in Lambda."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    region: str = field(default_factory=lambda: _env("AWS_REGION", "us-west-2"))

    # Image model on Amazon Bedrock. Options: style-guide | sd35 | nova-canvas | fake
    image_provider: str = field(default_factory=lambda: _env("IMAGE_PROVIDER", "style-guide"))
    style_guide_model_id: str = field(
        default_factory=lambda: _env("STYLE_GUIDE_MODEL_ID", "us.stability.stable-image-style-guide-v1:0")
    )
    sd35_model_id: str = field(default_factory=lambda: _env("SD35_MODEL_ID", "stability.sd3-5-large-v1:0"))
    nova_canvas_model_id: str = field(default_factory=lambda: _env("NOVA_CANVAS_MODEL_ID", "amazon.nova-canvas-v1:0"))

    # Claude plans and critiques. Options: bedrock | anthropic | fake
    llm_backend: str = field(default_factory=lambda: _env("LLM_BACKEND", "bedrock"))
    claude_model: str = field(default_factory=lambda: _env("CLAUDE_MODEL", "anthropic.claude-opus-5-5"))
    planner_effort: str = field(default_factory=lambda: _env("PLANNER_EFFORT", "low"))
    critic_effort: str = field(default_factory=lambda: _env("CRITIC_EFFORT", "medium"))

    # Storage: an S3 bucket in Lambda, a local folder otherwise.
    bucket: str = field(default_factory=lambda: _env("IMAGE_BUCKET", ""))
    local_dir: str = field(default_factory=lambda: _env("LOCAL_OUTPUT_DIR", "outputs"))
    style_prefix: str = field(default_factory=lambda: _env("STYLE_PREFIX", "style-reference/"))

    # Agent loop
    max_rounds: int = field(default_factory=lambda: int(_env("MAX_ROUNDS", "3")))
    pass_score: float = field(default_factory=lambda: float(_env("PASS_SCORE", "8.0")))
    presign_seconds: int = field(default_factory=lambda: int(_env("PRESIGN_SECONDS", "3600")))
