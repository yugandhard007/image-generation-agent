"""Image models on Amazon Bedrock behind one interface.

- style-guide: Stability "Stable Image Style Guide" (prompt + reference picture). Active on Bedrock in Dec 2026.
- sd35: Stable Diffusion 3.5 Large text-to-image. Marked Legacy on Bedrock; only for accounts that still have it.
- nova-canvas: Amazon Nova Canvas text-to-image. Request shape from the AWS docs; check model access first.
- fake: a solid-colour PNG, for tests and offline demos.
"""
from __future__ import annotations

import base64
import hashlib
import json
import struct
import zlib
from dataclasses import dataclass
from typing import Any, Protocol

from .schemas import ImageBlocked

ASPECT_TO_SIZE = {"1:1": (1024, 1024), "16:9": (1280, 720), "9:16": (720, 1280), "3:2": (1152, 768), "2:3": (768, 1152)}


@dataclass
class ImageRequest:
    prompt: str
    negative_prompt: str
    aspect_ratio: str = "1:1"
    seed: int | None = None
    fidelity: float = 0.5
    style_image: bytes | None = None


@dataclass
class ImageResult:
    png: bytes
    seed: int | None


class ImageProvider(Protocol):
    needs_style_image: bool

    def generate(self, req: ImageRequest) -> ImageResult: ...


def _check_stability(body: dict[str, Any]) -> ImageResult:
    reason = (body.get("finish_reasons") or [None])[0]
    if reason:
        raise ImageBlocked(str(reason))
    seed = (body.get("seeds") or [None])[0]
    return ImageResult(base64.b64decode(body["images"][0]), seed)


class _Bedrock:
    def __init__(self, model_id: str, region: str, client: Any = None):
        if client is None:
            import boto3
            import botocore.config

            client = boto3.client(
                "bedrock-runtime",
                region_name=region,
                config=botocore.config.Config(read_timeout=120, retries={"max_attempts": 3, "mode": "adaptive"}),
            )
        self.client = client
        self.model_id = model_id

    def _invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = self.client.invoke_model(
            modelId=self.model_id, body=json.dumps(payload), contentType="application/json", accept="application/json"
        )
        return json.loads(response["body"].read())


class StyleGuideProvider(_Bedrock):
    needs_style_image = True

    def generate(self, req: ImageRequest) -> ImageResult:
        if not req.style_image:
            raise ValueError("Style Guide needs a reference picture")
        payload: dict[str, Any] = {
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "image": base64.b64encode(req.style_image).decode("ascii"),
            "aspect_ratio": req.aspect_ratio,
            "fidelity": round(req.fidelity, 2),
            "output_format": "png",
        }
        if req.seed is not None:
            payload["seed"] = req.seed
        return _check_stability(self._invoke(payload))


class SD35Provider(_Bedrock):
    needs_style_image = False

    def generate(self, req: ImageRequest) -> ImageResult:
        payload: dict[str, Any] = {
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "mode": "text-to-image",
            "aspect_ratio": req.aspect_ratio,
            "output_format": "png",
        }
        if req.seed is not None:
            payload["seed"] = req.seed
        return _check_stability(self._invoke(payload))


class NovaCanvasProvider(_Bedrock):
    needs_style_image = False

    def generate(self, req: ImageRequest) -> ImageResult:
        width, height = ASPECT_TO_SIZE.get(req.aspect_ratio, (1024, 1024))
        seed = req.seed if req.seed is not None else 0
        params: dict[str, Any] = {"text": req.prompt[:1024]}
        if req.negative_prompt:
            params["negativeText"] = req.negative_prompt[:1024]
        body = self._invoke(
            {
                "taskType": "TEXT_IMAGE",
                "textToImageParams": params,
                "imageGenerationConfig": {"numberOfImages": 1, "width": width, "height": height, "seed": seed},
            }
        )
        if body.get("error"):
            raise ImageBlocked(str(body["error"]))
        return ImageResult(base64.b64decode(body["images"][0]), seed)


def solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """A valid PNG of one colour, built with the standard library only."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    row = b"\x00" + bytes(rgb) * width
    raw = zlib.compress(row * height, 9)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")


class FakeProvider:
    """Colour derived from the prompt, so different prompts give different files."""

    needs_style_image = False

    def __init__(self, blocked_words: tuple[str, ...] = ("blocked-by-filter",)):
        self.blocked_words = blocked_words
        self.calls = 0

    def generate(self, req: ImageRequest) -> ImageResult:
        self.calls += 1
        if any(w in req.prompt for w in self.blocked_words):
            raise ImageBlocked("Filter reason: prompt")
        digest = hashlib.sha256(req.prompt.encode()).digest()
        return ImageResult(solid_png(64, 64, (digest[0], digest[1], digest[2])), req.seed or 0)


def make_provider(name: str, settings: Any) -> ImageProvider:
    if name == "style-guide":
        return StyleGuideProvider(settings.style_guide_model_id, settings.region)
    if name == "sd35":
        return SD35Provider(settings.sd35_model_id, settings.region)
    if name == "nova-canvas":
        return NovaCanvasProvider(settings.nova_canvas_model_id, settings.region)
    if name == "fake":
        return FakeProvider()
    raise ValueError(f"Unknown IMAGE_PROVIDER {name!r}")
