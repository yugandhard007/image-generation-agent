"""Input validation for briefs, run before any paid model call."""
from __future__ import annotations

import re
from typing import Any

from .image_providers import ASPECT_TO_SIZE
from .schemas import Brief, BriefRejected

MAX_BRIEF_CHARS = 600
MAX_LIST_ITEMS = 8
STYLE_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")


def parse_brief(body: Any) -> Brief:
    """Validate a JSON body into a Brief. Accepts the original API's {"message": ...} shape too."""
    if not isinstance(body, dict):
        raise BriefRejected("Body must be a JSON object")
    text = body.get("brief", body.get("message"))
    if not isinstance(text, str) or not text.strip():
        raise BriefRejected("'brief' is required and must be a non-empty string")
    text = " ".join(text.split())
    if len(text) > MAX_BRIEF_CHARS:
        raise BriefRejected(f"'brief' is longer than {MAX_BRIEF_CHARS} characters")

    style = body.get("style", "default")
    if not isinstance(style, str) or not STYLE_NAME.match(style):
        raise BriefRejected("'style' must be lowercase letters, digits and dashes (it names a file in S3)")

    aspect = body.get("aspect_ratio", "1:1")
    if aspect not in ASPECT_TO_SIZE:
        raise BriefRejected(f"'aspect_ratio' must be one of {sorted(ASPECT_TO_SIZE)}")

    lists = {}
    for name in ("must_include", "avoid"):
        items = body.get(name, [])
        if not isinstance(items, list) or not all(isinstance(i, str) and 0 < len(i) <= 80 for i in items):
            raise BriefRejected(f"'{name}' must be a list of short strings")
        if len(items) > MAX_LIST_ITEMS:
            raise BriefRejected(f"'{name}' has more than {MAX_LIST_ITEMS} items")
        lists[name] = [" ".join(i.split()) for i in items]

    seed = body.get("seed")
    if seed is not None and not (isinstance(seed, int) and 0 <= seed <= 4294967294):
        raise BriefRejected("'seed' must be an integer between 0 and 4294967294")

    return Brief(text=text, style=style, aspect_ratio=aspect, seed=seed, **lists)
