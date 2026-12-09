import pytest

from imagegen_agent.guard import parse_brief
from imagegen_agent.schemas import BriefRejected


def test_accepts_original_message_shape():
    b = parse_brief({"message": "  a cat   running a marathon "})
    assert b.text == "a cat running a marathon"
    assert b.style == "default" and b.aspect_ratio == "1:1"


def test_full_brief():
    b = parse_brief({"brief": "x", "style": "starry-night", "aspect_ratio": "16:9",
                     "must_include": ["a cat"], "avoid": ["text"], "seed": 42})
    assert (b.style, b.aspect_ratio, b.must_include, b.avoid, b.seed) == ("starry-night", "16:9", ["a cat"], ["text"], 42)


@pytest.mark.parametrize("body", [
    {},
    {"brief": ""},
    {"brief": "x" * 601},
    {"brief": "x", "style": "../secrets"},
    {"brief": "x", "style": "Upper"},
    {"brief": "x", "aspect_ratio": "4:1"},
    {"brief": "x", "must_include": "not a list"},
    {"brief": "x", "avoid": ["ok"] * 9},
    {"brief": "x", "seed": -1},
    {"brief": "x", "seed": "7"},
    ["not", "a", "dict"],
])
def test_rejects_bad_input(body):
    with pytest.raises(BriefRejected):
        parse_brief(body)
