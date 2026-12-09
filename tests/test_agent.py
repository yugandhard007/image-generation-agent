import json
from dataclasses import replace

import pytest

from imagegen_agent.image_providers import FakeProvider, solid_png
from imagegen_agent.llm import FakeJsonLLM, LLMUnavailable
from imagegen_agent.planner import plan
from imagegen_agent.schemas import Brief, ImageBlocked, Usage


def test_refines_until_pass(agent, settings):
    brief = Brief(text="a red tram on a bridge", must_include=["red tram", "stone bridge"], seed=11)
    events = []
    result = agent.run(brief, job_id="job1", progress=lambda e, d: events.append(e))
    assert len(result.rounds) == 2
    assert result.stop_reason == "passed" and result.passed
    assert result.best_round == 1
    assert result.rounds[0].critique.missing == ["red tram"]
    assert "red tram clearly visible" in result.rounds[1].plan.prompt
    assert result.rounds[0].seed == result.rounds[1].seed == 11  # only the prompt changes between rounds
    assert result.usage.image_calls == 2 and result.usage.llm_calls == 3
    saved = json.loads((agent.store.root / "jobs/job1/result.json").read_text())
    assert saved["best_image_key"] == "output-images/job1/round-1.png"
    assert events[0] == "planned" and events[-1] == "done"


def test_stops_at_max_rounds(settings, agent):
    agent.llm = FakeJsonLLM(pass_on_round=99)
    agent.settings = replace(settings, max_rounds=1)
    result = agent.run(Brief(text="x"))
    assert result.stop_reason == "max_rounds" and not result.passed and len(result.rounds) == 1


def test_stops_when_no_improvement(agent):
    agent.llm = FakeJsonLLM(pass_on_round=99)  # same 6.2 score every round
    result = agent.run(Brief(text="x"))
    assert result.stop_reason == "no_improvement" and len(result.rounds) == 2 and result.best_round == 0


def test_blocked_first_round_raises(agent):
    with pytest.raises(ImageBlocked):
        agent.run(Brief(text="blocked-by-filter"))


class CriticDown(FakeJsonLLM):
    def call(self, **kw):
        if kw.get("images"):
            raise LLMUnavailable("down")
        return super().call(**kw)


def test_keeps_image_when_critic_is_down(agent):
    agent.llm = CriticDown()
    result = agent.run(Brief(text="x"))
    assert result.stop_reason == "critic_unavailable" and len(result.rounds) == 1 and not result.passed


class PlannerDown:
    def call(self, **kw):
        raise LLMUnavailable("refusal")


def test_planner_falls_back_to_brief():
    p = plan(PlannerDown(), Brief(text="a cat", must_include=["hat"], avoid=["dog"]), "low", Usage())
    assert p.prompt == "a cat" and p.checklist == ["hat"] and "dog" in p.negative_prompt


def test_style_picture_required(settings, agent):
    class NeedsStyle(FakeProvider):
        needs_style_image = True

        def generate(self, req):
            assert req.style_image == b"STYLE"
            return super().generate(req)

    agent.images = NeedsStyle()
    with pytest.raises(FileNotFoundError):
        agent.run(Brief(text="x", style="starry-night"))
    agent.store.put("style-reference/starry-night.jpg", b"STYLE", "image/jpeg")
    assert agent.run(Brief(text="x", style="starry-night")).passed


def test_solid_png_is_valid_png():
    png = solid_png(4, 3, (1, 2, 3))
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and b"IEND" in png
