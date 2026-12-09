import types

import anthropic
import pytest

from imagegen_agent.llm import ClaudeJsonLLM, LLMUnavailable


def make(reply):
    llm = object.__new__(ClaudeJsonLLM)
    llm._errors = anthropic
    llm.model = "anthropic.claude-opus-5-5"
    calls = []

    def create(**kw):
        calls.append(kw)
        return reply

    llm.client = types.SimpleNamespace(messages=types.SimpleNamespace(create=create))
    return llm, calls


def msg(stop_reason="end_turn", text='{"a": 1}', stop_details=None):
    return types.SimpleNamespace(
        stop_reason=stop_reason, stop_details=stop_details,
        content=[types.SimpleNamespace(type="text", text=text)],
        usage=types.SimpleNamespace(input_tokens=10, output_tokens=5))


def test_json_reply_and_request_shape():
    llm, calls = make(msg())
    reply = llm.call(system="s", text="t", schema={"type": "object"}, effort="low", images=[b"a", b"b"])
    assert reply.data == {"a": 1} and reply.input_tokens == 10
    kw = calls[0]
    assert kw["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    types_ = [b["type"] for b in kw["messages"][0]["content"]]
    assert types_ == ["text", "image", "text", "image", "text"]  # "Image 1:", img, "Image 2:", img, prompt
    assert "thinking" not in kw  # Opus 5.5 always thinks; effort is the control


def test_refusal_becomes_unavailable():
    llm, _ = make(msg("refusal", stop_details=types.SimpleNamespace(category="cyber")))
    with pytest.raises(LLMUnavailable, match="declined"):
        llm.call(system="s", text="t", schema={}, effort="low")


def test_truncation_becomes_unavailable():
    llm, _ = make(msg("max_tokens"))
    with pytest.raises(LLMUnavailable):
        llm.call(system="s", text="t", schema={}, effort="low")
