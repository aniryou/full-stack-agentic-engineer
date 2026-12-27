"""The optional Claude path, with a stand-in for the SDK: no key, no network."""
import sys
import types

import pytest

from ragkit import llm


@pytest.fixture
def claude_calls(monkeypatch):
    """A fake `anthropic` whose create() takes only what the 1.x and 2.x SDKs accept."""
    calls = []

    def create(*, model, max_tokens, messages, system=None, output_config=None):
        calls.append(dict(model=model, max_tokens=max_tokens, messages=messages,
                          system=system, output_config=output_config))
        blocks = [types.SimpleNamespace(type="thinking", thinking=""),
                  types.SimpleNamespace(type="text", text="21 days [source 1]")]
        return types.SimpleNamespace(content=blocks)

    fake = types.ModuleType("anthropic")
    fake.Anthropic = lambda: types.SimpleNamespace(
        messages=types.SimpleNamespace(create=create))
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    return calls


def test_claude_default_is_a_served_model_and_sends_no_temperature(claude_calls):
    assert llm.complete("How many PTO days?") == "21 days [source 1]"
    (call,) = claude_calls
    assert call["model"] == "claude-haiku-5-5"
    assert call["messages"] == [{"role": "user", "content": "How many PTO days?"}]


def test_model_argument_overrides_the_default(claude_calls):
    llm.complete("q", model="claude-opus-5-6", max_tokens=300)
    assert (claude_calls[0]["model"], claude_calls[0]["max_tokens"]) == ("claude-opus-5-6", 300)
