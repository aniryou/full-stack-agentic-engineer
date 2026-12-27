"""The Gemini adapter, offline: the SDK's own types, a stub in place of the network.

These tests need the ``[gemini]`` extra and skip without it. Nothing here calls the API.
"""
import json

import pytest

pytest.importorskip("google.genai")
from google.genai import types  # noqa: E402

from agentlab.agents import JsonFileSessionStore, LlmAgent, Runner, tool  # noqa: E402
from agentlab.llm.gemini import GeminiLLM  # noqa: E402

if "thought_signature" not in types.Part.model_fields:
    pytest.skip("this google-genai is too old for thought signatures", allow_module_level=True)

SIG = b"\xfb\xff\x00opaque"      # not valid UTF-8, on purpose
TEXT_SIG = b"\x01text"


def _call(name, args, id=None, sig=None):
    return types.Part(function_call=types.FunctionCall(name=name, args=args, id=id), thought_signature=sig)


def _response(*parts):
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))])


class StubModels:
    """Records each request and returns the scripted responses in order."""

    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    async def generate_content(self, *, model, contents, config):
        self.requests.append(contents)
        return self.responses.pop(0)

    async def generate_content_stream(self, *, model, contents, config):
        self.requests.append(contents)
        chunks = self.responses.pop(0)

        async def chunks_in_order():
            for c in chunks:
                yield c
        return chunks_in_order()


def _llm(monkeypatch, *responses):
    llm = GeminiLLM(api_key="not-a-key")
    stub = StubModels(*responses)
    monkeypatch.setattr(llm._client.aio, "_models", stub)
    assert llm._client.aio.models is stub
    return llm, stub


def _tool_message(tc):
    return {"role": "tool", "name": tc.name, "tool_call_id": tc.id, "content": "ok"}


USER = {"role": "user", "content": "check both accounts"}


async def test_signature_returns_on_the_same_part(monkeypatch):
    turn = [_call("balance", {"account": "1", "note": None}, id="fc_1", sig=SIG), _call("balance", {"account": "2"}, id="fc_2")]
    llm, stub = _llm(monkeypatch, _response(*turn), _response(types.Part(text="done")))
    first = await llm.generate([USER])
    assert [(tc.id, tc.args) for tc in first.tool_calls] == [("fc_1", {"account": "1", "note": None}), ("fc_2", {"account": "2"})]

    message = json.loads(json.dumps(first.as_message()))      # what a JSON session store does to it
    await llm.generate([USER, message] + [_tool_message(tc) for tc in first.tool_calls])
    _, model_turn, results = stub.requests[1]
    assert model_turn.role == "model" and model_turn.parts == turn
    assert [p.thought_signature for p in model_turn.parts] == [SIG, None]
    assert [p.function_response.id for p in results.parts] == ["fc_1", "fc_2"]


async def test_signature_on_text_and_on_an_empty_part_survives(monkeypatch):
    turn = [types.Part(text="Let me look. "), types.Part(text="One moment.", thought_signature=TEXT_SIG),
            _call("balance", {}, sig=SIG), types.Part(thought_signature=b"alone")]
    llm, stub = _llm(monkeypatch, _response(*turn), _response(types.Part(text="done")))
    first = await llm.generate([USER])
    assert first.text == "Let me look. One moment."
    await llm.generate([USER, first.as_message(), _tool_message(first.tool_calls[0])])
    assert stub.requests[1][1].parts == turn
    assert stub.requests[1][2].parts[0].function_response.id is None      # the model gave no id, so none goes back


async def test_turn_without_signature_is_as_before(monkeypatch):
    llm, stub = _llm(monkeypatch, _response(types.Part(text="Looking."), _call("balance", {"account": "1"}), _call("balance", {"account": "2"})),
                     _response(types.Part(text="done")))
    first = await llm.generate([USER])
    message = first.as_message()
    assert set(message) == {"role", "content", "tool_calls"}
    assert all(tc.id.startswith("call_") for tc in first.tool_calls)
    await llm.generate([USER, message, _tool_message(first.tool_calls[0])])
    _, model_turn, result = stub.requests[1]
    assert model_turn.parts == [types.Part.from_text(text="Looking."),
                                types.Part.from_function_call(name="balance", args={"account": "1"}),
                                types.Part.from_function_call(name="balance", args={"account": "2"})]
    assert result.parts == [types.Part.from_function_response(name="balance", response={"result": "ok"})]


@pytest.mark.parametrize("sig", [SIG, None], ids=["signed", "unsigned"])
async def test_results_of_one_model_turn_go_back_in_one_user_turn(monkeypatch, sig):
    """The form that the SDK's automatic function calling and ADK send."""
    ids = ("fc_1", "fc_2", "fc_3") if sig else (None, None, None)
    llm, stub = _llm(monkeypatch, _response(_call("balance", {}, id=ids[0], sig=sig), _call("rate", {}, id=ids[1])),
                     _response(_call("limit", {}, id=ids[2], sig=sig)), _response(types.Part(text="done")))
    first = await llm.generate([USER])
    a, b = first.tool_calls
    log = [USER, first.as_message(), _tool_message(b), _tool_message(a)]      # logged out of order
    second = await llm.generate(log)
    await llm.generate(log + [second.as_message(), _tool_message(second.tool_calls[0])])

    contents = stub.requests[2]
    assert [c.role for c in contents] == ["user", "model", "user", "model", "user"]
    answers = [[(p.function_response.name, p.function_response.id) for p in c.parts] for c in (contents[2], contents[4])]
    assert answers == [[("balance", ids[0]), ("rate", ids[1])], [("limit", ids[2])]]


async def test_an_id_that_a_later_unsigned_turn_uses_again_stays_with_its_turn(monkeypatch):
    llm, stub = _llm(monkeypatch, _response(_call("balance", {}, id="fc_1", sig=SIG)), _response(_call("rate", {}, id="fc_1")),
                     _response(types.Part(text="done")))
    first = await llm.generate([USER])
    log = [USER, first.as_message(), _tool_message(first.tool_calls[0])]
    second = await llm.generate(log)
    await llm.generate(log + [second.as_message(), _tool_message(second.tool_calls[0])])
    _, _, signed_result, unsigned_call, unsigned_result = stub.requests[2]
    assert signed_result.parts[0].function_response.id == "fc_1"
    assert unsigned_call.parts[0].function_call.id is None and unsigned_result.parts[0].function_response.id is None


async def test_stream_gives_the_signed_turn_on_the_last_chunk(monkeypatch):
    signed = _call("balance", {"account": "1"}, sig=SIG)
    llm, stub = _llm(monkeypatch, [_response(types.Part(text="Looking.")), _response(signed)], _response(types.Part(text="done")))
    chunks = [c async for c in llm.stream([USER])]
    assert chunks[-1].done and all(c.provider_parts is None for c in chunks[:-1])
    await llm.generate([USER, {"role": "assistant", "content": "", "provider_parts": chunks[-1].provider_parts}])
    assert stub.requests[1][1].parts == [types.Part(text="Looking."), signed]


async def test_signature_goes_through_the_loop_and_a_session_file(monkeypatch, tmp_path):
    @tool
    def balance(account: str) -> dict:
        """Balance of one account."""
        return {"account": account, "balance": 10}

    turn = [_call("balance", {"account": "1"}, id="fc_1", sig=SIG), _call("balance", {"account": "2"}, id="fc_2")]
    llm, stub = _llm(monkeypatch, _response(*turn), _response(types.Part(text="Both are 10.", thought_signature=TEXT_SIG)),
                     _response(types.Part(text="Bye.")))
    agent = LlmAgent("bank", llm, "You help.", tools=[balance])
    await Runner(agent, store=JsonFileSessionStore(tmp_path)).run("s1", "check both accounts")
    assert stub.requests[1][1].parts == turn
    assert [p.function_response.id for p in stub.requests[1][2].parts] == ["fc_1", "fc_2"]

    # a new process reads the file and continues the conversation
    await Runner(agent, store=JsonFileSessionStore(tmp_path)).run("s1", "thanks")
    model_turns = [c.parts for c in stub.requests[2] if c.role == "model"]
    assert model_turns == [turn, [types.Part(text="Both are 10.", thought_signature=TEXT_SIG)]]
