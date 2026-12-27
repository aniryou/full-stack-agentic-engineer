"""Optional adapter for the real Gemini API via the ``google-genai`` SDK.

Nothing in the lab imports this module unless you ask for it. It exists so
that, once you have a key, you can swap ``FakeLLM`` for a real model in any
notebook with one line::

    from agentlab.llm.gemini import GeminiLLM
    llm = GeminiLLM(model="gemini-3.8-flash")   # needs GOOGLE_API_KEY (or Vertex env vars)

VERIFY BEFORE RELYING ON IT: the SDK surface moves. The calls below follow the
``google-genai`` 1.x shape (``genai.Client().aio.models.generate_content`` with
``types.GenerateContentConfig(tools=[types.Tool(function_declarations=[...])])``).
Check https://googleapis.github.io/python-genai/ and adjust field names if the
SDK has changed. Install with ``pip install -e ".[gemini]"``.

Checked 2026-12-27 (verify): with ``google-genai`` 3.12.0 the adapter builds the request and
reads a hand-made response offline; nobody called the API. ``gemini-3.8-flash`` is one of the two
models that ``adk create`` offers in ADK 2.17.1.

Thought signatures: a Gemini 3.x model puts an opaque ``thought_signature`` on some parts of its turn and
expects it back on the same part. When a turn has one, the adapter keeps all the parts of that turn in
``provider_parts`` and sends them back unchanged and in the same order.
"""
from __future__ import annotations

import time
from typing import Any, AsyncIterator

from .types import Message, ModelResponse, StreamChunk, ToolCall, Usage


def _keep_parts(parts: list[Any]) -> list[dict[str, Any]] | None:
    """JSON-safe copy of a model turn if any part has a thought signature, else None.

    The signature is bytes. ``mode="json"`` writes it as base64, so the turn survives a JSON session store.
    Only the empty fields of the part itself go away: a ``None`` in the arguments of a call is data.
    """
    if not any(getattr(p, "thought_signature", None) for p in parts):   # an early 1.x SDK has no such field
        return None
    return [{k: v for k, v in p.model_dump(mode="json").items() if v is not None} for p in parts]


def _to_tool_call(fc: Any) -> ToolCall:
    tc = ToolCall(name=fc.name, args=dict(fc.args or {}))
    tc.id = getattr(fc, "id", None) or tc.id      # the model's own id, if it gives one
    return tc


def _to_genai_contents(messages: list[Message]) -> tuple[str | None, list[Any]]:
    """Convert lab messages to (system_instruction, contents).

    The SDK's own ``types`` module is imported lazily so the rest of the lab
    never needs it installed.
    """
    from google.genai import types  # type: ignore

    system_parts = [m["content"] for m in messages if m.get("role") == "system"]
    contents: list[Any] = []
    replayed_ids: set[str] = set()   # call ids of the last model turn, if it is replayed: its results carry the same ids
    call_order: list[Any] = []       # lab ids of the calls of the last model turn
    results: list[tuple[int, Any]] = []   # (position of the call, part) for the results that follow that turn
    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        if role != "tool":
            results = []
            call_order = [tc.get("id") for tc in m.get("tool_calls", []) or []]
            replayed_ids = set()             # a model can use an id again in a later turn
        if role == "user":
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=str(m.get("content", "")))]))
        elif role == "assistant" and m.get("provider_parts"):
            parts = [types.Part.model_validate(p) for p in m["provider_parts"]]
            replayed_ids = {p.function_call.id for p in parts if p.function_call and p.function_call.id}
            contents.append(types.Content(role="model", parts=parts))
        elif role == "assistant":
            parts = []
            if m.get("content"):
                parts.append(types.Part.from_text(text=str(m["content"])))
            for tc in m.get("tool_calls", []) or []:
                parts.append(types.Part.from_function_call(name=tc["name"], args=tc.get("args", {})))
            contents.append(types.Content(role="model", parts=parts))
        elif role == "tool":
            # function responses go back in a "user" turn in the Gemini API: one turn for all the calls of a
            # model turn, in the order of the calls (the loop can log a refused call before one that ran)
            part = types.Part.from_function_response(name=m.get("name", "tool"), response={"result": m.get("content")})
            call_id = m.get("tool_call_id")
            if call_id in replayed_ids:
                part.function_response.id = call_id
            if results:
                contents.pop()
            results.append((call_order.index(call_id) if call_id in call_order else len(call_order), part))
            results.sort(key=lambda r: r[0])     # stable: results without a known call stay in log order, at the end
            contents.append(types.Content(role="user", parts=[p for _, p in results]))
    return ("\n".join(system_parts) or None), contents


class GeminiLLM:
    def __init__(self, model: str = "gemini-3.8-flash", **client_kwargs: Any):
        from google import genai  # type: ignore

        self.model_name = model
        self._client = genai.Client(**client_kwargs)

    def _config(self, tools: list[dict[str, Any]] | None, system: str | None, options: dict[str, Any]):
        from google.genai import types  # type: ignore

        cfg: dict[str, Any] = {}
        if system:
            cfg["system_instruction"] = system
        if tools:
            cfg["tools"] = [types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t.get("description", ""), parameters=t.get("input_schema") or t.get("parameters"))
                for t in tools
            ])]
            # we execute tools ourselves; disable the SDK's automatic function calling
            cfg["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
        if "temperature" in options:
            cfg["temperature"] = options["temperature"]
        if "response_schema" in options:
            cfg["response_mime_type"] = "application/json"
            cfg["response_schema"] = options["response_schema"]
        return types.GenerateContentConfig(**cfg)

    async def generate(self, messages: list[Message], tools: list[dict[str, Any]] | None = None, **options: Any) -> ModelResponse:
        system, contents = _to_genai_contents(messages)
        t0 = time.perf_counter()
        resp = await self._client.aio.models.generate_content(model=self.model_name, contents=contents, config=self._config(tools, system, options))
        latency_ms = (time.perf_counter() - t0) * 1000
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        all_parts: list[Any] = []
        for cand in (resp.candidates or [])[:1]:
            for part in (cand.content.parts or []):
                all_parts.append(part)
                if getattr(part, "function_call", None):
                    tool_calls.append(_to_tool_call(part.function_call))
                elif getattr(part, "text", None):
                    text_parts.append(part.text)
        um = getattr(resp, "usage_metadata", None)
        usage = Usage(
            input_tokens=getattr(um, "prompt_token_count", 0) or 0,
            output_tokens=getattr(um, "candidates_token_count", 0) or 0,
            cached_tokens=getattr(um, "cached_content_token_count", 0) or 0,
            thinking_tokens=getattr(um, "thoughts_token_count", 0) or 0,
        )
        return ModelResponse(text="".join(text_parts) or None, tool_calls=tool_calls, usage=usage,
                             finish_reason="tool_calls" if tool_calls else "stop", latency_ms=latency_ms, model=self.model_name,
                             provider_parts=_keep_parts(all_parts))

    async def stream(self, messages: list[Message], tools: list[dict[str, Any]] | None = None, **options: Any) -> AsyncIterator[StreamChunk]:
        system, contents = _to_genai_contents(messages)
        stream = await self._client.aio.models.generate_content_stream(model=self.model_name, contents=contents, config=self._config(tools, system, options))
        all_parts: list[Any] = []
        async for chunk in stream:
            for cand in (chunk.candidates or [])[:1]:
                for part in (cand.content.parts or []):
                    all_parts.append(part)
                    if getattr(part, "function_call", None):
                        yield StreamChunk(tool_call=_to_tool_call(part.function_call))
                    elif getattr(part, "text", None):
                        yield StreamChunk(text=part.text)
        yield StreamChunk(done=True, provider_parts=_keep_parts(all_parts))
