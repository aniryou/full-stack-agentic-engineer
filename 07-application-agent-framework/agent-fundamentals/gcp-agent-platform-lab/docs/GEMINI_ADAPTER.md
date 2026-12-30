# Using a real Gemini model

Everything in the lab runs against `agentlab.llm.FakeLLM`. When you want to see the behaviour of a real
model, use `agentlab.llm.gemini.GeminiLLM`. It implements the same `LLM` protocol (`generate` and `stream`,
tool schemas in, `ModelResponse` out). Thus any notebook cell that builds an agent can replace the model:

```python
from agentlab.llm.gemini import GeminiLLM
llm = GeminiLLM(model="gemini-3.8-flash")        # model name as of December 2026 (verify); GOOGLE_API_KEY or Vertex env vars
agent = LlmAgent("assistant", llm, "You are a bank assistant.", tools=[get_balance])
```

Install the extra first: `pip install -e ".[gemini]"`.

## The default model

The default is `gemini-3.8-flash`. The `model` argument changes it. These are the reasons for this default:

- Google's post of 2026-12-08 on Gemini 4 compares the new family with 3.8 Flash, as the model in service (verify).
- Its listed end date is "September 2, 2027 or later" (the lifecycle page, 2026-12-25). 3.6 and 3.7 Flash
  retire on 2027-01-28 (the same page).
- `adk create` offers it in ADK 2.17.1, together with `gemini-3.5-flash` (verify).

Gemini 4 is the current family: Argon, Carbon, Hydrogen and Neon. Gemini Helium (`gemini-helium`) is GA from
2026-12-18 for verified enterprise customers in select regions. The Gemini 4 model for agent steps at a high
volume is Hydrogen. Its identifier is `gemini-4-hydrogen` (the model page, 2026-12-25). Hydrogen costs
\$1.50 / \$7.50 per million input / output tokens on 2026-12-27 (verify).

Before 2026-12-27, the default was `gemini-3-flash`. The price page now lists 3 Flash only as a preview (verify).
The price tables of the lab keep that name as an example of September 2026. Nobody called the API on 2026-12-27.

## Verify before relying on it

The author wrote the adapter against the `google-genai` 1.x surface, as the documentation of mid-2026
described it. The 2.x line of the SDK came onto PyPI on 2026-05-07 (2.25.0 on 2026-09-22). The
current line is 3.x (3.12.0 of 2026-12-18, verify). It needs Python 3.11 or newer. The `[gemini]`
extra sets no upper limit on the version. Thus, a new installation on Python 3.11 or newer gets 3.x.

On 2026-12-27, a check without a network ran the adapter on 3.12.0. The adapter made a request with a
tool, and it read a response object that the check made. This check does not replace a call to the API.
Thus, compare these calls with the version that you install (verify):

- `genai.Client()` reads `GOOGLE_API_KEY`. For Vertex, it reads `GOOGLE_GENAI_USE_VERTEXAI=true` with
  `GOOGLE_CLOUD_PROJECT` / `GOOGLE_CLOUD_LOCATION`.
- `client.aio.models.generate_content(model=..., contents=..., config=types.GenerateContentConfig(...))`.
- The adapter passes the tools as `types.Tool(function_declarations=[types.FunctionDeclaration(name, description, parameters)])`.
  It disables the automatic function calling of the SDK, because the loop of the lab executes the tools itself.
- Function calls come back as `part.function_call` (name, args, and an id if the model gives one). The adapter
  sends the results back as `Part.from_function_response(name, response)` in a user turn. When it sends the
  call back with its id, the result has the same id.
- Usage comes from `response.usage_metadata` (`prompt_token_count`, `candidates_token_count`,
  `cached_content_token_count`, `thoughts_token_count`).

Field names change between SDK versions. If a call fails, compare the adapter with the current SDK
reference (https://googleapis.github.io/python-genai/). Then adjust the adapter. The rest of the lab
does not depend on this file.

## What changes when the model is real

- **Non-determinism.** The checks of the notebooks assume scripted behaviour. With a real model, run
  the evaluation notebooks (08) with `n_runs ≥ 3`. Then think about pass rates, not single passes.
- **Thinking models and function calling.** Gemini 3.x thinking models return *thought signatures*
  together with function calls. In multi-step flows, the next request must send these signatures back to the model.
  The adapter does this. When a part of the model turn has a signature, the adapter keeps all the parts of
  the turn in the `provider_parts` field of `ModelResponse`. The next request sends these parts back unchanged
  and in the same order. The session log keeps the field as JSON, thus a flow can continue after a restart.
  The first 1.x versions of the SDK (1.0.0, for example) do not have the signature field. Use a current version.
- **What the tests of the adapter show.** `tests/test_gemini_adapter.py` uses the types of the SDK and no network.
  It skips when the `[gemini]` extra is not installed. The CI job of this lab installs the extra. Nobody called the
  API on 2026-12-27. Before you rely on a flow with many steps, run it on the API.
- **Parallel function calls.** One model turn can ask for more than one call. The adapter sends all the results
  of that turn back in one user turn, in the order of the calls. Two clients from Google use the same form (verify):
  - The automatic function calling of the SDK 3.12.0 builds this turn in `google/genai/models.py`.
  - ADK 2.17.1 merges the results in `flows/llm_flows/tools/_batch_executor.py`. For the history,
    `_rearranger.py` in the same folder keeps the number of calls and the number of results equal.
- **Cost.** Before you run anything at volume, attach `observability.Tracer` and a `PriceTable` with
  the current prices. The default prices of the lab are illustrative. On 2026-12-27,
  3.8 Flash costs \$0.75 / \$3.75 per million input / output tokens. From 2027-01-01, it costs \$1.50 / \$7.50 (verify).
- **Safety.** The indirect-injection demo in notebook 11 uses a fake that obeys, by intention. A real
  model is more difficult to inject, but it is not immune. The defences are the things that actually
  hold: allowlists, provenance-tagged data blocks, screening and confirmation for irreversible actions.

## Going further: ADK

When you are comfortable with the concepts of the lab, rebuild one notebook on Google's Agent
Development Kit. `docs/LAB_TO_ADK.md` gives a one-to-one mapping of the names and lists the seven steps.
