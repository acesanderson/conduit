# Spec: alphablue-client

## Goal

Add an `AlphablueClient` to conduit so users can query the local GPU model on
the alphablue host through the existing `conduit` CLI and Python API. The model
is served by a LiteLLM proxy at `http://172.16.0.2:8086/v1` (LAN, no auth) that
routes an OpenAI-compatible `chat.completions` endpoint to whichever local
backend (vllm or llama.cpp) is currently active — backend selection is a
non-concern. LiteLLM speaks the same wire format the repo already speaks, so
the client subclasses `OpenAIClient` and overrides only the transport
(base_url + dummy auth), the model-name mapping, the token-budget field, the
output-type dispatch, and `discover_models` (unsupported) — the same shape as
the just-shipped `OpenRouterClient` (see `.sdd/openrouter-client/`). First and
only model in scope: `alphablue:alphablue` (wire model ID `alphablue`).

## Interface / Scope

### Model surface

| Conduit name (`--model`) | Wire model ID (sent to LiteLLM) |
|--------------------------|---------------------------------|
| `alphablue:alphablue`    | `alphablue`                     |

- Registered in the `"alphablue"` block of `models.json`.
- `conduit query --model alphablue:alphablue "..."` works; all existing query
  flags (`--raw`, `--json`, `--temperature`, `--max-tokens`, etc.) are
  unchanged.
- `models` (no flag) lists `alphablue:alphablue` under an `ALPHABLUE` header
  (driven by `models.json` via `ModelStore.display()` — no extra code).
- `models -p alphablue` lists it (requires a one-time ModelSpec seed — see
  Acceptance criteria 16).
- `models -m alphablue:alphablue` shows the capability card (same seed).

### Output types

- `text` and `structured_response` — inherited from `OpenAIClient`.
  - `structured_response` requires a non-`None` `params.response_model`
    (instructor TOOLS mode). Unlike `LlamaCppClient`, there is no
    `response_model_schema`-only path; `response_model=None` → instructor
    raises `TypeError` (inherited, unhandled, propagates).
- `image` / `audio` / `transcription` — raise `ValueError` (the LiteLLM proxy
  fronts a local text model; it doesn't serve these).
- Streaming — works as-is (inherited; LiteLLM supports SSE identically).
- `discover_models()` — **unsupported**; the override raises
  `NotImplementedError` (the proxy serves exactly one pinned model group; the
  inherited implementation is actively wrong — see Design decision 3).

### Auth

- None required (LAN endpoint; the existing opencode config for this same
  endpoint sends no key, and unauthenticated `GET /v1/models` succeeds).
- The OpenAI SDK requires a non-empty `api_key`, so the client passes a dummy:
  `os.getenv("ALPHABLUE_API_KEY", "not-needed")`. Unlike cloud providers, a
  missing env var is NOT an error — the dummy is the normal case. The env var
  exists so a LiteLLM key can be enabled later without a code change.
- Construction is lazy (nothing needed until first request), matching
  `OpenAIClient` (its `async_client` is a `cached_property`).

### Error contract (failure modes)

- **alphablue host down** (nothing listening on :8086) →
  `openai.APIConnectionError` propagates from `query()`. Fast (connection
  refused), no hang.
- **LiteLLM up, backend down/misrouted** (the known 500 state) →
  `openai.APIStatusError` (status 500) propagates, with LiteLLM's error
  message in the exception (e.g.
  `litellm.InternalServerError: ... Connection error. Received Model
  Group=alphablue`). The user sees the root cause, not a silent failure.
- **No error wrapping, no retries beyond SDK defaults, no fallback** to
  direct vllm (:8082) / llama.cpp (:8085) endpoints. The client is a thin
  OpenAI-spec client; operational failures are operational failures.
- **Timeouts / retries:** OpenAI SDK defaults inherited (10-minute request
  timeout; `POST /chat/completions` is non-idempotent and not auto-retried).
- **Empty content:** if the model returns no text (e.g. a thinking model
  burned the token budget on reasoning — observed live, see Risk Assumptions),
  the inherited path returns an `AssistantMessage` with empty/`None` content
  and `stop_reason=LENGTH`. No special handling (Non-goal).

### Python API

- `AlphablueClient.query()` text path:
  `AsyncOpenAI(base_url="http://172.16.0.2:8086/v1",
  api_key=<dummy>).chat.completions.create(...)` with the model mapped to
  `alphablue`.
- `AlphablueClient.query()` structured path: inherited instructor
  `create_with_completion` (the inherited `instructor_client` builds from
  `self.async_client`, so it points at LiteLLM).
- Domain types unchanged: `GenerationRequest`, `GenerationResult`,
  `AssistantMessage`, `ResponseMetadata` (no new fields).

## Non-goals

- **Image / audio / transcription** through the proxy — raise, don't
  implement.
- **Other models** in this pass — only `alphablue:alphablue`. The design makes
  adding more a one-line `CONDUIT_TO_API` entry + one `models.json` entry (no
  further code).
- **Backend awareness** — the client does not know or care whether vllm
  (8082) or llama.cpp (8085) is behind LiteLLM. Specifically NO: fallback to
  direct backend endpoints, health-check/`/v1/models` probing in client code
  (the only probe is the *test* skipif, not production code), retries, or
  request-time routing.
- **Retries, timeouts, or any HTTP client tuning** — SDK defaults inherited
  (see Error contract).
- **Empty-content special handling** — do NOT adopt the LlamaCppClient
  pattern (space-padding + `StopReason.LENGTH` short-circuit, grammar-aware
  error). Inherited behavior (empty `AssistantMessage`) is acceptable.
- **`reasoning_content` parsing** — the current backend model (Qwen3-class)
  emits a non-standard `reasoning_content` field that the OpenAI SDK drops.
  Do not extract, surface, or "fix" around it.
- **Dynamic model discovery** — do NOT wire `discover_models` (or anything
  else) to LiteLLM's `/v1/models` (the Ollama `server_registry` pattern). The
  endpoint serves one pinned model group; discovery raises
  `NotImplementedError`.
- **Context-window management** — no `num_ctx` injection or context sizing
  (the backend's context is fixed at server launch, as with LlamaCppClient).
- **Llama.cpp-specific extras** — no GBNF `grammar`, `logprobs` /
  `top_logprobs`, or `extra_body` sampling params (`mirostat`, `min_p`,
  `tfs_z`, ...). If needed later, that's a separate project.
- **Client-level caching** — the conduit cache layer lives in middleware
  (`context_manager`); the client stays cache-unaware, as all clients do.
- **`ALPHABLUE_BASE_URL` env override** — the endpoint is a stable LAN
  constant (confirmed in the opencode config and `~/.functions active`); a
  module constant suffices. If the IP ever changes, it's a one-line edit.
- **Short alias** (e.g. `blue` → `alphablue:alphablue` in `aliases.json`) —
  out of scope; the canonical name is the conduit name.
- **Cost tracking** — `ResponseMetadata` has no `cost` field; local inference
  is free.
- **Streaming changes** — inherited verbatim.
- **`tokenize()` changes** — inherited tiktoken; `alphablue` is not a known
  tiktoken model → `cl100k_base` approximation (same as the other non-OpenAI
  OpenAI-spec clients).
- **New per-request logging** — the client logs nothing on success (consistent
  with `OpenAIClient` / `OpenRouterClient`); failures surface as exceptions.
  No new log lines in this pass.
- **Changes outside the conduit repo** — no edits to the opencode config,
  LiteLLM's config on alphablue, `~/.functions`, or any host-side service.
- **Live tests as CI gates** — live smokes always `skipif` on an unreachable
  endpoint probe and are never CI gates (CI gate = unit suite only). A
  reachable-but-500 endpoint FAILS the live test deliberately (it surfaces the
  known operational issue) — do not weaken the assertion to "fix" it.
- **No refactor of `OpenAIClient`** or any other existing client.

## Design decisions

1. **Subclass `OpenAIClient`** (mirrors `OpenRouterClient`).
   - Chosen: `class AlphablueClient(OpenAIClient)`.
   - Why: LiteLLM is an OpenAI-spec drop-in. Inheriting reuses
     `_generate_text`, `_generate_structured_response` (instructor),
     `_convert_message`, `tokenize`, `instructor_client`, and the entire
     response-parsing / ToolCall / metadata-assembly logic. ~55 new lines vs
     ~250 for a standalone client.
   - Rejected: standalone `Client` (the LlamaCpp/Mistral pattern) — full
     control, but duplicates ~200 lines of already-correct OpenAI response
     handling. (LlamaCppClient exists because llama-server has
     non-OpenAI extras — GBNF, logprobs, extra_body — and no tokenize;
     LiteLLM has none of those.)

2. **Redirect the SDK client by overriding `async_client`.**
   - Chosen: override the `async_client` cached_property to build
     `AsyncOpenAI(base_url=ALPHABLUE_BASE_URL, api_key=self._get_api_key())`.
   - Why: the inherited `instructor_client` constructs from
     `self.async_client`, so a single override points both the raw and
     instructor clients at LiteLLM with correct auth.
   - Rejected: module-level constant only, or passing base_url to a
     constructor — the cached_property override is the established pattern
     (OpenRouterClient) and keeps auth in one place.

3. **`discover_models()` overridden to raise `NotImplementedError`.**
   - Chosen: 3-line override raising
     `NotImplementedError("AlphablueClient does not support model
     discovery.")`.
   - Why: the inherited implementation calls the **sync** `openai.models.list()`
     against the **default OpenAI base URL (api.openai.com)** with our dummy
     key — invoking it would produce a confusing OpenAI auth error, not an
     alphablue model list. It is never called anywhere in the conduit
     codebase (grep-verified). The endpoint serves exactly one pinned model
     group, so dynamic discovery is the wrong shape anyway.
   - Rejected: leaving it (latent landmine, silently wrong); rewiring it to
     LiteLLM's `/v1/models` (Ollama `server_registry` pattern — rejected in
     Non-goals; over-engineered for one pinned group).

4. **Dummy API key with env override; no missing-key error.**
   - Chosen: `_get_api_key()` returns
     `os.getenv("ALPHABLUE_API_KEY", "not-needed")`.
   - Why: the endpoint is unauthenticated on the LAN. The OpenAI SDK
     constructor rejects a missing key, so a dummy is required (precedent:
     `LlamaCppClient` uses `api_key="llama.cpp"`). An env override costs
     nothing and supports a future LiteLLM key.
   - Rejected: `ValueError` on missing key (cloud-provider convention) —
     wrong for a local endpoint that has no key by design.

5. **Conduit-name → wire-ID map.**
   - Chosen: class-level
     `CONDUIT_TO_API = {"alphablue:alphablue": "alphablue"}`;
     `_convert_request` maps `request.params.model` through it, passing any
     unknown name through verbatim.
   - Why: `alphablue:alphablue` is the stable, provider-namespaced conduit
     identifier; `alphablue` is the ID LiteLLM actually serves (verified:
     `GET /v1/models` returns `[{"id": "alphablue"}]`). The map isolates the
     wire detail. Pass-through for unknown names keeps the client permissive
     (a future `alphablue:<other-litellm-group>` works with no map entry).
   - Rejected: prefix-stripping (`removeprefix("alphablue:")`) — brittle and
     inconsistent with the OpenRouterClient precedent.

6. **Request uses `max_tokens`, not `max_completion_tokens`.**
   - Chosen: override `_convert_request` to set
     `max_tokens=request.params.max_tokens`.
   - Why: `max_tokens` is the universally-understood field (LiteLLM and every
     local backend accept it — verified empirically: a direct llama.cpp
     completion with `"max_tokens": 20` honored it, `finish_reason: "length"`).
     The inherited `OpenAIClient._convert_request` sets
     `max_completion_tokens` (for the gpt-6 family), which is the OpenAI-
     specific field.
   - Rejected: inheriting `max_completion_tokens` — correct for OpenAI, but
     `max_tokens` is the safer universal choice for a proxy + local backends.

7. **Override output-type dispatch.**
   - Chosen: override `query()` to handle `text` + `structured_response`, else
     `raise ValueError(f"Unsupported output type: {request.params.output_type}")`.
   - Why: the base `query()` also routes image/audio/transcription, which the
     proxy doesn't serve; blocking them yields a clear error instead of an
     opaque upstream 404/500.
   - Rejected: leaving the base dispatch (image/audio/transcription would hit
     LiteLLM and fail opaquely).

8. **Keep the inherited `instructor_client` (default TOOLS mode).**
   - Chosen: no override of `instructor_client`.
   - Why: instructor 1.12.0's `from_openai` defaults to `Mode.TOOLS`, and the
     inherited `_generate_structured_response` reads
     `completion.choices[0].message.tool_calls[0]` — it is only compatible
     with a tool-calling mode. Qwen3 (the current backend model) has strong
     function-calling, and OpenRouterClient shipped with the same inherited
     default.
   - Rejected: pinning `instructor.Mode.JSON` (the LlamaCppClient pattern) —
     would also require rewriting `_generate_structured_response` (the
     inherited one crashes without tool_calls), for a benefit the live smoke
     (AC13) has not shown to be needed.
   - **Documented fallback:** if the live structured smoke fails on local
     tool-calling, the follow-up is to override `instructor_client` with
     `mode=instructor.Mode.JSON` plus a LlamaCpp-style
     `_generate_structured_response` (reads `user_obj` + content, no
     tool_calls).

9. **`model_slug` = the served wire ID.**
   - Chosen: keep the inherited behavior (`result.model`, which LiteLLM
     reports as `alphablue`).
   - Why: it's the concrete model group actually served; coincidentally
     identical to the model half of the conduit name, so odometer grouping by
     `alphablue` is unambiguous.
   - Rejected: forcing the conduit name as `model_slug` — would require
     overriding `_generate_text` for a cosmetic gain.

10. **Error propagation: raw SDK exceptions, no wrapping.**
    - Chosen: `query()` lets `openai.APIConnectionError` /
      `openai.APIStatusError` propagate untouched (see Error contract).
    - Why: the exceptions already carry the actionable detail (LiteLLM's
      message on 500, connection-refused on host-down). Wrapping hides the
      root cause; a personal LAN tool doesn't need a custom error taxonomy.
    - Rejected: wrapping in conduit exceptions with retry/fallback — added
      complexity, and fallback to direct backend endpoints would duplicate
      LiteLLM's job (Non-goal).

11. **ModelSpec seeding is a runtime step, not code.** `models -p alphablue`
    and `models -m` read the Postgres `ModelSpec` table. After the models.json
    change, a one-time `ModelStore.update()` generates + persists the spec
    (via Perplexity). No code change; it's an operational step and an
    acceptance check (AC16).

12. **Add `alphablue` to `providers.jsonl`.**
    - Chosen: `{"provider":"alphablue","temperature_range":[0.0,2.0]}`.
    - Why: `ModelStore.list_providers()` (backed by providers.jsonl) is what
      the `models -p` command validates against; without the row,
      `models -p alphablue` rejects the flag. Qwen3-class local models
      accept the standard [0, 2] range.
    - Note: providers.jsonl is already an incomplete subset (no mistral/
      llamacpp/groq today); adding alphablue is additive and only affects
      `list_providers`.

13. **No `__init__.py` for `alphablue/`** — match the sibling client
    sub-packages (openai/, perplexity/, openrouter/ have none).

## Changes

1. **`src/conduit/core/clients/alphablue/client.py`** — new. Complete module
   below (the plan reproduces it verbatim; the OpenRouterClient file is the
   shape reference):

   ```python
   """
   Alphablue client: OpenAI-spec drop-in for the local alphablue model served
   by the LiteLLM proxy at 172.16.0.2:8086 (LAN, no auth). Subclasses
   OpenAIClient; overrides only the transport (base_url + dummy auth), the
   API-key source, the request builder (conduit-name -> wire-ID mapping,
   max_tokens), the output-type dispatch, and discover_models (unsupported).
   """

   from __future__ import annotations
   from conduit.core.clients.openai.client import OpenAIClient
   from conduit.core.clients.openai.payload import OpenAIPayload
   from conduit.core.clients.openai.tool_adapter import convert_tool_to_openai
   from functools import cached_property
   import os
   from typing import TYPE_CHECKING, ClassVar, override

   if TYPE_CHECKING:
       from openai import AsyncOpenAI
       from conduit.domain.request.request import GenerationRequest
       from conduit.domain.result.result import GenerationResult

   ALPHABLUE_BASE_URL = "http://172.16.0.2:8086/v1"


   class AlphablueClient(OpenAIClient):
       """
       Client for the local alphablue model (OpenAI-spec chat completions via
       LiteLLM). First and only model in scope: alphablue:alphablue (wire ID
       "alphablue").
       """

       CONDUIT_TO_API: ClassVar = {
           "alphablue:alphablue": "alphablue",
       }

       @cached_property
       def async_client(self) -> AsyncOpenAI:
           """
           AsyncOpenAI pointed at the LiteLLM proxy. The inherited
           instructor_client builds from this client, so this single override
           redirects both the raw and instructor paths.
           """
           from openai import AsyncOpenAI

           async_client = AsyncOpenAI(
               base_url=ALPHABLUE_BASE_URL,
               api_key=self._get_api_key(),
           )
           return async_client

       def _get_api_key(self) -> str:
           """LAN endpoint is unauthenticated; the SDK just needs a non-empty key."""
           return os.getenv("ALPHABLUE_API_KEY", "not-needed")

       @override
       def _convert_request(self, request: GenerationRequest) -> OpenAIPayload:
           """
           Map the conduit model name to the LiteLLM wire ID (unknown names
           pass through verbatim) and send max_tokens (the universal field)
           instead of max_completion_tokens (OpenAI's gpt-6 field).
           """
           converted_messages = self._convert_messages(request.messages)

           tools = []
           if request.options.tool_registry:
               tools.extend(
                   [
                       convert_tool_to_openai(tool)
                       for tool in request.options.tool_registry.tools
                   ]
               )

           parallel_tool_calls = (
               request.options.parallel_tool_calls if tools else None
           )
           final_tools = tools if tools else None

           api_model = self.CONDUIT_TO_API.get(
               request.params.model, request.params.model
           )

           payload = OpenAIPayload(
               model=api_model,
               messages=converted_messages,
               temperature=request.params.temperature,
               top_p=request.params.top_p,
               max_tokens=request.params.max_tokens,
               stream=request.params.stream,
               tools=final_tools,
               parallel_tool_calls=parallel_tool_calls,
           )
           return payload

       @override
       async def query(self, request: GenerationRequest) -> GenerationResult:
           """
           The LiteLLM proxy fronts a local text model: text and structured
           responses only; image / audio / transcription raise instead of
           failing opaquely upstream.
           """
           match request.params.output_type:
               case "text":
                   return await self._generate_text(request)
               case "structured_response":
                   return await self._generate_structured_response(request)
               case _:
                   raise ValueError(
                       f"Unsupported output type: {request.params.output_type}"
                   )

       @override
       def discover_models(self) -> list[str]:
           """Unsupported: the proxy serves a single pinned model group."""
           raise NotImplementedError(
               "AlphablueClient does not support model discovery."
           )
   ```

   Inherited (no override): `instructor_client` (default TOOLS mode),
   `_generate_text`, `_generate_structured_response`, `_convert_message`,
   `tokenize`.
2. **`src/conduit/core/model/models/models.json`** — add
   `"alphablue": ["alphablue:alphablue"]`.
3. **`src/conduit/core/model/models/provider.py`** — add `"alphablue"` to the
   `Provider` Literal (required for `ModelSpec.provider` validation too).
4. **`src/conduit/core/model/models/providers.jsonl`** — append
   `{"provider":"alphablue","temperature_range":[0.0,2.0]}`.
5. **`src/conduit/core/model/models/modelstore.py`** — `get_client()`: add an
   `elif model_name in model_list["alphablue"]: return AlphablueClient()`
   branch among the provider elifs (position immaterial — names are disjoint;
   keep the Ollama fallthrough `else` last).
6. **`tests/test_clients.py`** — add an Alphablue section mirroring the
   OpenRouter one (fixtures: `alphablue_env` monkeypatch,
   `make_alphablue_request` builder, live-smoke skipif probe against
   `GET http://172.16.0.2:8086/v1/models` with a short timeout). Tests:
   `_convert_request` (name mapping + pass-through, `max_tokens` not
   `max_completion_tokens`, temp/top_p passthrough, tools), `query()`
   dispatch (image/audio/transcription raise), `discover_models` raises,
   client init (no env needed; base_url; env-override), and model-store
   wiring (`get_client` / `identify_provider` / `validate_model` / `models` /
   `list_providers`). Live smokes: text + structured (skipif on probe).

No `__init__.py` for `alphablue/` — match the sibling client sub-packages.

## Acceptance criteria

1. **Live text smoke:** `conduit query --raw --model alphablue:alphablue
   "Reply with exactly: alphablue-ok"` exits 0 and prints non-empty text.
   The magic-string match is best-effort ONLY (a local thinking model may not
   follow formatting instructions; see Risk Assumptions) — the test asserts
   exit code + non-empty stdout, and logs the output. CLI default is
   `max_tokens=2048` (`GenerationParams.defaults`), sufficient for reasoning +
   a short answer. Skipif when the `GET /v1/models` probe (short timeout)
   fails — alphablue host or backend down.
2. `ModelStore.get_client("alphablue:alphablue", "sdk")` returns an
   `AlphablueClient` instance (unit).
3. `ModelStore.identify_provider("alphablue:alphablue") == "alphablue"`
   (unit).
4. `ModelStore.validate_model("alphablue:alphablue")` returns
   `"alphablue:alphablue"` without raising (unit; use the real
   `validate_model`, not the conftest mock — same trick as the OpenRouter
   section's `_OR_REAL_VALIDATE_MODEL`).
5. `AlphablueClient._convert_request` maps `alphablue:alphablue` → `alphablue`
   in the payload `model` field; an unknown name (e.g. `alphablue:something-else`)
   passes through verbatim (unit).
6. The built payload has `payload.max_tokens == params.max_tokens` and
   `payload.max_completion_tokens is None` (unit).
7. `temperature`/`top_p` pass through to the payload; a populated
   `tool_registry` yields `tools` (converted) and
   `parallel_tool_calls == request.options.parallel_tool_calls`; with no tools,
   both are `None` (unit).
8. `query()` with `output_type` in `{image, audio, transcription}` raises
   `ValueError` (unit).
9. `AlphablueClient()` constructs with no env vars set (lazy); accessing
   `async_client` with no `ALPHABLUE_API_KEY` set succeeds (dummy key — no
   exception) (unit).
10. `async_client.base_url` is `http://172.16.0.2:8086/v1` (unit).
11. With `ALPHABLUE_API_KEY=xyz` set, `async_client.api_key == "xyz"` (unit).
12. `AlphablueClient().discover_models()` raises `NotImplementedError` (unit).
13. **Live structured smoke:** a `structured_response` request with a trivial
    Pydantic `response_model` (Frog pattern from the pplx tests) returns
    `message.parsed` as an instance of that model. Skipif like AC1. If this
    fails due to local tool-calling, apply the documented fallback (Decision 8)
    and re-verify — that is a plan deviation to report, not a silent fix.
14. `ModelStore.models()` includes `"alphablue"` → `["alphablue:alphablue"]`,
    so `models` (no flag) renders it under `ALPHABLUE` (unit).
15. `"alphablue" in ModelStore.list_providers()` (unit; via providers.jsonl).
16. After a one-time `ModelStore.update()`, `models -p alphablue` lists
    `alphablue:alphablue` (operational; needs Postgres + a Perplexity call —
    verified post-deploy, NOT a CI gate).
17. **Observability:** after a successful live query (AC1), the odometer
    recorded a `TokenEvent` for the request's model with the response's
    token counts — verifiable via `conduit tokens` or the Postgres odometer
    table (live/operational; needs Postgres; NOT a CI gate).
18. **Scoped suites pass:** `uv run pytest tests/test_clients.py -k alphablue`
    (all new units) and the full `uv run pytest tests/test_clients.py`
    (catches wiring regressions from the models.json / provider.py /
    providers.jsonl / modelstore.py edits) — both green.

## Observability

The "proof it worked in production" signals — all inherited, none new code:

- **Odometer (primary):** the middleware
  (`src/conduit/middleware/context_manager.py`) auto-records a
  `TokenEvent(model=<request model name>, input_tokens, output_tokens)` for
  every successful non-cached query with `output_tokens > 0`, flushed on CLI
  exit; visible via `conduit tokens` (overall/provider/daily stats) and the
  Postgres odometer table. A working alphablue query produces odometer
  activity under the conduit model name (AC17).
- **`ResponseMetadata` per response:** `duration` (ms), `input_tokens`,
  `output_tokens`, `stop_reason`, `model_slug="alphablue"` (the LiteLLM wire
  ID). The CLI renders duration + tokens at the default `PROGRESS` verbosity
  via `show_complete` — a successful `conduit query` visibly shows the
  metadata block; a transport failure shows the SDK exception instead.
- **Error visibility:** transport failures propagate as OpenAI SDK exceptions
  carrying LiteLLM's message (500 case) or a fast connection-refused (host
  down) — never a silent empty result from the client's own logic.
- **No new logging:** no per-request log lines in the client (consistent with
  `OpenAIClient` / `OpenRouterClient`). Success = metadata + odometer;
  failure = exception. Do not add chatty logging.

## Risk Assumptions & Edge Cases

- **LiteLLM 500 is a known, in-flight operational issue (confirmed by the
  owner 2026-10-19):** multiple agents share the endpoint, and chat
  completions through `172.16.0.2:8086` intermittently return
  `litellm.InternalServerError: OpenAIException - Connection error` even while
  `GET /v1/models` is healthy and the direct llama.cpp backend (:8085,
  serving `qwen3.8-27b-q6`) answers fine. Live ACs may be inconsistent for a
  while: the plan's live tests must treat probe-failure as skip and
  reachable-but-500 as FAIL (surfacing the issue), and must NOT weaken
  assertions to work around it.
- **Thinking-model token budget (observed live 2026-10-19):** with
  `max_tokens: 20`, the current Qwen3 backend returned **empty `content`** —
  the budget was consumed by `reasoning_content` (`finish_reason: "length"`).
  Consequences: (a) AC1 asserts non-empty stdout, not an exact string, and
  relies on the CLI default `max_tokens=2048`; (b) a user passing a small
  explicit `--max-tokens` may get empty content — documented behavior, NOT
  handled by the client (Non-goal: empty-content special handling); (c) do
  not parse `reasoning_content` (Non-goal).
- **Instructor TOOLS mode on a local model:** the inherited structured path
  assumes tool_calls in the completion (instructor 1.12.0 default
  `Mode.TOOLS`). Qwen3 27B has strong function-calling; the live smoke (AC13)
  verifies it. Fallback documented in Decision 8.
- **`discover_models` landmine:** inherited implementation points at
  api.openai.com with the dummy key. Grep-verified: never called in the
  conduit codebase. The override (Decision 3) makes the contract explicit.
- **`model_slug` grouping:** the odometer middleware records the request's
  conduit model name; `ResponseMetadata.model_slug` is the wire ID
  (`alphablue`). No action needed.
- **ToolCall `provider` label:** inherited `_generate_text` labels tool calls
  `provider="openai"`. Cosmetic; no consumer depends on it.
- **`cloud_models()` classification:** `ModelStore.cloud_models()` excludes
  only `["ollama", "local"]`, so `alphablue:alphablue` counts as "cloud". It
  is only consumed by the `RemoteClient` path (execution_mode="remote"), which
  this client never uses. Cosmetic; not changed.
- **Colon in the model name:** `alphablue:alphablue` contains `:` (like
  `openrouter:mimo-v2.5` and ollama tags). The CLI passes `--model` as one
  arg; `identify_provider`/`validate_model` use exact string membership, so no
  substring collision.
- **Hardcoded base URL:** `172.16.0.2` is the stable LAN IP of alphablue
  (confirmed in `~/.config/opencode/opencode.jsonc` and `~/.functions
  active()`). One-line edit if it ever changes; env override rejected (see
  Non-goals).
- **ModelSpec seed cost:** `ModelStore.update()` makes a Perplexity call to
  generate the spec. AC16 is an operational/post-deploy check, not a CI gate.
- **Live test cost:** local inference — free. Keep live calls ≤2 (text +
  structured), skipif on unreachable probe.
- **`max_tokens` semantics:** verified the backend honors `max_tokens`
  (direct llama.cpp test: `max_tokens: 20` → `finish_reason: "length"`).
  LiteLLM passes it through for openai-compatible backends. Low risk.

## Reference files (read before implementing)

A fresh implementer needs these to write the plan/code without conversational
context:

- `src/conduit/core/clients/openrouter/client.py` — **the closest sibling,
  shipped today.** Copy its overall shape: module constant,
  `CONDUIT_TO_*` ClassVar, `async_client` override, `_convert_request`
  override, `query()` dispatch override. (The Alphablue client adds the
  `discover_models` override and has no attribution headers.)
- `src/conduit/core/clients/openai/client.py` — the parent class. Key
  members: `async_client` (a `@cached_property` building
  `AsyncOpenAI(api_key=...)`), `instructor_client` (a `@cached_property` =
  `instructor.from_openai(self.async_client)` — default `Mode.TOOLS`),
  `_convert_request` (builds `OpenAIPayload`; note it sets
  `max_completion_tokens=request.params.max_tokens`), `_convert_message`
  (delegates to `convert_message_to_openai`), `tokenize`, `query` (a `match`
  over output_type), `discover_models` (**sync** `openai.models.list()`
  against the default OpenAI base URL — the landmine overridden in Decision
  3), `_generate_text`, `_generate_structured_response` (note: reads
  `completion.choices[0].message.tool_calls[0]` — TOOLS-mode assumption).
  `OpenAIClient` is `class OpenAIClient(Client, ABC)` but declares no
  `@abstractmethod` and no `__init__` — it is instantiated directly (see
  `get_client`) and is safe to subclass.
- `src/conduit/core/clients/llamacpp/client.py` — the local, no-auth,
  OpenAI-compatible precedent (dummy `api_key="llama.cpp"`,
  `instructor.Mode.JSON`, custom structured path reading no tool_calls,
  empty-content short-circuit). Reference for local-client conventions only —
  NOT the pattern to copy (Decisions 1, 8).
- `src/conduit/core/clients/openai/payload.py` — `OpenAIPayload` (Pydantic,
  `extra="allow"`). Has BOTH `max_tokens: int | None` and
  `max_completion_tokens: int | None`, plus `model`, `messages`,
  `temperature`, `top_p`, `stream`, `tools`, `parallel_tool_calls`, etc.
- `src/conduit/core/model/models/modelstore.py` — `get_client` (the dispatch
  chain to extend), `models`, `identify_provider`, `validate_model`,
  `display`, `list_providers`, `update`/`_update_models` (ModelSpec seeding).
- `src/conduit/core/model/models/models.json`, `provider.py`,
  `providers.jsonl` — the registry files to edit (see Changes 2-4).
- `src/conduit/middleware/context_manager.py` — odometer telemetry:
  `TokenEvent` emitted post-yield for successful non-cached results with
  `output_tokens > 0` (Observability section). No changes needed.
- `src/conduit/domain/request/generation_params.py` — `GenerationParams.defaults`
  uses `max_tokens=2048` (relevant to AC1's non-empty-stdout assertion).
- `tests/test_clients.py` — test patterns to mirror: the OpenRouter section
  (fixtures `openrouter_env`, `make_openrouter_request`,
  `make_openrouter_mock_client`, the `Frog` response_model, and the
  AC-named tests + `_OR_REAL_VALIDATE_MODEL` real-validate-model trick,
  starting ~line 1900).
- **Verified network facts (2026-10-19):**
  - `GET http://172.16.0.2:8086/v1/models` (no auth) →
    `{"data":[{"id":"alphablue", ...}]}`
  - opencode config (`~/.config/opencode/opencode.jsonc`): provider
    `alphablue`, `@ai-sdk/openai-compatible`,
    `baseURL: "http://172.16.0.2:8086/v1"`, model `alphablue`.
  - `~/.functions active()`: alphablue = 172.16.0.2; vllm on :8082, llama.cpp
    on :8085; LiteLLM on :8086 fronts whichever is active.
  - Direct llama.cpp completion honors `max_tokens` and reports
    `model: "alphablue"`; with a 20-token budget it returns empty `content`
    + `reasoning_content` (thinking model).

## Implementation Hints & Complexity

- **Low complexity overall** — the heavy lifting (text/structured response
  parsing, tool-call handling, metadata assembly) is inherited from
  `OpenAIClient`. New code is ~55 lines in `client.py` (complete module in
  Changes 1 — the plan copies it) plus four tiny wiring edits.
- **Straightforward:** `client.py` (subclass: 4 overrides + 1 helper),
  `models.json`, `provider.py`, `providers.jsonl`, `modelstore.py`
  `get_client`.
- **Medium:** tests — the pure units (`_convert_request` / dispatch /
  discover_models / init / model-store wiring) are trivial and mirror the
  OpenRouter section of `test_clients.py` almost verbatim; the only fiddly
  bits are the live-smoke skipif probe (short-timeout `GET /v1/models`) and
  the real-`validate_model` trick (conftest mocks it by default — see
  `_OR_REAL_VALIDATE_MODEL`).
- **Mandatory discovery — already done (2026-10-19):** base URL, wire model
  ID, no-auth access, `max_tokens` acceptance, response `model` field, and
  the thinking-model empty-content behavior verified against the live
  endpoint (see Reference files).
- **Order:** client + its units first, then the four wiring edits, then the
  model-store units, then the live smokes. Expect the live smokes to be
  flaky/failing while the known LiteLLM 500 issue persists — that's an
  operational issue (Risk Assumptions), not a code bug; never weaken the
  tests to work around it.
- **Post-merge (operational):** deploy per `CLAUDE.md` inner loop
  (`bash scripts/deploy.sh` + headwater restart), then the one-time
  `ModelStore.update()` ModelSpec seed (AC16).
- **Repo conventions:** Pydantic v2; Ruff line-length 88; pytest addopts
  include `-x --pdb` — run tests scoped.
