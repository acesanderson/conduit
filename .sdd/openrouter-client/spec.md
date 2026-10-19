# Spec: openrouter-client

## Goal

Add an `OpenRouterClient` to conduit so users can query OpenRouter-hosted models
through the existing `conduit` CLI and Python API. OpenRouter is an
OpenAI-spec drop-in (`base_url=https://openrouter.ai/api/v1`, same
`chat.completions` wire format the repo already speaks), so the client
subclasses `OpenAIClient` and inherits the text and structured generation
paths — overriding only the transport (base_url + auth + attribution
headers), the API-key source, the request builder (conduit-name →
OpenRouter-slug mapping, `max_tokens`), and the output-type dispatch. First
and only model in scope: Xiaomi MiMo-V2.5, exposed in conduit as
`openrouter:mimo-v2.5` (real OpenRouter slug `xiaomi/mimo-v2.5`).

## Interface / Scope

### Model surface

| Conduit name (`--model`) | OpenRouter slug (sent to API) |
|--------------------------|-------------------------------|
| `openrouter:mimo-v2.5`   | `xiaomi/mimo-v2.5`            |

- Registered in the `"openrouter"` block of `models.json`.
- `conduit query --model openrouter:mimo-v2.5 "..."` works; all existing
  query flags (`--raw`, `--json`, `--temperature`, `--max-tokens`, etc.) are
  unchanged.
- `models` (no flag) lists `openrouter:mimo-v2.5` under an `OPENROUTER` header
  (driven by `models.json` via `ModelStore.display()` — no extra code).
- `models -p openrouter` lists it (requires a one-time ModelSpec seed — see
  Acceptance criteria 13).
- `models -m openrouter:mimo-v2.5` shows the capability card (same seed).

### Output types

- `text` and `structured_response` — inherited from `OpenAIClient`.
- `image` / `audio` / `transcription` — raise `ValueError` (OpenRouter's chat
  endpoint doesn't serve these and MiMo-as-a-text/reasoning model doesn't need
  them).
- Streaming — works as-is (inherited; OpenRouter supports SSE identically).

### Auth

- `OPENROUTER_API_KEY` env var. Missing →
  `ValueError("OPENROUTER_API_KEY environment variable not set.")` (same shape
  as `OPENAI_API_KEY` / `MISTRAL_API_KEY`).
- Construction is lazy (no key needed until first request), matching
  `OpenAIClient` (its `async_client` is a `cached_property`).
- Optional attribution headers (best-effort leaderboard credit):
  - `X-OpenRouter-Title` — default `"conduit"`, override via
    `OPENROUTER_APP_TITLE`.
  - `HTTP-Referer` — sent only if `OPENROUTER_SITE_URL` is set.

### Python API

- `OpenRouterClient.query()` text path:
  `AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=...,
  default_headers={...}).chat.completions.create(...)` with the model mapped to
  `xiaomi/mimo-v2.5`.
- `OpenRouterClient.query()` structured path: inherited instructor
  `create_with_completion` (the inherited `instructor_client` builds from
  `self.async_client`, so it points at OpenRouter).
- Domain types unchanged: `GenerationRequest`, `GenerationResult`,
  `AssistantMessage`, `ResponseMetadata` (no new fields).

## Non-goals

- **Image / audio / transcription** through OpenRouter — raise, don't
  implement.
- **Other OpenRouter models** in this pass — only `openrouter:mimo-v2.5`.
  The design makes adding more a one-line `CONDUIT_TO_OPENROUTER` entry + one
  `models.json` entry (no further code).
- **OpenRouter-only request features** — `provider` routing, `plugins`,
  `models`/`route` fallback, `user` field. Not needed for a single pinned
  model.
- **`--citations`** — MiMo via OpenRouter returns no citations; the existing
  provider-gated citation path (perplexity/google only) is untouched.
- **Cost tracking** — `ResponseMetadata` has no `cost` field; OpenRouter's
  `usage.cost` is dropped, consistent with every other client.
- **Streaming changes** — inherited verbatim.
- **`tokenize()` changes** — inherited tiktoken; `openrouter:mimo-v2.5` is not
  a known tiktoken model → `cl100k_base` approximation (same as the other
  non-OpenAI OpenAI-spec clients).
- **No refactor of `OpenAIClient`** or any other existing client.
- **No short alias** (e.g. `mimo` → `openrouter:mimo-v2.5`) — out of scope;
  the canonical name is the conduit name.

## Design decisions

1. **Subclass `OpenAIClient`** (user decision).
   - Chosen: `class OpenRouterClient(OpenAIClient)`.
   - Why: OpenRouter is an OpenAI-spec drop-in. Inheriting reuses
     `_generate_text`, `_generate_structured_response` (instructor),
     `_convert_message`, `tokenize`, `instructor_client`, and the entire
     response-parsing / ToolCall / metadata-assembly logic. ~60 new lines vs
     ~250 for a standalone client.
   - Rejected: standalone `Client` (the Mistral/LlamaCpp pattern) — full
     control, but duplicates ~200 lines of already-correct OpenAI response
     handling and gives less reuse than requested.

2. **Redirect both SDK clients by overriding `async_client`.**
   - Chosen: override the `async_client` cached_property to build
     `AsyncOpenAI(base_url="https://openrouter.ai/api/v1",
     api_key=self._get_api_key(), default_headers=self._attribution_headers())`.
   - Why: the inherited `instructor_client` constructs from `self.async_client`,
     so a single override points both the raw and instructor clients at
     OpenRouter with correct auth + headers.
   - Rejected: a module-level base_url constant — less discoverable, doesn't
     centralize auth + headers in one place.

3. **`_get_api_key` reads `OPENROUTER_API_KEY`.** Follows the
   one-env-var-per-provider convention. Missing → the standard `ValueError`
   shape used by all siblings.

4. **Conduit-name → OpenRouter-slug map.**
   - Chosen: class-level
     `CONDUIT_TO_OPENROUTER = {"openrouter:mimo-v2.5": "xiaomi/mimo-v2.5"}`;
     `_convert_request` maps `request.params.model` through it, passing any
     unknown name through verbatim.
   - Why: `openrouter:mimo-v2.5` is the stable, provider-namespaced conduit
     identifier; `xiaomi/mimo-v2.5` is the vendor-specific slug. The map
     isolates the vendor detail. Pass-through for unknown names preserves the
     router's nature (a future `openrouter:xiaomi/...` slug works with no map
     entry).
   - Rejected: string-surgery derivation — the vendor prefix (`xiaomi/`) is not
     present in the conduit name, so it can't be derived.

5. **Request uses `max_tokens`, not `max_completion_tokens`.**
   - Chosen: override `_convert_request` to set
     `max_tokens=request.params.max_tokens`.
   - Why: OpenRouter's documented spec uses `max_tokens`; the inherited
     `OpenAIClient._convert_request` sets `max_completion_tokens` (for the
     gpt-6 family). Sending the OpenRouter-expected field avoids a
     rejected/ignored param.
   - Rejected: inheriting `max_completion_tokens` (correct for OpenAI; OpenRouter
     documents `max_tokens`).

6. **Override output-type dispatch.**
   - Chosen: override `query()` to handle `text` + `structured_response`, else
     `raise ValueError(f"Unsupported output type: {request.params.output_type}")`.
   - Why: the base `query()` also routes image/audio/transcription, which
     OpenRouter's chat endpoint doesn't serve; blocking them yields a clear
     error instead of an opaque upstream 404.
   - Rejected: leaving the base dispatch (image/audio/transcription would hit
     OpenRouter and fail opaquely).

7. **Attribution headers are best-effort, env-overridable.**
   - Chosen: `_attribution_headers()` returns
     `{"X-OpenRouter-Title": os.getenv("OPENROUTER_APP_TITLE", "conduit")}` and
     adds `HTTP-Referer` only when `OPENROUTER_SITE_URL` is set.
   - Why: OpenRouter attribution is optional; a sensible default with env
     overrides is zero-cost and non-invasive.
   - Rejected: hardcoding a URL, or requiring the env vars (they're optional per
     OpenRouter).

8. **`model_slug` = the served OpenRouter slug.**
   - Chosen: keep the inherited behavior (`result.model`, e.g.
     `xiaomi/mimo-v2.5`).
   - Why: it's the concrete model actually served (informative; matches what
     OpenRouter bills).
   - Rejected: forcing the conduit name as `model_slug` — would require
     overriding `_generate_text` for a cosmetic gain and diverge from the
     inherited path. (If Brian later wants the odometer grouped by
     `openrouter:mimo-v2.5`, that's a small follow-up.)

9. **ModelSpec seeding is a runtime step, not code.** `models -p openrouter`
   and `models -m` read the Postgres `ModelSpec` table. After the models.json
   change, a one-time `ModelStore.update()` generates + persists the spec (via
   Perplexity). No code change; it's an operational step and an acceptance
   check (AC13).

10. **Add `openrouter` to `providers.jsonl`.**
    - Chosen: `{"provider":"openrouter","temperature_range":[0.0,2.0]}`.
    - Why: `ModelStore.list_providers()` (backed by providers.jsonl) is what the
      `models -p` command validates against; without the row,
      `models -p openrouter` rejects the flag. OpenRouter's documented
      temperature range is `[0, 2]`.
    - Note: providers.jsonl is already an incomplete subset (no mistral/llamacpp/
      groq today); adding openrouter is additive and only affects `list_providers`.

## Changes

1. **`src/conduit/core/clients/openrouter/client.py`** — new.
   `class OpenRouterClient(OpenAIClient)`:
   - `CONDUIT_TO_OPENROUTER = {"openrouter:mimo-v2.5": "xiaomi/mimo-v2.5"}`
   - override `async_client` (cached_property):
     `AsyncOpenAI(base_url="https://openrouter.ai/api/v1",
     api_key=self._get_api_key(), default_headers=self._attribution_headers())`
   - override `_get_api_key()` → `OPENROUTER_API_KEY` (standard missing-key
     `ValueError`)
   - `_attribution_headers()` → title (default `"conduit"`) + optional referer
   - override `_convert_request(request)` → map the model through
     `CONDUIT_TO_OPENROUTER`, then build `OpenAIPayload` with
     `max_tokens=request.params.max_tokens` (NOT `max_completion_tokens`),
     plus `temperature`/`top_p`/`stream`/`tools`/`parallel_tool_calls` as in
     the base.
   - override `query(request)` → dispatch `text` + `structured_response` only;
     else `ValueError`.
2. **`src/conduit/core/model/models/models.json`** — add
   `"openrouter": ["openrouter:mimo-v2.5"]`.
3. **`src/conduit/core/model/models/provider.py`** — add `"openrouter"` to the
   `Provider` Literal (required for `ModelSpec.provider` validation too).
4. **`src/conduit/core/model/models/providers.jsonl`** — append
   `{"provider":"openrouter","temperature_range":[0.0,2.0]}`.
5. **`src/conduit/core/model/models/modelstore.py`** — `get_client()`: add an
   `elif model_name in model_list["openrouter"]: return OpenRouterClient()`
   branch before the Ollama fallthrough.
6. **`tests/test_clients.py`** — add an OpenRouter section: pure units for
   `_convert_request` (slug mapping, `max_tokens` not `max_completion_tokens`,
   temp/top_p passthrough, tools), `query()` dispatch (image/audio/transcription
   raise), model-store wiring (`get_client`/`identify_provider`/
   `validate_model`), and client init (base_url + key). Optional mock-transport
   text-path test + skipif live smoke.
7. **`tests/fixtures/openrouter_text.json`** — new fixture: a valid OpenAI
   chat-completion response for `xiaomi/mimo-v2.5` (for the mock-transport test,
   if that approach is used).

No `__init__.py` for `openrouter/` — match the sibling client sub-packages
(openai/, perplexity/, etc. have none).

## Acceptance criteria

1. `conduit query --raw --model openrouter:mimo-v2.5 "Reply with exactly:
   openrouter-ok"` prints `openrouter-ok` (live; skipif no `OPENROUTER_API_KEY`).
2. `ModelStore.get_client("openrouter:mimo-v2.5")` returns an `OpenRouterClient`
   instance (unit).
3. `ModelStore.identify_provider("openrouter:mimo-v2.5") == "openrouter"`
   (unit).
4. `ModelStore.validate_model("openrouter:mimo-v2.5")` returns
   `"openrouter:mimo-v2.5"` without raising (unit).
5. `OpenRouterClient._convert_request` maps `openrouter:mimo-v2.5` →
   `xiaomi/mimo-v2.5` in the payload `model` field (unit).
6. The built payload has `max_tokens` set (from `params.max_tokens`) and
   `max_completion_tokens` is `None`/absent (unit).
7. `temperature`/`top_p` pass through to the payload; a populated
   `tool_registry` yields `tools` and `parallel_tool_calls` (unit).
8. `query()` with `output_type` in `{image, audio, transcription}` raises
   `ValueError` (unit).
9. `OpenRouterClient()` constructs without the key (lazy); accessing
   `async_client` with `OPENROUTER_API_KEY` unset raises `ValueError` matching
   `"OPENROUTER_API_KEY environment variable not set"` (unit).
10. With a dummy key, `async_client.base_url` is `https://openrouter.ai/api/v1`
    and the default headers include `X-OpenRouter-Title` (unit).
11. A `structured_response` request returns `message.parsed` as an instance of
    the requested `response_model` (live smoke; skipif).
12. `ModelStore.models()` includes `"openrouter"` → `["openrouter:mimo-v2.5"]`,
    so `models` (no flag) renders it under `OPENROUTER` (unit).
13. After a one-time `ModelStore.update()`, `models -p openrouter` lists
    `openrouter:mimo-v2.5` (live; needs Postgres + a Perplexity call — may be
    verified post-deploy rather than in CI).
14. Scoped suite passes: `uv run pytest tests/test_clients.py -k openrouter`
    plus the model-store tests touched by the models.json / provider changes.

## Risk Assumptions & Edge Cases

- **`max_tokens` vs `max_completion_tokens`:** OpenRouter documents
  `max_tokens`. If it also accepts `max_completion_tokens`, both are harmless,
  but we send `max_tokens` to match the spec. Low risk.
- **Instructor structured path on OpenRouter:** the inherited
  `_generate_structured_response` uses `instructor.from_openai(self.async_client)`.
  Instructor's default mode may rely on tool calling or `response_format`;
  OpenRouter supports `response_format` json_schema and tools for most models.
  The live smoke (AC11) verifies MiMo specifically. If instructor's default mode
  is incompatible, the plan can pin an `instructor.Mode` in an `instructor_client`
  override.
- **Attribution headers on the OpenAI SDK:** `default_headers` are sent on every
  request; non-OpenRouter consumers ignore unknown headers. Zero functional risk.
- **`model_slug` grouping:** the odometer groups by the served slug
  (`xiaomi/mimo-v2.5`), not the conduit name. Small follow-up if grouping by
  `openrouter:mimo-v2.5` is wanted (not blocking).
- **ToolCall `provider` label:** inherited `_generate_text` labels tool calls
  `provider="openai"`. Cosmetic; MiMo-as-text/structured doesn't depend on it.
- **ModelSpec seed cost:** `ModelStore.update()` makes a Perplexity call to
  generate the spec. AC13 is an operational/post-deploy check, not a CI gate.
- **Live test cost:** MiMo is cheap (~$0.119/M input). Keep live calls ≤2
  (text + structured), skipif without `OPENROUTER_API_KEY`.
- **Colon in the model name:** `openrouter:mimo-v2.5` contains `:` (like ollama
  tags). The CLI passes `--model` as one arg (no shell-quoting issue);
  `identify_provider`/`validate_model` use exact string membership, so no
  substring collision with the `openai` provider block.
- **OpenAI SDK http mocking:** a full text-path unit test (if pursued) injects a
  mock via `AsyncOpenAI(http_client=httpx.AsyncClient(transport=MockTransport(...)))`
  or by setting the instance's `async_client` cached-property. If the SDK resists
  injection, rely on the pure `_convert_request` units + the live smoke.

## Reference files (read before implementing)

A fresh implementer needs these to write the plan/code without conversational
context:

- `src/conduit/core/clients/openai/client.py` — the parent class. Key members:
  `async_client` (a `@cached_property` building `AsyncOpenAI(api_key=...)`),
  `instructor_client` (a `@cached_property` = `instructor.from_openai(self.async_client)`),
  `_convert_request` (builds `OpenAIPayload`; note it sets
  `max_completion_tokens=request.params.max_tokens`), `_convert_message`
  (delegates to `convert_message_to_openai`), `tokenize`, `query` (a `match`
  over output_type), `_generate_text`, `_generate_structured_response`.
  `OpenAIClient` is `class OpenAIClient(Client, ABC)` but declares no
  `@abstractmethod` and no `__init__` — it is instantiated directly (see
  `get_client`) and is safe to subclass.
- `src/conduit/core/clients/openai/payload.py` — `OpenAIPayload` (Pydantic,
  `extra="allow"`). Has BOTH `max_tokens: int | None` and
  `max_completion_tokens: int | None`, plus `model`, `messages`,
  `temperature`, `top_p`, `stream`, `tools`, `parallel_tool_calls`, etc.
- `src/conduit/core/clients/openai/message_adapter.py` —
  `convert_message_to_openai` (inherited via `_convert_message`).
- `src/conduit/core/clients/openai/tool_adapter.py` — `convert_tool_to_openai`.
- `src/conduit/core/model/models/modelstore.py` — `get_client` (the dispatch
  chain to extend), `identify_provider`, `validate_model`, `models`, `display`,
  `list_providers`, `update`/`_update_models` (ModelSpec seeding).
- `src/conduit/core/clients/client_base.py` — the `Client` base (`_convert_messages`,
  `_convert_request`, `query`, `tokenize`).
- `tests/test_clients.py` — test patterns to mirror: the `Frog` `response_model`,
  `make_pplx_request(...)` request-builder helper, the `pplx_env`
  `monkeypatch.setenv` fixture, `load_pplx_fixture`, `make_mock_client`
  (in-memory `httpx.MockTransport`), and live tests that need a real key.

## Implementation Hints & Complexity

- **Low complexity overall** — the heavy lifting (text/structured response
  parsing, tool-call handling, metadata assembly) is inherited from
  `OpenAIClient`. New code is ~60 lines in `client.py` plus four tiny wiring
  edits.
- **Straightforward:** `client.py` (subclass: 4 overrides + 2 helpers),
  `models.json`, `provider.py`, `providers.jsonl`, `modelstore.py` `get_client`.
- **Medium:** tests — the pure units (`_convert_request` / dispatch / init /
  model-store wiring) are trivial; the only fiddly bit is an optional
  mock-transport text-path test (OpenAI SDK http injection).
- **Mandatory discovery — already done (2026-10-19):** OpenRouter base URL,
  auth, attribution headers, MiMo slug (`xiaomi/mimo-v2.5`), the `max_tokens`
  spec field, and `finish_reason` normalization are all verified against OpenRouter
  docs.
- **Order:** client + its units first, then the four wiring edits, then the
  model-store units, then the optional live smoke.
- **Repo conventions:** Pydantic v2; Ruff line-length 88; pytest addopts include
  `-x --pdb` — run tests scoped.
