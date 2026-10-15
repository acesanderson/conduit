# Spec: perplexity-agent-api-migration

## Goal

Migrate conduit's Perplexity client from the defunct Sonar Chat Completions API
(shut down 2026-09-27; every `chat.completions` call now 403s) to Perplexity's
Agent API (`POST https://api.perplexity.ai/v1/agent`). This restores all
Perplexity functionality — `conduit query`, `conduit batch`, `--citations`,
`--search-domain`, and structured responses — on a new preset-based model
surface, and updates the conduit skill doc so LLM agents are guided to the
fixed path instead of the old workarounds.

## Interface / Scope

### Model surface (what users/agents pass to `--model`)

| Name | Type | Maps to preset |
|------|------|----------------|
| `fast` | first-class | `fast` |
| `low` | first-class | `low` |
| `medium` | first-class | `medium` |
| `high` | first-class | `high` |
| `xhigh` | first-class | `xhigh` |
| `sonar` | tier-alias | `fast` |
| `sonar-pro` | tier-alias | `fast` |
| `sonar-reasoning` | tier-alias | `low` |
| `sonar-deep-research` | tier-alias | `high` |

All nine names live in the `"perplexity"` block of `models.json` and dispatch
to `PerplexityClient`. `models -p perplexity` lists all nine.

**Semantics (accepted trade-off):** tier-aliases are tier selectors, not
model identifiers. Perplexity presets are dynamic — the underlying model can
change at any time (verified 2026-10-14: `fast` routes to
`openai/gpt-6-luna`, not Sonar). This is documented in CLI help text and the
skill doc.

### CLI (flags unchanged; behavior restored)

- `conduit query --model <any of the 9 names> "..."` — works again
- `conduit query -C / --citations` — prints sources extracted from the Agent
  API's `search_results` output items; metadata shape unchanged
  (`[{title, url, source, date}, ...]` under `message.metadata["citations"]`),
  so `handle_citations` and its output format are untouched
- `--search-domain` — maps to
  `tools: [{"type": "web_search", "filters": {"search_domain_filter": [...]}}]`
- `conduit batch -m <perplexity model>` — works (same client path)
- `--deep-research` / `--deep-research-tier` — **unchanged**; these are
  Gemini features (handler coerces to `gemini-3.5-flash`), out of scope

### Python API

- `PerplexityClient.query()` text path: `POST /v1/agent` with
  `{"preset": ..., "input": ...}` (plus optional `instructions`,
  `temperature`, `top_p`, `max_output_tokens`, `tools`). Answer text extracted
  from the `message` item in the typed `output` array. Citations from
  `search_results` items into message metadata.
- `PerplexityClient.query()` structured path
  (`output_type="structured_response"`): sends
  `response_format: {"type": "json_schema", "json_schema": {...}}` derived
  from the Pydantic `response_model`; parses the returned JSON string from the
  message item; validates with `response_model.model_validate()`.
- Domain types unchanged: `GenerationRequest`, `GenerationResult`,
  `AssistantMessage`, `ResponseMetadata` (no new fields).

### Skill doc

Update `$BC/skills-project/conduit/SKILL.md` (symlinked to
`~/.opencode/skills/conduit/SKILL.md`, so the live skill updates in place):

1. **Replace** the "Perplexity Agent API migration (live-verified 2026-10-14)"
   workaround section (currently: 403 warning, raw-curl probe, "use gemini3
   `--citations` instead") with a "Perplexity (Agent API)" section that guides
   LLMs to the fixed conduit path: the 9-name model table, when to use which
   preset (fast = quick lookups, low/medium = multi-step research, high =
   exhaustive, xhigh = open-ended agentic), `--citations` usage, and the
   dynamic-preset caveat.
2. **Update** the "When to use which model" Perplexity bullet (currently says
   "`--model sonar` is BROKEN … use the raw curl probe").
3. **Update** the `--citations` flag row ("Perplexity sonar models" →
   "Perplexity models").
4. **Update** the Model aliases table to document the Perplexity names
   (aliases → presets; presets first-class).
5. **Tidy** the env-var section ("(sonar) models" → "(Perplexity) models").
6. Keep the Gemini-grounded alternative note (`gemini3 --citations`) — still
   valid.
7. Existing `sonar-pro` batch/pipe examples stay valid via aliases; no rewrites
   required.

## Non-goals

- **Streaming.** No `--stream` flag exists in the CLI. If `stream=True` is
  passed in the request DTO, raise `NotImplementedError` with a clear message.
- **Model pinning.** No exposure of the underlying model
  (e.g. `openai/gpt-6-luna`) — presets only.
- **Third-party model access** through the Agent API (OpenAI/Anthropic/Google
  via Perplexity) — Perplexity presets only.
- **`ResponseMetadata.cost` field.** The API returns a USD `cost` object in
  `usage`; adding cost tracking is a cross-provider schema change (future
  project).
- **`--deep-research` / `--deep-research-tier` changes** — Gemini feature.
- **`previous_response_id` conversation state** — history continues to be
  replayed as input items (existing `--chat` behavior).
- **Richer citation metadata** (`last_updated`, `snippet`) — metadata shape
  stays `{title, url, source, date}` to avoid CLI changes.
- **`tokenize()` changes** — keep the `cl100k_base` approximation.
- **Headwater/other providers** — untouched.
- **Dep removal** — `instructor[perplexity]` stays in pyproject.toml
  (other clients may use instructor); the Perplexity client simply stops
  importing it.

## Design decisions

1. **Both aliases + presets as the model surface** (user decision).
   - Chosen: keep `sonar*` names mapped to presets AND register all five
     presets as first-class models.
   - Why: full backward compatibility (muscle memory, skill docs, batch
     examples, any scripts using `-m sonar-pro`) plus access to the two tiers
     the old names don't cover (`medium`, `xhigh`).
   - Rejected: presets only (breaks existing usage); aliases only (hides
     `medium`/`xhigh`).

2. **Tier-alias semantics** (user decision). `sonar` → `fast` etc. select a
   tier, not a model; the underlying model is Perplexity-managed and may vary.
   Rejected: requiring Sonar pinning — impossible, sonar model names are
   rejected by the Agent API with 400.

3. **Native json_schema for structured output** (user decision, after live
   verification 2026-10-14). Send `response_format` json_schema from the
   Pydantic `response_model`; validate the result; keep a loose-parse rescue
   (first `{` to last `}`) as fallback before failing.
   - Why: the Agent API supports it natively (verified: strict schema returned
     perfectly valid JSON) and "structured outputs are not restricted to
     specific Perplexity models".
   - Rejected: instructor (wraps chat completions only — the endpoint is dead;
     no Responses factory in instructor 1.12.0); prompt-only JSON (the API can
     guarantee the schema for us).

4. **Transport: plain `httpx.AsyncClient`, not the OpenAI SDK.**
   - Chosen: direct `POST /v1/agent` via httpx, parse the response as a JSON
     dict.
   - Why: the Agent API's `output` array contains Perplexity-specific item
     types (`search_results`) that the openai SDK's typed output-item union
     may choke on; `preset` and `web_search` tool filters aren't in the SDK's
     request types and would need `extra_body` gymnastics. httpx gives full
     control with no deserialization surprises.
   - Rejected: `AsyncOpenAI(...).responses.create` (SDK type friction);
     Perplexity's own SDK (not currently a dependency; httpx is lighter).
   - `httpx` must be added as a **direct** dependency in pyproject.toml
     (currently only transitive via openai/instructor).

5. **Request construction.**
   - System message → top-level `instructions` field (docs-recommended).
   - Single user message, no system → `input` as a plain string.
   - Anything else (history, `--chat`) → `input` as an array of
     `{type: "message", role, content}` items.
   - `max_tokens` (DTO) → `max_output_tokens` (API rename).
   - `temperature`/`top_p` passed through when set. Caveat: silently ignored
     by GPT-5-family models (which `fast`/`low` currently route to) —
     documented, not testable.
   - client_params: `return_citations` accepted and ignored (search results
     always come back); `search_domain_filter` and `search_recency_filter`
     mapped into `tools[0].filters` (same names on the `web_search` tool);
     unknown params still rejected.

6. **Response parsing.**
   - Answer: last `message` item with `role: "assistant"` →
     `content[].text` where `type == "output_text"`. (Raw JSON has no
     `output_text` convenience field — that's SDK-only. Verified 2026-10-14.)
   - Citations: flatten `results[]` from all output items with
     `type in {"search_results", "web_search"}` (accept both defensively),
     dedupe by URL, normalize to `{title, url, source, date}`.
   - Tokens: `usage.input_tokens` / `usage.output_tokens` (verified present).
   - Stop reason: `status == "completed"` → STOP; `"incomplete"` → LENGTH if
     `incomplete_details.reason == "max_output_tokens"` else ERROR;
     `"failed"` → raise with the API error.
   - `model_slug`: the **requested** model name (e.g. `fast`, `sonar`), not
     the underlying model — keeps `tokens`/odometer grouped by what the user
     asked for.
   - No `message` item / empty text → raise a clear error (mirrors the
     headwater EMPTY-response pattern).

7. **Errors.** Non-2xx → parse the JSON body's `error.message` and raise
   `ValueError(f"Perplexity API error ({status_code}): {message}")`. Missing
   key → existing `ValueError("PERPLEXITY_API_KEY environment variable not
   set.")`. Timeout: 600s (high/xhigh presets run long agentic loops).

8. **`research_models.py` needs no change.** It hardcodes `model="sonar-pro"`,
   which remains a valid alias — the capability-discovery calls are revived by
   fixing the client, not by renaming.

9. **No uv-tool reinstall for code.** The `conduit` tool is installed
   **editable** from this repo (`uv-receipt.toml` confirms), so source changes
   are live immediately. Only the new `httpx` direct dependency may require a
   tool-env refresh (`uv tool upgrade --reinstall conduit` or equivalent);
   httpx is already present in the tool venv transitively, so this is a
   correctness step, not a blocker.

10. **Skill doc is part of "done"** (user decision). The change is incomplete
    without updating `$BC/skills-project/conduit/SKILL.md` — it currently
    instructs agents to avoid conduit for Perplexity and use raw curl.

## Changes

1. **`src/conduit/core/clients/perplexity/client.py`** — rewrite the two
   generation paths and client init. Keep class name, `query()` dispatch,
   `tokenize()`, and the public surface.
   - `_initialize_client()` → `httpx.AsyncClient(base_url="https://api.perplexity.ai",
     headers={"Authorization": f"Bearer {key}"}, timeout=600.0)`; drop
     instructor imports.
   - New `PRESET_MAP` (9 names → 5 presets); `request.params.model` not in
     map → `ValueError`.
   - `_convert_request()` → build `PerplexityPayload` (preset, input,
     instructions, temperature, top_p, max_output_tokens, tools,
     response_format for the structured path).
   - `_generate_text()` → `await self._client.post("/v1/agent", json=body)`;
     parse per Design decision 6; attach citations metadata.
   - `_generate_structured_response()` → same POST with `response_format`;
     parse JSON from message text → `model_validate`; loose-parse rescue
     fallback.
   - `stream=True` → `NotImplementedError`.
2. **`src/conduit/core/clients/perplexity/payload.py`** — replace
   `PerplexityPayload(OpenAIPayload)` with an Agent-API-shaped Pydantic model:
   `preset: str`, `input: str | list[dict]`, `instructions: str | None`,
   `temperature: float | None`, `top_p: float | None`,
   `max_output_tokens: int | None`, `tools: list[dict] | None`,
   `response_format: dict | None`.
3. **`src/conduit/core/clients/perplexity/message_adapter.py`** — convert a
   `Message` to an Agent-API input item `{"type": "message", "role": ...,
   "content": <text>}` (text-only; raise on non-text content).
4. **`src/conduit/core/model/models/models.json`** — `"perplexity"` block
   becomes `["fast", "low", "medium", "high", "xhigh", "sonar", "sonar-pro",
   "sonar-reasoning", "sonar-deep-research"]`.
5. **`src/conduit/apps/cli/commands/base_commands.py`** — help-text only:
   `--citations` → "(Perplexity models; Google Gemini via grounding)";
   `--search-domain` → "(Perplexity models only)".
6. **`pyproject.toml`** — add `httpx` to direct dependencies.
7. **`tests/test_clients.py`** — replace the Perplexity section (currently
   live tests against dead endpoints):
   - Unit: preset mapping (all 9 names); request-body construction
     (string input / instructions+input / history items / domain filter →
     tools); response parsing from fixtures (answer + citations + usage +
     stop reason); structured parse (valid + malformed-with-rescue); 4xx error
     → ValueError with API message.
   - Live (skipif when `PERPLEXITY_API_KEY` unset): one `fast` text query
     asserting non-empty answer + citations metadata; one `fast` structured
     query asserting a parsed model instance. Keep live calls ≤3 (credits).
   - Fixtures: copy today's live probes into `tests/fixtures/`
     (`perplexity_agent_text.json`, `perplexity_agent_json_schema.json`).
8. **`$BC/skills-project/conduit/SKILL.md`** — per Interface/Scope "Skill
   doc" (items 1–7). This file is outside the conduit-project git repo
   (skills-project is its own repo) — commit there separately if it's a git
   repo.

## Acceptance criteria

1. `conduit query --raw --model fast "Reply with exactly: perplexity-ok"`
   prints `perplexity-ok` (live).
2. `conduit query --raw --model sonar "..."` succeeds (alias → `fast`) (live).
3. All five preset names and all four alias names dispatch to
   `PerplexityClient` and produce the correct `preset` value in the request
   body (unit test, all 9 names).
4. `conduit query --model sonar-pro -C "latest on X"` prints the answer then a
   Sources block with titles and URLs; `message.metadata["citations"]` entries
   have exactly the keys `{title, url, source, date}` (live + unit).
5. A request built with `client_params={"search_domain_filter": ["example.com"]}`
   contains `tools == [{"type": "web_search", "filters":
   {"search_domain_filter": ["example.com"]}}]` in the body (unit).
6. `output_type="structured_response"` with a Pydantic `response_model`
   returns `message.parsed` as an instance of that model, with citations
   metadata still attached (unit fixture + one live call).
7. A malformed JSON answer (fixture) is rescued by the loose-parse fallback
   when the extracted substring is valid; unresolvable text raises an error
   containing the raw text (unit).
8. A 400 API error body produces `ValueError` whose message includes the API's
   `error.message` text (unit, mocked response).
9. `models -p perplexity` lists all nine names (live CLI).
10. `conduit batch -m sonar-pro "Q1" "Q2"` completes both prompts (live).
11. The scoped test suite passes: `uv run pytest tests/test_clients.py` (plus
    the model-store tests touched by the models.json change).
12. Skill doc: no remaining "BROKEN"/workaround language for Perplexity;
    contains the 9-name table, preset guidance, and dynamic-preset caveat
    (review gate).
13. From a clean shell (no repo venv), `conduit query --model fast "..."`
    works via the installed uv tool (self-serve verification for Brian).

## Risk Assumptions & Edge Cases

- **Dynamic presets:** the underlying model can change at any time (verified
  today: `fast` = `openai/gpt-6-luna`). No acceptance criterion may assert
  the underlying model; `model_slug` stores the requested name.
- **`strict` in json_schema:** verified working with a flat strict schema.
  Pydantic `model_json_schema()` emits `$defs` for nested models, which
  strict mode rejects. Mitigation: omit `strict` from `response_format`
  (optional in the Responses API); if the API rejects non-strict, flatten
  schemas or set strict only when no `$defs` are present. Plan must handle
  both flat and nested `response_model`s.
- **`search_results` vs `web_search` item type:** live probe shows
  `search_results`; docs prose mentions `web_search` items in one place.
  Parser accepts both.
- **No `output_text` in raw JSON** (SDK convenience only) — parser must use
  the message item's `content[].text`.
- **Multiple `search_results` items** on multi-step presets (low/high/xhigh) —
  flatten and dedupe by URL.
- **`temperature`/`top_p` silently ignored** for GPT-5-family models (fast/low
  today) — documented caveat, not testable.
- **Long-running presets** (high/xhigh): 600s timeout; a `failed`/`incomplete`
  status after minutes must surface a clear error, not hang.
- **Empty answer** (no message item): raise a clear error mirroring the
  headwater EMPTY-response pattern.
- **Credits:** live tests cost real money (~$0.01–0.05/call observed) — keep
  to ≤3 live calls, skipif without key.
- **Env:** `PERPLEXITY_API_KEY` must be in the calling shell (existing
  behavior; skill doc keeps the caution about `~/.secrets` sourcing).
- **skills-project repo:** if `$BC/skills-project` is a git repo, the SKILL.md
  change gets its own commit there (separate from conduit-project).

## Implementation Hints & Complexity

- **High complexity:** `client.py` rewrite (two generation paths, request
  construction, response parsing, error handling) — the core of the work.
- **Medium:** test suite (fixture-driven units + minimal live smoke).
- **Low:** `models.json`, CLI help text, `pyproject.toml`, `payload.py`,
  `message_adapter.py`, skill doc.
- **No further API discovery needed** — transport decision (httpx) is final;
  request/response shapes verified live 2026-10-14.
- **Fixtures available:** `/tmp/opencode/pplx_probe.json` (text response,
  `fast`), `/tmp/opencode/pplx_jsonschema.json` (json_schema response) — copy
  into `tests/fixtures/` during the plan.
- **Pydantic v2** in the repo (2.12.3) — use v2 syntax (`model_json_schema()`,
  `model_validate`).
- **Ruff line-length 88**; pytest addopts include `-x --pdb` — run tests
  scoped.
