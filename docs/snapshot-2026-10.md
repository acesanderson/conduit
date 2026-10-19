# Conduit — Architecture Snapshot

**Date**: 2026-10-19 · **Commit**: `72f7c33` (main, unpushed +10) · **Version**: 2.0.0
**Purpose**: A self-contained, LLM-seedable snapshot of what Conduit is, how it works, what
hurts, and where it might go — intended as the primary context artifact for a redesign
conversation with a capable LLM. The redesign intents are in §11 (Change Cases).
**Audience**: An external architect (human or LLM) with no prior knowledge of this codebase.
**Method**: Reconstructed by an agent with full repo read access + live API access on
2026-10-19. Numbers below were measured that day, not estimated.

## 0. How to read this document

Every substantive claim carries a tag:

- **[FACT]** — observed directly in code, config, or live API behavior on 2026-10-19.
- **[INTENT]** — inferred from docs, comments, commit messages, or the maintainer's stated
  goals. Directionally true, possibly stale.
- **[DEBT]** — a known defect, wart, or load of unfinished work. Redesign should not
  faithfully reproduce these.

File paths are given relative to the repo root. Source root is `src/conduit/`.
Path pointers exist so a follow-up reader can deep-dive; this document deliberately
does not inline source code.

---

## 1. Thesis

Conduit is a solo-maintained, multi-provider LLM application framework (Python 3.12+,
~23.4k LOC across 206 files) whose core value proposition is: *write provider-agnostic
LLM code once, and get caching, session persistence, structured extraction, tool
calling, streaming, cost metering, and remote execution for free* **[FACT]**. It wraps
8 providers behind one DTO layer, ships a conversation FSM, a click CLI, a chat TUI,
five Postgres-backed subsystems, a strategy library (summarization/rag/document-edits),
and a separate eval harness **[FACT]**. It is simultaneously (a) a personal toolbelt,
(b) a library imported at runtime by two other self-hosted services (headwater, siphon),
and (c) a Cronicle-scheduled eval platform **[INTENT]**. The tension worth naming up
front: the library's *substrate* (provider abstraction + DTOs + storage) is stable and
reusable, while its *surface area* has grown organically around one person's evolving
workflow — chat TUI, skills system, seven CLI entry points, three orchestration tiers,
a strategy zoo — and the ecosystem it serves (providers, model names, third-party
SDKs) churns faster than any hand-maintained abstraction can absorb **[FACT, verified
daily: the hyperscaler model registry was rewritten wholesale on 2026-10-19]**.

## 2. Forces and quality attributes

What the design is actually optimizing for, ranked by observed weight:

1. **Provider churn absorption** [FACT]. Model names, endpoint quirks, and SDK params
   change constantly. Conduit's answer: a data-driven registry (`models.json`,
   `aliases.json`) plus per-provider adapter modules, so a provider breakage is a
   localized edit. Yesterday's migration touched 11 files and no call sites.
2. **Local + cloud parity** [FACT]. First-class Ollama support (multi-server registry,
   host-specific model caches, context-size config) with the same DTOs as cloud APIs.
   Local models are load-bearing for cost control: production summarization routes
   almost everything to self-hosted gpt-oss/gemma4 on the homelab [FACT, see
   `strategies/summarize/summarizers/routing.py`].
3. **Cost visibility** [FACT]. An "odometer" subsystem persists token events to
   Postgres; a `usage` CLI reports spend. Budget consciousness is a design force, not
   an afterthought.
4. **Persistence by default** [FACT]. Sessions, messages, cache entries, and token
   events all land in Postgres via a shared asyncpg pool layer. Resumable conversations
   are a first-class concept (`PersistenceMode.RESUME`).
5. **Structured extraction** [FACT]. Instructor-based `structured_response` output type
   on every client; Pydantic model in, parsed instance out.
6. **Solo-maintainer ergonomics** [FACT]. Rich progress UI, fuzzy model-name recovery,
   aliases for everything, one-script deploys. Every affordance reduces context-switching
   for one power user.
7. **Delegation to LLMs as a design pattern** [FACT]. The model registry's capability
   specs are themselves researched by an LLM (Perplexity `sonar-pro` via
   `core/model/models/research_models.py`); evals use LLM-as-judge; production
   summarization routing is LLM-tiered. The codebase already trusts models with
   maintenance tasks.

Constraints that any redesign must respect (or explicitly override):

- **Consumers exist** [FACT]. `headwater` imports conduit as a library and caches it at
  process start (restart required after any change — see repo `CLAUDE.md`); `siphon`
  imports the RoutingSummarizer/PRODUCTION_ROUTING directly. Both are dependencies of
  conduit too (`pyproject.toml` lists `headwater_api`, `headwater_client`, `siphon_api`,
  `siphon_server`) — **the coupling is bidirectional** [DEBT].
- **Three hosts + NAS** [FACT]. caruana (primary: headwaterrouter :8081, bywater :8080),
  alphablue (GPU/vllm, formerly deepwater :8080), NAS mounted at `$NAS` for eval
  artifacts. Deploy = `scripts/deploy.sh` (git push/pull) + headwater restart.
- **One maintainer, no CI** [FACT, inferred: no CI config in repo; tests run manually].
  Test debt compounds silently (see §12).
- **Keys come from `~/.secrets`** [FACT]. Live tests need ANTHROPIC/OPENAI/GOOGLE/
  PERPLEXITY keys in-env; the mocked suite must run keyless (currently doesn't — §12).

## 3. Module view

Layers as directories under `src/conduit/`, with measured LOC (blank/comment excluded
is approximate; raw `wc -l` totals below):

| Layer | LOC | Responsibility |
|---|---|---|
| `core/` | 9,876 | Clients (8 providers), orchestration (`conduit/`), Engine FSM, model registry, stream parser, in-tree eval |
| `apps/` | 4,661 | Chat TUI, click CLI (7 entry points), utility scripts |
| `strategies/` | 2,310 | Summarization (13+ algorithms incl. tiered routing), RAG, document-edits |
| `capabilities/` | 1,681 | Tool registry + built-in tools (fetch, files), skill registry (SKILL.md-style) |
| `domain/` | 1,640 | DTOs: Messages/Contents, GenerationParams/Request, Response/Metadata, Conversation, ConduitOptions, exceptions |
| `storage/` | 1,565 | Postgres: cache, sessions/messages, token events (odometer), ModelSpec repo, db pool manager |
| `utils/` | 877 | Progress/logging (rich), concurrency warnings |
| `middleware/` | 236 | The `@middleware` decorator + context manager (cache, console, logging, telemetry) |
| root files | 408 | `sync.py`, `async_.py`, `batch.py`, `remote.py`, `skills.py`, `config.py` — the five public import surfaces |

Dependency discipline: `domain/` imports nothing from `core/` or `apps/` [FACT];
`core/clients/*` depend on `domain/` DTOs only; `apps/` sits on top. The client layer
shares payload base classes across providers — `OpenAIPayload` is inherited by the
Google, Perplexity, Mistral, and Ollama payloads [FACT] — so an OpenAI-shape change
ripples to four providers [DEBT, intentional reuse but a hidden blast radius].

**Model registry** (`core/model/models/`): `models.json` (per-provider slug lists,
ollama entries injected at runtime from host cache dirs), `aliases.json` (33 short
names, validated + repointed 2026-10-19), `providers.jsonl` (ProviderSpec records via
`ProviderStore`), and `ModelSpec` rows in Postgres carrying capability booleans
(image_gen, audio_analysis, reasoning, heavy, …) **researched by Perplexity** rather
than hand-authored (`research_models.py`) **[FACT]**. `ModelStore` is the façade:
alias resolution, provider identification (unknown → ollama fallback), client
selection, capability queries, and DB↔JSON consistency sync.

**Client contract** (`core/clients/client_base.py`): `_convert_message`,
 `_convert_request`, `async query(GenerationRequest) -> GenerationResult`,
`async tokenize(...)`. Each provider package ships client + message_adapter +
tool_adapter + payload (+ modality params for image/audio/transcription) [FACT].
Output types dispatched inside each client: `text`, `structured_response`, `image`,
`audio`, `transcription` [FACT]. The Google client is dual-stack: OpenAI-compatible
endpoint for text, native `google-genai` SDK for image and TTS [FACT] (the
OpenAI-compat speech endpoint 404s for Gemini TTS — verified live 2026-10-19).

**Capabilities** (`capabilities/`): `Tool` (Pydantic, function-calling shape with
callable attached), `ToolRegistry` (injectable via `ConduitOptions.tool_registry`,
parallel tool calls supported), two built-in tools (fetch with rotation, files), and
a `SkillRegistry` that loads skill definitions from a directory and renders them into
a Jinja2 system prompt (`skills.py` → `SkillConduit`). This is a proto-agent layer
[FACT].

**Strategies** (`strategies/`): the summarizer family (one_shot, map_reduce,
recursive, rolling_refine, map_dedupe_reduce, chain_of_density, atomic_proposition,
hierarchical_tree, cluster_select, schema_extraction, extractive_pre_filter, plus
`routing.py` with a tiered PRODUCTION_ROUTING matrix keyed on token count) is the
most heavily exercised code outside core [FACT, per eval history and siphon
adoption]. `document_edits` and `rag` are smaller siblings. A `future/` directory
duplicates several summarizers verbatim [DEBT].

## 4. Runtime views

Four execution paths share the same DTOs:

**A. Model path (the fast pipe).**
`ModelSync/ModelAsync(model).query(input, params, options)` → `pipe()` decorated with
`@middleware` (cache short-circuit, progress console, logging, telemetry via
`middleware_context_manager`) → `client.query(request)` → per-provider message/tool
adapters → provider SDK/HTTP → response → `GenerationResponse` (message +
`ResponseMetadata`: duration, model_slug, token counts, stop_reason) [FACT].
Token counting is provider-specific (Anthropic counts tokens via its API; OpenAI uses
tiktoken with a cl100k fallback for unknown slugs) [FACT].

**B. Conduit path (the FSM).**
`Conduit(prompt=Prompt(jinja), params, options).run(input_variables)` → renders
template → `Engine.run(conversation, params, options)` — a conversation FSM with
states GENERATE / EXECUTE / TERMINATE / INCOMPLETE (`domain/conversation/conversation.py`)
where EXECUTE is the tool-invocation loop → same Model pipe underneath [FACT].
Sessions/messages persist through `ConduitOptions.repository`; `parallel_tool_calls`
is an option; instructor wraps the client for `structured_response` [FACT].
An in-tree eval module (`core/eval/`, `core/workflow/` with harness/step/protocols)
builds on this path [FACT, lightly used relative to the external evals/ harness].

**C. Remote path.**
`RemoteModelSync/RemoteModelAsync` (`core/model/model_remote.py`, re-exported by
`remote.py`) ship the request over HTTP to a headwater server (host aliases: bywater,
headwater) which executes with its local ollama cache and returns the result [FACT].
This is how the homelab's GPUs serve models to any machine. Ground rule: all remote
ops go through headwater, never direct SSH (repo `CLAUDE.md`) [INTENT].

**D. Batch path.**
`ConduitBatchSync/ConduitBatchAsync` over prompts × inputs with persistence [FACT].
Also surfaced through the CLI `batch` command.

## 5. Deployment and allocation

| Thing | Where | Notes |
|---|---|---|
| Library code | git → `scripts/deploy.sh` → caruana + alphablue | push/pull only; **headwater restart required** (imports conduit, caches at boot) [FACT, CLAUDE.md] |
| headwaterrouter :8081, bywater :8080 | caruana | bywater serves gpt-oss:latest + gemma4:latest (gemma4 moved here 2026-06-21 when alphablue became vllm-exclusive) [FACT, routing.py comments] |
| deepwater :8080 | alphablue | GPU worker; per routing comments now vllm-focused [FACT-comment / possibly stale] |
| Postgres ("conduit" DB) | reached via `dbclients` (preferred-host discovery) | tables: `conduit_cache_entries`, `conduit_sessions`, `conduit_messages`, `token_events`, `model_specs` [FACT] |
| Eval artifacts | `$NAS/evals/<repo>/<eval>/` | fail-fast if NAS unmounted; provenance in filenames (eval, UTC ts, host) [FACT, evals/ARCHITECTURE.md] |
| Cronicle | schedules eval jobs (`jobs/`) | lifecycle is maintainer-owned; agents may update metadata but never enable/disable events [FACT, CLAUDE.md] |
| Secrets | `~/.secrets` (ANTHROPIC/OPENAI/GOOGLE/PERPLEXITY/GROQ/MISTRAL/… keys) | never in repo [FACT] |

## 6. Data stores

All Postgres, one shared asyncpg pool singleton (`storage/db_manager.py`) acquired by
per-repository async wrappers; sync-facing repos run `asyncio.run` per call and close
the pool in-loop (pool-leak fixed 2026-10-19 — §12) [FACT].

- `conduit_sessions` / `conduit_messages` — conversation persistence, leaf-message
  based reconstruction (a Conversation can be rebuilt from a leaf message ID) [FACT].
- `conduit_cache_entries` — request/response cache, short-circuits in middleware [FACT].
- `token_events` — the odometer: per-call token/cost events powering the `usage` CLI
  (OpenRouter-aware) [FACT].
- `model_specs` — capability matrix researched by Perplexity (see §3). 45 rows after
  the 2026-10-19 migration [FACT].
- Ollama model caches — *not* Postgres: per-host filesystem state directories feed
  `models.json["ollama"]` at runtime; context sizes come from a user config file
  (`OLLAMA_CONTEXT_SIZES_PATH`), defaulting to 32k with a warning [FACT].

## 7. Extension points

The seams a redesign (or a plugin) would use today:

1. **New provider**: implement `Client` + message_adapter + tool_adapter + payload
   under `core/clients/<name>/`, add a slug list to `models.json`, register in
   `ModelStore.get_client` dispatch, add ProviderSpec row. ~4 files + 2 data edits [FACT].
2. **New middleware concern**: extend `middleware/middleware.py` +
   `context_manager.py` — currently monolithic decorator, not a chain [DEBT: no
   ordered middleware stack; adding one means editing the single decorator].
3. **New tool**: `capabilities/tools/` package + registry registration; skills can
   wrap tools via the SkillRegistry directory convention [FACT].
4. **New strategy**: subclass pattern under `strategies/`; summarize family has the
   richest precedent (routing matrix accepts new profiles) [FACT].
5. **New output modality**: extend `OutputType`, add dispatch arm + params model in
   each client (image/audio/transcription show the pattern) [FACT].
6. **New CLI verb**: click command under `apps/cli/commands/` + handler + entry point
   in pyproject `[project.scripts]` [FACT].

## 8. Agent-SDK-relevant primitives

Inventory of substrate that already exists for the stated agent-SDK ambition
(§11, change case 3). An agent SDK is essentially: model loop + tool dispatch +
context management + streaming + session state + observability. Conduit has [FACT]:

- Tool calling end-to-end: `Tool`/`ToolRegistry`/`ToolFunction` DTOs, per-provider
  `tool_adapter`s, `ToolCall`/`ToolMessage` (with tool_call_id linkage),
  `parallel_tool_calls`, and the Engine FSM's EXECUTE state as the loop [FACT].
- Context management: Conversation/Session persistence, resumable via leaf message,
  Postgres-backed [FACT].
- Structured outputs: instructor on every client (JSON-schema mode on Google) [FACT].
- Streaming: `core/parser/stream/` with per-provider stream parsing, AsyncStream in
  results [FACT].
- Observability: odometer token events, middleware telemetry, response metadata
  (duration/stop_reason/token counts) [FACT].
- Skills: directory-loaded skill definitions rendered into system prompts — an
  agent-capability mechanism predating the SDK idea [FACT].
- Multi-model routing: registry + aliases + capability specs; tiered production
  routing precedent [FACT].
- Remote workers: headwater servers = model execution on other hosts [FACT].

What's missing for a real agent SDK (honest gaps): no agent loop abstraction above
Engine (single-turn + tool-exec, not multi-agent orchestration), no subagent spawning,
no interrupt/approval gates, no trajectory/episode recording distinct from chat
sessions, no cost budgets per agent, no sandboxing of tools beyond "it's Python you
wrote" [FACT-by-absence].

## 9. Replaceability assessment

For the "delegate to third-party" change case: what it would cost to remove each
subsystem.

| Subsystem | Interface surface | Coupling | Blast radius if swapped | Notes |
|---|---|---|---|---|
| Provider clients (`core/clients/`) | `Client` base + DTOs | High (everything calls it) | Library-wide | Candidates: LiteLLM, OpenRouter SDK, provider SDKs directly. Would surrender per-provider quirks handling (max_tokens→max_completion_tokens class of fix) [INTENT-analysis] |
| Model registry (`core/model/models/`) | `ModelStore` façade | High (routing, validation, capabilities) | Library + CLI + evals | Data-driven core is thin (~500 LOC); the LLM-researched ModelSpec layer is the novel part and is itself delegatable to any catalog API [INTENT] |
| Storage (`storage/`) | 5 repositories + pool manager | Medium (options inject them) | Sessions/cache/cost | Cache layer swappable for any KV; sessions could ride on any store; odometer could ride on an observability vendor [INTENT] |
| Middleware | single decorator | Low-Medium | Cache+console+telemetry | Monolithic; third-party equivalents (Langfuse etc.) would want a real hook chain first [DEBT-informed] |
| Strategies (`strategies/`) | Python classes | Low (imported by siphon for routing) | Siphon only | Summarizer zoo is a strong candidate for delegation to reasoning models — much of it exists to compensate for weak local models [INTENT-inference] |
| Evals (`evals/`, `jobs/`) | standalone harness | Low (imports conduit) | Eval practice only | Deliberately separate three-layer design; could survive a conduit rewrite untouched, or be replaced by a hosted eval platform [INTENT] |
| Chat TUI (`apps/chat/`) | user-facing | Low | convenience only | Could be dropped for terminal agent CLIs wholesale [INTENT] |
| CLI (`apps/cli/`, entry points) | click commands | Medium (uses ModelStore, batch, cache) | daily driver for maintainer | `models`/`ask`/`imagegen`/`usage` are high-frequency for one user [FACT-inferred] |
| Capabilities (tools/skills) | Tool/Skill registries | Medium (options + Engine) | agent features | The seed of the agent SDK; keep-or-absorb decision central to change case 3 [INTENT] |
| Remote execution (`remote.py`, headwater) | HTTP contract w/ headwater | Medium | homelab topology | Deep integration with self-hosted infra; a SaaS agent stack would not need it [INTENT] |

## 10. Golden-path scenarios

**S1 — CLI one-shot (`ask`)**: user runs `ask "…"` → `conduit_cli.query_entrypoint`
→ ModelSync → ModelStore.validate_model (alias→slug) → identify_provider → client →
middleware (cache check) → provider API → Rich-rendered response; token events upserted
to `token_events` [FACT, paths: `apps/scripts/conduit_cli.py`, `apps/cli/query/`].

**S2 — Structured extraction**: `Conduit(prompt, params=GenerationParams(model=…,
response_model=PydanticModel, output_type="structured_response")).run(…)` → Engine
renders → client `_generate_structured_response` → instructor (function-calling on
OpenAI/Anthropic, JSON-mode on Google) → parsed instance on
`response.message.parsed` [FACT].

**S3 — Tool loop**: `Conduit` with `options.tool_registry` → payload carries tool
schemas → model returns ToolCalls → Engine EXECUTE state → tool functions run →
ToolMessage(s) appended → GENERATE again → final text; `parallel_tool_calls` fans
out [FACT].

**S4 — Chat session with resume**: ChatApp (`apps/chat/`) builds ChatEngine →
Conversation (Postgres-backed) → `/model` switches slug live → session resumes from
stored leaf message via `PersistenceMode.RESUME` [FACT].

**S5 — Remote local-model query**: `RemoteModelSync(model="gpt-oss:latest",
host_alias="bywater").query(…)` → HTTP to caruana:8080 → headwater runs ollama with
its cache → result back; caller never has the model locally [FACT].

**S6 — Tiered production summarization (siphon)**: document text → token count →
PRODUCTION_ROUTING picks tier (≤3k → gpt-oss/bywater OneShot; larger →
rolling_refine/map_dedupe_reduce, possibly cross-host gemma4) → per-tier params →
result with guideline-formatted output [FACT-comment-documented; tier bounds tuned
12k→5k→3k by hallucination incidents (commit `0578342`); gemma4 relocated
deepwater→bywater in `7356987`].

**S7 — Eval job**: Cronicle fires `jobs/<eval>.py` → NAS artifact paths (fail-fast
if unmounted) → `EvalRunner` over `ConduitDatasetAsync` → run matrix (models ×
strategies × hosts) → LLM-as-judge (gemini) scoring → results CSV + status JSON +
run log on NAS → optional xlsx export [FACT, `evals/ARCHITECTURE.md`].

**S8 — Registry migration + capability sync** (the 2026-10-19 play, ~40 min):
edit `models.json` slugs → repoint `aliases.json` → verify slugs against live
provider model-list endpoints → fix client param shapes discovered by smoke tests
(e.g. gpt-image rejects DALL-E params; gpt-6 family rejects `max_tokens`) → run
mocked suite → `ModelStore.update()` syncs `model_specs` (Perplexity researches new
slugs, deletes stale rows) → live smoke through real client paths [FACT, this
document's own provenance].

## 11. Change cases

Stated redesign intents from the maintainer, 2026-10-19 [INTENT]:

**CC1 — Delegate functionality to third-party models/services.**
Move capabilities out of the library and onto hosted offerings where the
self-hosted version no longer earns its complexity. Candidates visible in the code:
summarization strategy zoo (§9), model-catalog maintenance, transcription/image-gen
(these are already thin passthroughs), possibly the entire client layer via a router
(OpenRouter/LiteLLM). Constraint: cost control currently depends on local models;
delegation must not silently inflate spend (odometer exists to catch this).

**CC2 — Refocus the library's purpose, possibly entirely.**
The maintainer may pivot what conduit is *for*. The snapshot's job is to make the
pivot cheap to reason about: which layers are the durable substrate (DTOs, registry,
storage) versus accumulated surface (chat TUI, CLI verbs, strategy zoo).

**CC3 — Build an agent SDK over a pi-coder-style model, inspired by Anthropic's
Agent SDK.**
Conduit already holds most substrate (§8). The strategic question is whether to grow
the SDK inside conduit (absorbing Engine/ToolRegistry/Conversation) or to write a
fresh SDK and have it *consume* conduit's provider layer as a library — and whether a
coding-model-under-the-hood changes the shape (coding agents want file tools,
sandboxes, checkpoints — none exist yet, §8 gaps).

Questions the maintainer wants challenged [INTENT]:
- Is the multi-provider abstraction worth its cost in 2026, given routers exist?
- Is the Engine FSM + Conversation persistence the right base for agents, or
  ballast?
- Should the eval harness survive a rewrite, or is it the actual product?
- What is the minimum viable surface for an agent SDK on a coding model — and does
  any of conduit's 23k LOC belong in it verbatim?

## 12. Debt register

Ordered by redesign-relevance (high = will bite a rewrite first):

1. **Bidirectional coupling with consumers** [DEBT]. `pyproject.toml` depends on
   `headwater_api`/`headwater_client`/`siphon_api`/`siphon_server` while those services
   import conduit. A redesign must untangle or consciously keep this knot.
2. **Monolithic middleware** [DEBT]. One decorator does cache+console+logging+
   telemetry; no ordered hook chain. Third-party observability wants hooks.
3. **`OpenAIPayload` shared by 4 providers** [DEBT]. OpenAI-shape changes ripple to
   Google/Perplexity/Mistral/Ollama payloads.
4. **Test suite rot** [DEBT]. ~53 test files; mocked core suite: 127 pass / 43
   pre-existing failures (stale CLI test modules: batch, citations, clipboard,
   audio/image commands; scripts postgres tests). `tests/old/`, `tests/regression/`,
   `tests/stream/`, `tests/chat/test_chat.py` fail at import (`conduit.parser`,
   `Chain`, `factory_boy` missing). `tests/test_verbose.py` is a live-query script
   that kills collection without API keys. The healthy core is real
   (`tests/unit`, `tests/storage`, `tests/strategies`, most of `tests/cli`) but the
   signal-to-noise ratio is falling [FACT, measured 2026-10-19].
5. **Audio modality plumbing is a lie** [DEBT]. `modalities/audio.py` passes a flat
   dict of params that neither the OpenAI nor Google client reads (both look for
   `client_params["audio_params"]` objects); caller-supplied voice/format/speed are
   silently ignored in favor of defaults [FACT, discovered 2026-10-19].
6. **`deepseek` alias dangling** [DEBT]. Resolves to `deepseek-chat`, absent from
   models.json; silently routes to the Ollama fallback [FACT].
7. **Registry sync is host-dependent** [DEBT]. `ModelStore.update()` deletes any
   ModelSpec not visible from the *running host's* ollama cache — running it from a
   dev box sweeps remote hosts' model specs (recovered manually 2026-10-19).
8. **Stale artifacts** [DEBT]. `pyproject.toml` hatch include references
   `src/twig/**` (old package name); `core/conduit/old_conduit_tool.py`;
   `strategies/summarize/summarizers/future/` duplicates live summarizers;
   README quick-start uses `gpt-4o` (removed from registry 2026-10-19); PROGRESS.md
   handoff log last touched 2026-06-08 and is siphon-heavy.
9. **Heavy dependency list** [DEBT-observation]. `markitdown[all]`, `playwright`,
   `curl-cffi`, `pyarrow`, both `google` and `google-genai`, `pydub`/`soundfile`/
   `pillow` — media/file processing weight inside a library whose core is DTO
   routing. Suggests ingestion features that may belong in a sibling package.
10. **Docs-in-code drift** [DEBT]. Docstrings across modalities/models still cite
    gpt-4o-era slugs (partially cleaned 2026-10-19); `PROGRESS.md`/`CLAUDE.md`
    capture practices (Cronicle lifecycle rules, deploy protocol) that live nowhere
    else — a redesign conversation must not lose them.

## 13. Fitness baselines

Measured 2026-10-19. A redesign should beat or consciously trade these:

- Size: 206 py files, 23,447 LOC; largest layers core 9.9k / apps 4.7k / strategies 2.3k.
- Surface: 5 public import modules (sync, async_, remote, batch, skills); 8 providers;
  33 aliases; 7 console entry points; 5 Postgres tables.
- Health: mocked suite 127 pass / 43 known-fail; live smoke (registry) 24/24 on
  2026-10-19 across text/image/TTS/transcription on all 3 hyperscalers.
- Latency shape (anecdotal, same-day smoke): text OK-in ~1–3s; TTS ~2.7s;
  transcription (19s audio) ~1.3s; image 12–18s.
- Migration cost: full hyperscaler registry migration = 12 files touched (11 for
  registry+clients, 1 for the pool-leak fix it surfaced), 0 call-site changes,
  ~40 minutes including live verification (§10 S8). This is the number to beat on
  "absorb provider churn".
- Runway debt: 43 failing tests + 5 import-broken test modules (§12.4) = the honest
  current cost of change-confidence.

## 14. Glossary

- **Conduit** — the library; also `ConduitSync` (the prompt-orchestration class; alias
  of `Conduit`).
- **Model / ModelSync / ModelAsync** — thin per-model execution object; the fast path.
- **ModelSpec** — Postgres row: capability booleans + LLM-researched description for
  one model slug.
- **ModelStore / ProviderStore** — façades over models.json/aliases.json and
  providers.jsonl respectively.
- **Engine** — conversation FSM (GENERATE/EXECUTE/TERMINATE/INCOMPLETE); "LLMs
  produce the next token; Conduit produces the next Message".
- **Odometer** — token-event persistence + `usage` CLI (spend visibility).
- **Headwater** — self-hosted model-serving service family (bywater, headwaterrouter,
  deepwater); executes remote queries and caches conduit at boot.
- **Siphon** — content ingestion/enrichment pipeline; production consumer of
  RoutingSummarizer + PRODUCTION_ROUTING.
- **Strategy** — reusable orchestration recipe (summarize/rag/document_edits);
  PRODUCTION_ROUTING is the tiered model/strategy matrix.
- **Skill / Tool / ToolRegistry** — capability units; skills render into system
  prompts, tools are function-calling targets.
- **Cronicle** — job scheduler for eval runs; lifecycle is maintainer-exclusive.
- **bywater / deepwater / headwaterrouter** — headwater instances on caruana/alphablue.
- **Ollama cache** — per-host model inventory in the state dir; injected into
  models.json["ollama"] at runtime; the reason registry sync is host-dependent (§12.7).
- **SDD** — spec-driven development workflow used for recent features (docs/specs,
  docs/plans).

## 15. Deep-dive index

- Public surfaces: `src/conduit/sync.py`, `async_.py`, `remote.py`, `batch.py`, `skills.py`
- Core loop: `core/model/model_base.py` → `middleware/middleware.py` → `core/clients/client_base.py`
- Registry: `core/model/models/{modelstore,modelspec,research_models,providerstore}.py`,
  `models.json`, `aliases.json`
- FSM: `core/engine/engine.py`, `core/conduit/conduit_base.py`, `domain/conversation/conversation.py`
- Storage: `storage/{db_manager,modelspec_repository}.py`, `storage/odometer/`, `storage/cache/`, `storage/repository/`
- Strategies: `strategies/summarize/summarizers/routing.py` (production tiers), `strategies/summarize/summarizers/`
- Evals: `evals/ARCHITECTURE.md` (authoritative), `evals/STRATEGY.md`, `jobs/`
- Ops: repo `CLAUDE.md` (deploy protocol, host map, Cronicle rules), `scripts/deploy.sh`
- History: `PROGRESS.md` (last: 2026-06-08), `git log --oneline` (perplexity Agent-API
  migration `d3d3b2e..a5aa3e1`; registry migration `72f7c33`)
- Session warfare stories worth reading: `storage/modelspec_repository.py` `_run`
  (pool-leak fix), `core/clients/openai/client.py` `_convert_request`
  (max_tokens→max_completion_tokens), `core/clients/google/client.py`
  `_generate_audio` (native TTS rewrite; compat endpoint 404s)

## Provenance

- LOC/file counts, test tallies, alias/registry counts, DB schema names: measured
  2026-10-19 on commit `72f7c33` + uncommitted aliases.json delta.
- Live API behaviors cited (gpt-image param rejection, gpt-6 max_tokens rejection,
  Gemini TTS compat-endpoint 404, gpt-transcribe behavior, model-list endpoint
  inventories): verified with real API calls 2026-10-19.
- Consumer behavior (headwater caching, siphon routing adoption): from repo docs
  (`CLAUDE.md`, routing.py comments, PROGRESS.md), not re-verified against those
  repos on 2026-10-19.
- This document intentionally excludes: dependency version pinning details, full
  per-file inventories, and any secret/config values.
