# Plan: perplexity-agent-api-migration

> **Goal:** Migrate conduit's Perplexity client from the defunct Sonar Chat Completions API to the Agent API (`POST https://api.perplexity.ai/v1/agent`), restoring `conduit query`, `conduit batch`, `--citations` (`-C`), `--domain` (`-d`), and structured responses on a 9-name preset model surface, and update the conduit skill doc to the fixed path.
> **Architecture:** Replace the two generation paths and client init in `src/conduit/core/clients/perplexity/client.py` with a direct `httpx.AsyncClient` POST to `/v1/agent`. Request bodies are built by a new Agent-API-shaped `PerplexityPayload` plus `PRESET_MAP` (9 names → 5 presets) and a text-only message adapter that emits typed input items, with system guidance hoisted to top-level `instructions`. Responses are parsed from the typed `output` array: the last assistant `message` item's `content[].text` is the answer; `search_results`/`web_search` items are flattened and deduped by URL into `message.metadata["citations"]` (exactly `{title, url, source, date}`). Structured output uses native `response_format: {"type": "json_schema", ...}` (no `strict`) with `model_validate` plus a loose-parse rescue. `models.json` grows to 9 Perplexity names; the skill doc is rewritten to remove workaround language.
> **Tech Stack:** Python 3.12, `httpx` (`AsyncClient`, `MockTransport` for tests), Pydantic v2, pytest (`asyncio_mode=auto`, addopts `-x --pdb`), uv workspace, ruff (line-length 88).

## Global Constraints

- **Repo:** `/home/fishhouses/Brian_Code/conduit-project`, git branch `main` (verified 2026-10-14; do NOT create branches). Commit after every task.
- **Environment:** uv workspace; venv at `.venv/`. The `conduit` uv tool is installed **editable** from this repo — code changes are live immediately; no reinstall task exists. `httpx` is already present in the venv transitively; it becomes a direct dependency in Task 4.
- **Commands:** every command in this plan runs from the repo root: `cd /home/fishhouses/Brian_Code/conduit-project && ...`.
- **Test command pattern:** `uv run pytest tests/test_clients.py -k "<pattern>"`. pytest addopts are `-v -s --tb=short --no-header --showlocals --pdb -x`. A failing test drops into pdb; in a non-interactive shell pdb exits on EOF and pytest still prints the `FAILED` summary (verified 2026-10-14) — so red steps do NOT hang. **Always scope with `-k`** (or node ids): the unscoped file contains other providers' live tests that fail without API keys and are out of scope for this project.
- **Ruff:** `uv run ruff check <files>`; line-length 88, `target-version py312`. Do not fix pre-existing lint in files outside your task's edits.
- **Pydantic v2 only:** `model_json_schema()`, `model_validate()`, plain default fields. No `Field(const=True)`, no v1 `schema()`/`parse_obj()`.
- **No live API calls during tasks.** Live tests are `skipif` on `PERPLEXITY_API_KEY` and run only in Task 11. Never source `~/.secrets` in this plan.
- **Invariant metadata shape:** `message.metadata["citations"]` entries have exactly the keys `{title, url, source, date}` (missing/None values → `""`); `message.metadata["provider"] == "perplexity"`; `message.content` stays plain text (str).
- **`model_slug`** is the **requested** model name (`fast`, `sonar`, ...) — never the API's underlying model (presets are dynamic).
- **Out of scope / do NOT modify:** `handle_citations` in `src/conduit/apps/cli/handlers/base_handlers.py`, domain types (`GenerationRequest`, `GenerationResult`, `AssistantMessage`, `ResponseMetadata`), `research_models.py`, `PerplexityClient.tokenize()`, other provider clients, `src/conduit/core/clients/perplexity/adapter.py` (unused duplicate of the old adapter).
- **Intermediate-state note:** after Tasks 3–5 the Perplexity `query()` path is mid-migration (broken for real calls). This is intentional and safe: the old path was already dead (403 on every call), and each task's own scoped tests pass. The query path is fully functional after Task 6.
- **skills-project:** `/home/fishhouses/Brian_Code/skills-project` is its own git repo (branch `main`, verified). It has unrelated uncommitted changes (`morgan/SKILL.md`, `postgres/SKILL.md`, `sdd/SKILL.md`) — **stage only `conduit/SKILL.md`** in Task 10.

### Task 1: Test fixtures + Perplexity test-section scaffolding

**Files:**
- Create: `tests/fixtures/perplexity_agent_text.json`
- Create: `tests/fixtures/perplexity_agent_json_schema.json`
- Create: `tests/fixtures/perplexity_agent_error_400.json`
- Modify: `tests/test_clients.py:20-23` (imports) and `tests/test_clients.py:854-1052` (replace the entire dead Perplexity section — old fixtures `perplexity_text_request`/`perplexity_stream_request`/`perplexity_structured_request` and the 8 live tests `test_perplexity_text_generation` … `test_perplexity_metadata_structure`, all of which call the dead Sonar endpoints)
- Test: `tests/test_clients.py`

**Interfaces:**
- Consumes: nothing (first task).
- Produces (all in `tests/test_clients.py`, used by later tasks):
  - `PPLX_FIXTURES_DIR: Path`, `load_pplx_fixture(name: str) -> dict`
  - `pplx_env` pytest fixture (sets `PERPLEXITY_API_KEY=test-key`)
  - `make_pplx_request(model="fast", messages=None, client_params=None, response_model=None, output_type="text", stream=False, system=None, temperature=None, max_tokens=None) -> GenerationRequest`
  - `make_mock_client(fixture: dict, status: int = 200) -> tuple[PerplexityClient, dict]`
  - `Mountain(name: str, elevation_m: int)`, `MountainList(mountains: list[Mountain])` Pydantic models
  - end-of-section anchor line `# --- end of Perplexity section ---` (later tasks insert tests immediately above it)

- [x] Step 1: Write the failing test

The failing test is `test_perplexity_fixtures_load`, part of the new section that replaces the dead one. Replace the old Perplexity section (and add imports) with this exact script:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && .venv/bin/python - <<'PYEOF'
from pathlib import Path

p = Path("tests/test_clients.py")
src = p.read_text()

# 1) Add json + httpx imports (anchor is unique in the file)
old_imports = "from pydantic import BaseModel\nimport pytest\nimport base64\nfrom pathlib import Path"
new_imports = (
    "from pydantic import BaseModel\n"
    "import json\n"
    "import httpx\n"
    "import pytest\n"
    "import base64\n"
    "from pathlib import Path"
)
assert old_imports in src, "import anchor not found"
src = src.replace(old_imports, new_imports)

# 1b) Add AssistantMessage to the message imports (Task 3 tests construct
# AssistantMessage directly; it is NOT imported today)
old_msg_imports = (
    "from conduit.domain.message.message import (\n"
    "    UserMessage,\n"
    "    SystemMessage,\n"
    "    TextContent,\n"
    "    AudioContent,\n"
    "    ImageContent,\n"
    ")"
)
new_msg_imports = (
    "from conduit.domain.message.message import (\n"
    "    UserMessage,\n"
    "    SystemMessage,\n"
    "    TextContent,\n"
    "    AudioContent,\n"
    "    ImageContent,\n"
    "    AssistantMessage,\n"
    ")"
)
assert old_msg_imports in src, "message import anchor not found"
src = src.replace(old_msg_imports, new_msg_imports)

# 2) Replace the Perplexity section (dead fixtures + live tests)
start_marker = "####################\n# Perplexity Fixtures\n####################"
end_marker = "####################\n# Anthropic Fixtures\n####################"
start = src.index(start_marker)
end = src.index(end_marker)

new_section = '''####################
# Perplexity Fixtures
####################

PPLX_FIXTURES_DIR = Path(__file__).parent / "fixtures"


def load_pplx_fixture(name: str) -> dict:
    """Load a Perplexity Agent API response fixture from tests/fixtures/."""
    with open(PPLX_FIXTURES_DIR / name) as f:
        return json.load(f)


@pytest.fixture
def pplx_env(monkeypatch):
    """Dummy Perplexity API key so PerplexityClient() can be constructed."""
    monkeypatch.setenv("PERPLEXITY_API_KEY", "test-key")


def make_pplx_request(
    model: str = "fast",
    messages: list | None = None,
    client_params: dict | None = None,
    response_model=None,
    output_type: str = "text",
    stream: bool = False,
    system: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> GenerationRequest:
    """Build a GenerationRequest for Perplexity unit tests."""
    if messages is None:
        messages = [UserMessage(content="What is the capital of France?")]
    params = GenerationParams(
        model=model,
        output_type=output_type,
        client_params=client_params,
        response_model=response_model,
        stream=stream,
        system=system,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    options = ConduitOptions(project_name="test", verbosity=Verbosity.PROGRESS)
    return GenerationRequest(params=params, messages=messages, options=options)


def make_mock_client(
    fixture: dict, status: int = 200
) -> tuple[PerplexityClient, dict]:
    """
    PerplexityClient wired to an in-memory httpx transport that returns
    `fixture`. Captured request details land in the returned dict.
    """
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request"] = request
        return httpx.Response(status, json=fixture)

    client = PerplexityClient()
    client._client = httpx.AsyncClient(
        base_url="https://api.perplexity.ai",
        headers={"Authorization": "Bearer test-key"},
        transport=httpx.MockTransport(handler),
    )
    return client, captured


class Mountain(BaseModel):
    """Nested-model fixture schema (exercises $defs in json_schema output)."""

    name: str
    elevation_m: int


class MountainList(BaseModel):
    mountains: list[Mountain]


def test_perplexity_fixtures_load():
    """The three Agent API fixtures load and have the expected shapes."""
    text = load_pplx_fixture("perplexity_agent_text.json")
    assert text["status"] == "completed"
    assert text["output"][0]["type"] == "search_results"
    assert text["output"][1]["type"] == "message"
    assert text["output"][1]["content"][0]["type"] == "output_text"
    assert "output_text" not in text  # no top-level convenience field

    structured = load_pplx_fixture("perplexity_agent_json_schema.json")
    assert structured["status"] == "completed"
    msg_text = structured["output"][1]["content"][0]["text"]
    assert json.loads(msg_text)["mountains"][0]["name"] == "Mount Elbrus"

    error = load_pplx_fixture("perplexity_agent_error_400.json")
    assert error["error"]["message"]


# --- end of Perplexity section ---
'''

src = src[:start] + new_section + "\n\n" + src[end:]
p.write_text(src)
print("Perplexity section replaced; imports updated")
PYEOF
```

Expected output: `Perplexity section replaced; imports updated`

- [x] Step 2: Run test to verify it fails

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_fixtures"`
Expected: FAIL — `test_perplexity_fixtures_load` errors with `FileNotFoundError: ... tests/fixtures/perplexity_agent_text.json` (fixtures do not exist yet).

- [x] Step 3: Write the fixture files

Copy the two verified live probes (the `.sdd` copies are byte-identical to the `/tmp/opencode` probes, verified 2026-10-14) and author the 400-error fixture:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && mkdir -p tests/fixtures && cp .sdd/perplexity-agent-api-migration/fixtures/perplexity_agent_text.json tests/fixtures/perplexity_agent_text.json && cp .sdd/perplexity-agent-api-migration/fixtures/perplexity_agent_json_schema.json tests/fixtures/perplexity_agent_json_schema.json
```

Create `tests/fixtures/perplexity_agent_error_400.json` with exactly this content:

```json
{
  "error": {
    "code": "unknown_preset",
    "message": "Unknown preset: 'ultra'. Valid presets: fast, low, medium, high, xhigh.",
    "type": "invalid_request_error"
  }
}
```

Fixture ground truth (for later assertions): `perplexity_agent_text.json` — `status: "completed"`, `output[0]` is `search_results` with 10 results (first: `title "France | History, Maps, Flag, Population, Cities, Capital, & ..."`, `url "https://www.britannica.com/place/France"`, `date "2026-06-10"`, `source "web"`; result index 2 has `date: null`), `output[1]` is the assistant `message` whose `content[0]` is `{"type": "output_text", "text": "Paris is the capital of France.[1]"}`; `usage.input_tokens == 3015`, `usage.output_tokens == 13`. `perplexity_agent_json_schema.json` — message text is `'{"mountains":[{"elevation_m":5642,"name":"Mount Elbrus"},{"elevation_m":5205,"name":"Dykh-Tau"}]}'`; `usage.input_tokens == 5054`, `usage.output_tokens == 43`; first citation url `https://visiteurope.com/experiences/tallest-peaks-europe`.

- [x] Step 4: Run test to verify it passes

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_fixtures"`
Expected: PASS — `1 passed`

- [x] Step 5: Commit

```bash
cd /home/fishhouses/Brian_Code/conduit-project
git add tests/fixtures/perplexity_agent_text.json tests/fixtures/perplexity_agent_json_schema.json tests/fixtures/perplexity_agent_error_400.json tests/test_clients.py
git commit -m "test(perplexity): add Agent API fixtures; replace dead Sonar live tests with unit scaffolding"
```

### Task 2: `PerplexityPayload` — Agent-API-shaped request body model

**Files:**
- Modify: `src/conduit/core/clients/perplexity/payload.py:1-9` (replace entire file)
- Test: `tests/test_clients.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `PerplexityPayload` (Pydantic v2 `BaseModel`) with fields `preset: str`, `input: str | list[dict[str, Any]]`, `instructions: str | None = None`, `temperature: float | None = None`, `top_p: float | None = None`, `max_output_tokens: int | None = None`, `tools: list[dict[str, Any]] | None = None`, `response_format: dict[str, Any] | None = None`. Used by Task 3 (`_convert_request`) and Task 5 (`_post_agent`).

- [x] Step 1: Write the failing test

Insert above the anchor line `# --- end of Perplexity section ---` in `tests/test_clients.py`. Also add this import to the top import block (immediately after the existing line `from conduit.core.clients.perplexity.client import PerplexityClient`):

```python
from conduit.core.clients.perplexity.payload import PerplexityPayload
```

Test code to insert:

```python
def test_perplexity_payload_full_body():
    """PerplexityPayload carries the Agent API request body fields."""
    payload = PerplexityPayload(
        preset="fast",
        input="What is the capital of France?",
        instructions="You are terse.",
        temperature=0.3,
        top_p=0.9,
        max_output_tokens=500,
        tools=[
            {
                "type": "web_search",
                "filters": {"search_domain_filter": ["example.com"]},
            }
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "X", "schema": {}},
        },
    )
    body = payload.model_dump(exclude_none=True)
    assert body["preset"] == "fast"
    assert body["input"] == "What is the capital of France?"
    assert body["instructions"] == "You are terse."
    assert body["temperature"] == 0.3
    assert body["top_p"] == 0.9
    assert body["max_output_tokens"] == 500
    assert "max_tokens" not in body
    assert body["tools"][0]["type"] == "web_search"
    assert body["tools"][0]["filters"]["search_domain_filter"] == ["example.com"]
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["name"] == "X"


def test_perplexity_payload_minimal_body():
    """Only preset and input are required; everything else is optional."""
    payload = PerplexityPayload(preset="low", input="hi")
    body = payload.model_dump(exclude_none=True)
    assert body == {"preset": "low", "input": "hi"}
```

- [x] Step 2: Run test to verify it fails

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_payload"`
Expected: FAIL — both tests fail with `pydantic_core.ValidationError: 2 validation errors for PerplexityPayload / model: Field required / messages: Field required` (the current `PerplexityPayload(OpenAIPayload)` requires `model`/`messages`; it has `extra="allow"`, so the new-style `preset`/`input` fields are silently accepted as extra attributes rather than rejected).

- [x] Step 3: Write the minimal implementation

Replace the entire file `src/conduit/core/clients/perplexity/payload.py` with:

```python
from pydantic import BaseModel
from typing import Any


class PerplexityPayload(BaseModel):
    """
    Request body for the Perplexity Agent API (POST /v1/agent).

    Presets are dynamic: the underlying model is Perplexity-managed and can
    change at any time, so `preset` selects a tier, not a model. `input` is a
    plain string for a single user message, or a list of
    {"type": "message", "role": ..., "content": ...} items for history.
    """

    preset: str
    input: str | list[dict[str, Any]]
    instructions: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_output_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    response_format: dict[str, Any] | None = None
```

Note: `payload_base.py` imports `PerplexityPayload` by name only (type union) — no change needed there.

- [x] Step 4: Run test to verify it passes

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_payload or perplexity_fixtures"`
Expected: PASS — `3 passed`

- [x] Step 5: Commit

```bash
cd /home/fishhouses/Brian_Code/conduit-project
git add src/conduit/core/clients/perplexity/payload.py tests/test_clients.py
git commit -m "feat(perplexity): Agent-API-shaped PerplexityPayload (preset/input/instructions/tools)"
```

### Task 3: Message adapter, `PRESET_MAP`, and `_convert_request` (request-body assembly)

**Files:**
- Modify: `src/conduit/core/clients/perplexity/message_adapter.py:1-7` (replace entire file)
- Modify: `src/conduit/core/clients/perplexity/client.py:1-5` (docstring), `client.py:11-12` and `client.py:16` (imports), `client.py:25-32` (add `PRESET_MAP` before the class), `client.py:63-69` (`_convert_message`), `client.py:71-107` (`_convert_request`)
- Test: `tests/test_clients.py`

**Interfaces:**
- Consumes: `PerplexityPayload` (Task 2).
- Produces:
  - `PRESET_MAP: dict[str, str]` in `client.py` — `{"fast": "fast", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "sonar": "fast", "sonar-pro": "fast", "sonar-reasoning": "low", "sonar-deep-research": "high"}`
  - `message_text(message: Message) -> str` (raises `ValueError` on non-text content blocks)
  - `convert_message_to_perplexity(message: Message) -> dict[str, Any]` — returns `{"type": "message", "role": <role str>, "content": <text>}`; raises `ValueError` for system messages
  - `PerplexityClient._convert_request(request: GenerationRequest) -> PerplexityPayload` — raises `NotImplementedError` when `request.params.stream` is true, `ValueError` for unknown model names, `ValueError` for unknown `client_params` keys, `ValueError` when no user/assistant messages remain, `ValueError` when `output_type == "structured_response"` and `response_model is None`

- [x] Step 1: Write the failing tests

Add this import to the top import block of `tests/test_clients.py` (immediately after the `PerplexityPayload` import added in Task 2):

```python
from conduit.core.clients.perplexity.client import PRESET_MAP
from conduit.core.clients.perplexity.message_adapter import (
    convert_message_to_perplexity,
    message_text,
)
```

Insert above the anchor line `# --- end of Perplexity section ---`:

```python
def test_perplexity_preset_map_all_nine():
    """All 9 model names map to the 5 Agent API presets (AC3, AC9)."""
    assert PRESET_MAP == {
        "fast": "fast",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "sonar": "fast",
        "sonar-pro": "fast",
        "sonar-reasoning": "low",
        "sonar-deep-research": "high",
    }


def test_perplexity_preset_map_unknown_model(pplx_env):
    """A name outside the 9 is rejected with a clear ValueError."""
    client = PerplexityClient()
    request = make_pplx_request(model="llama-3.1-sonar-small-128k-online")
    with pytest.raises(ValueError, match="Unknown Perplexity model"):
        client._convert_request(request)


def test_perplexity_body_single_user_string(pplx_env):
    """Single plain user message, no system -> input is a plain string."""
    client = PerplexityClient()
    payload = client._convert_request(make_pplx_request(model="fast"))
    body = payload.model_dump(exclude_none=True)
    assert body == {
        "preset": "fast",
        "input": "What is the capital of France?",
    }


def test_perplexity_body_params_system_instructions(pplx_env):
    """params.system -> top-level instructions; input becomes an item array."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(model="fast", system="You are a helpful assistant.")
    )
    body = payload.model_dump(exclude_none=True)
    assert body == {
        "preset": "fast",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": "What is the capital of France?",
            }
        ],
        "instructions": "You are a helpful assistant.",
    }


def test_perplexity_body_history_system_message(pplx_env):
    """A SystemMessage in the history also maps to instructions."""
    client = PerplexityClient()
    request = make_pplx_request(
        model="fast",
        messages=[
            SystemMessage(content="You are terse."),
            UserMessage(content="What is the capital of France?"),
        ],
    )
    payload = client._convert_request(request)
    body = payload.model_dump(exclude_none=True)
    assert body["instructions"] == "You are terse."
    assert body["input"] == [
        {"type": "message", "role": "user", "content": "What is the capital of France?"}
    ]
    assert body["preset"] == "fast"


def test_perplexity_body_system_and_history_combined(pplx_env):
    """params.system wins; history system messages append after it."""
    client = PerplexityClient()
    request = make_pplx_request(
        model="fast",
        system="A",
        messages=[
            SystemMessage(content="B"),
            UserMessage(content="What is the capital of France?"),
        ],
    )
    payload = client._convert_request(request)
    assert payload.instructions == "A\nB"


def test_perplexity_body_history_items(pplx_env):
    """Multi-turn history -> input array of typed message items."""
    client = PerplexityClient()
    request = make_pplx_request(
        model="fast",
        messages=[
            UserMessage(content="Hi"),
            AssistantMessage(content="Hello!"),
            UserMessage(content="What is 2+2?"),
        ],
    )
    payload = client._convert_request(request)
    assert payload.instructions is None
    assert payload.input == [
        {"type": "message", "role": "user", "content": "Hi"},
        {"type": "message", "role": "assistant", "content": "Hello!"},
        {"type": "message", "role": "user", "content": "What is 2+2?"},
    ]


def test_perplexity_body_only_system_raises(pplx_env):
    """A request with only system messages has nothing to send."""
    client = PerplexityClient()
    request = make_pplx_request(
        model="fast", messages=[SystemMessage(content="only system")]
    )
    with pytest.raises(ValueError, match="no user or assistant messages"):
        client._convert_request(request)


def test_perplexity_body_domain_filter(pplx_env):
    """search_domain_filter -> web_search tool entry (AC5)."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(
            model="fast",
            client_params={"search_domain_filter": ["example.com"]},
        )
    )
    assert payload.tools == [
        {"type": "web_search", "filters": {"search_domain_filter": ["example.com"]}}
    ]


def test_perplexity_body_recency_filter(pplx_env):
    """search_recency_filter -> web_search tool entry."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(
            model="fast", client_params={"search_recency_filter": "month"}
        )
    )
    assert payload.tools == [
        {"type": "web_search", "filters": {"search_recency_filter": "month"}}
    ]


def test_perplexity_body_domain_and_recency(pplx_env):
    """Both filters merge into one web_search tool entry."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(
            model="fast",
            client_params={
                "search_domain_filter": ["a.com"],
                "search_recency_filter": "week",
            },
        )
    )
    assert payload.tools == [
        {
            "type": "web_search",
            "filters": {
                "search_domain_filter": ["a.com"],
                "search_recency_filter": "week",
            },
        }
    ]


def test_perplexity_body_return_citations_ignored(pplx_env):
    """return_citations is accepted but ignored; search always returns."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(model="fast", client_params={"return_citations": True})
    )
    body = payload.model_dump(exclude_none=True)
    assert "return_citations" not in body
    assert "tools" not in body


def test_perplexity_body_invalid_client_param(pplx_env):
    """Unknown client_params keys are still rejected."""
    client = PerplexityClient()
    request = make_pplx_request(model="fast", client_params={"bogus": 1})
    with pytest.raises(ValueError, match="Invalid client_param 'bogus'"):
        client._convert_request(request)


def test_perplexity_body_max_output_tokens_rename(pplx_env):
    """DTO max_tokens -> API max_output_tokens (AC: rename)."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(model="fast", temperature=0.3, top_p=0.9, max_tokens=500)
    )
    body = payload.model_dump(exclude_none=True)
    assert body["max_output_tokens"] == 500
    assert "max_tokens" not in body
    assert body["temperature"] == 0.3
    assert body["top_p"] == 0.9


def test_perplexity_body_structured_response_format(pplx_env):
    """structured_response -> json_schema response_format from response_model."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(
            model="fast",
            response_model=Frog,
            output_type="structured_response",
        )
    )
    rf = payload.response_format
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "Frog"
    assert rf["json_schema"]["schema"] == Frog.model_json_schema()
    assert "strict" not in rf["json_schema"]


def test_perplexity_body_structured_nested_no_strict(pplx_env):
    """Nested models emit $defs; strict is omitted (strict would reject them)."""
    client = PerplexityClient()
    payload = client._convert_request(
        make_pplx_request(
            model="fast",
            response_model=MountainList,
            output_type="structured_response",
        )
    )
    schema = payload.response_format["json_schema"]["schema"]
    assert "$defs" in schema
    assert "strict" not in payload.response_format["json_schema"]


def test_perplexity_stream_not_implemented(pplx_env):
    """stream=True -> NotImplementedError with a clear message."""
    client = PerplexityClient()
    with pytest.raises(NotImplementedError, match="Streaming is not supported"):
        client._convert_request(make_pplx_request(model="fast", stream=True))


def test_perplexity_adapter_text_item():
    """User/assistant messages become typed Agent API input items."""
    item = convert_message_to_perplexity(UserMessage(content="Hi"))
    assert item == {"type": "message", "role": "user", "content": "Hi"}
    item = convert_message_to_perplexity(AssistantMessage(content="Hello!"))
    assert item == {"type": "message", "role": "assistant", "content": "Hello!"}


def test_perplexity_adapter_text_content_blocks():
    """TextContent blocks are joined; plain strings pass through."""
    msg = UserMessage(
        content=[TextContent(text="part one"), TextContent(text="part two")]
    )
    assert message_text(msg) == "part one\npart two"
    assert message_text(UserMessage(content="plain")) == "plain"


def test_perplexity_adapter_system_rejected():
    """System messages map to instructions, not input items."""
    with pytest.raises(ValueError, match="instructions"):
        convert_message_to_perplexity(SystemMessage(content="sys"))


def test_perplexity_adapter_non_text_rejected():
    """Image/audio content blocks raise (Agent API input is text-only)."""
    msg = UserMessage(
        content=[
            TextContent(text="look"),
            ImageContent(url="https://example.com/cat.png"),
        ]
    )
    with pytest.raises(ValueError, match="text-only"):
        convert_message_to_perplexity(msg)
```

Note: `SystemMessage`, `TextContent`, `ImageContent`, `UserMessage` are imported at the top of `tests/test_clients.py`; `AssistantMessage` is added by Task 1's script (step 1b). `Frog` and `MountainList` are defined in the same file (`Frog` at module top, `MountainList` in Task 1's section).

- [x] Step 2: Run test to verify it fails

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_preset or perplexity_body or perplexity_stream or perplexity_adapter"`
Expected: FAIL — collection error: `ImportError: cannot import name 'PRESET_MAP'` from 'conduit.core.clients.perplexity.client'` (the whole module fails to collect until the implementation lands).

- [x] Step 3: Write the minimal implementation

Edit `src/conduit/core/clients/perplexity/message_adapter.py` — replace the entire file with:

```python
from conduit.domain.message.message import Message, TextContent
from conduit.domain.message.role import Role
from typing import Any


def message_text(message: Message) -> str:
    """
    Extract the plain text payload from a Message.
    Raises ValueError on non-text content blocks: the Perplexity Agent API
    input items are text-only.
    """
    content = message.content
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, TextContent):
                parts.append(item.text)
            else:
                raise ValueError(
                    "Perplexity Agent API input is text-only; "
                    f"cannot send {type(item).__name__} in a "
                    f"{message.role.value} message."
                )
        return "\n".join(parts)
    return str(content)


def convert_message_to_perplexity(message: Message) -> dict[str, Any]:
    """
    Convert an internal Message DTO into an Agent API input item:
    {"type": "message", "role": ..., "content": <text>}.
    System messages map to the top-level `instructions` field instead;
    passing one here raises ValueError.
    """
    if message.role == Role.SYSTEM:
        raise ValueError(
            "System messages map to the Agent API `instructions` field, "
            "not to input items."
        )
    return {
        "type": "message",
        "role": message.role.value,
        "content": message_text(message),
    }
```

Edit `src/conduit/core/clients/perplexity/client.py` — five exact replacements:

**Edit A** — module docstring (lines 1-5): replace

```python
"""
For Perplexity models.
NOTE: these use standard OpenAI SDK, the only difference in processing is that the response object has an extra 'citations' field.
We treat citations as metadata attached to the message, ensuring the 'content' remains standard text.
"""
```

with:

```python
"""
For Perplexity models.
Uses the Perplexity Agent API (POST /v1/agent) over plain httpx.
The response `output` array carries typed items: a `message` item (the
answer) and `search_results` items (citations). Citations are attached as
message metadata so `content` stays standard text.
"""
```

**Edit B** — adapter import (lines 11-13): replace

```python
from conduit.core.clients.perplexity.message_adapter import (
    convert_message_to_perplexity,
)
```

with:

```python
from conduit.core.clients.perplexity.message_adapter import (
    convert_message_to_perplexity,
    message_text,
)
```

**Edit C** — add `Role` import (line 16): replace

```python
from conduit.domain.message.message import AssistantMessage
from openai import AsyncOpenAI, AsyncStream
```

with:

```python
from conduit.domain.message.message import AssistantMessage
from conduit.domain.message.role import Role
from openai import AsyncOpenAI, AsyncStream
```

(The `openai`/`instructor` imports stay until Task 4 swaps the init.)

**Edit D** — add `PRESET_MAP` before the class: replace

```python
if TYPE_CHECKING:
    from collections.abc import Sequence
    from conduit.domain.result.result import GenerationResult
    from conduit.domain.request.request import GenerationRequest
    from conduit.domain.message.message import Message


class PerplexityClient(Client):
```

with:

```python
if TYPE_CHECKING:
    from collections.abc import Sequence
    from conduit.domain.result.result import GenerationResult
    from conduit.domain.request.request import GenerationRequest
    from conduit.domain.message.message import Message


# 9 model names -> the 5 Agent API presets. The 5 preset names are
# first-class models; the 4 sonar* names are backward-compat tier aliases.
# Presets are dynamic: the underlying model is Perplexity-managed and may
# change at any time, so aliases select a tier, not a model.
PRESET_MAP: dict[str, str] = {
    "fast": "fast",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "sonar": "fast",
    "sonar-pro": "fast",
    "sonar-reasoning": "low",
    "sonar-deep-research": "high",
}


class PerplexityClient(Client):
```

**Edit E** — replace `_convert_message` (lines 63-69) and `_convert_request` (lines 71-107). Replace this entire block:

```python
    @override
    def _convert_message(self, message: Message) -> dict[str, Any]:
        """
        Converts a single internal Message DTO into Perplexity's specific dictionary format.
        Since Perplexity uses OpenAI spec, we delegate to the Perplexity adapter (which uses OpenAI).
        """
        return convert_message_to_perplexity(message)

    @override
    def _convert_request(self, request: GenerationRequest) -> Payload:
        """
        Translates the internal generic Request DTO into the specific
        dictionary parameters required by Perplexity's SDK (OpenAI-compatible).

        Perplexity-specific parameters:
        - return_citations: Enable citation return
        - return_images: Enable image return
        - search_recency_filter: Time-based filtering
        """
        # load client_params
        client_params = request.params.client_params or {}
        allowed_params = {
            "return_citations",
            "search_recency_filter",
            "search_domain_filter",
        }
        for param in client_params.keys():
            if param not in allowed_params:
                raise ValueError(
                    f"Invalid client_param '{param}' for PerplexityClient. Allowed params: {allowed_params}"
                )
        # convert messages
        converted_messages = self._convert_messages(request.messages)
        # build payload
        perplexity_payload = PerplexityPayload(
            model=request.params.model,
            messages=converted_messages,
            temperature=request.params.temperature,
            top_p=request.params.top_p,
            max_tokens=request.params.max_tokens,
            stream=request.params.stream,
            # Perplexity-specific params
            **client_params,
        )
        return perplexity_payload
```

with:

```python
    @override
    def _convert_message(self, message: Message) -> dict[str, Any]:
        """
        Converts a single internal Message DTO into an Agent API input item.
        System messages are not valid input items (they map to `instructions`).
        """
        return convert_message_to_perplexity(message)

    @override
    def _convert_request(self, request: GenerationRequest) -> Payload:
        """
        Translates the internal generic Request DTO into the Agent API
        request body (preset, input, instructions, temperature, top_p,
        max_output_tokens, tools, response_format).
        """
        if request.params.stream:
            raise NotImplementedError(
                "Streaming is not supported by the Perplexity Agent API client."
            )

        model_name = request.params.model
        if model_name not in PRESET_MAP:
            raise ValueError(
                f"Unknown Perplexity model '{model_name}'. "
                f"Valid names: {sorted(PRESET_MAP)}"
            )
        preset = PRESET_MAP[model_name]

        client_params = request.params.client_params or {}
        allowed_params = {
            "return_citations",
            "search_recency_filter",
            "search_domain_filter",
        }
        for param in client_params.keys():
            if param not in allowed_params:
                raise ValueError(
                    f"Invalid client_param '{param}' for PerplexityClient. "
                    f"Allowed params: {sorted(allowed_params)}"
                )

        # System guidance -> top-level `instructions` (docs-recommended).
        # params.system wins; system messages in history append after it.
        instructions: str | None = request.params.system
        non_system_messages: list[Message] = []
        for message in request.messages:
            if message.role == Role.SYSTEM:
                text = message_text(message)
                instructions = (
                    text if instructions is None else f"{instructions}\n{text}"
                )
            else:
                non_system_messages.append(message)

        if not non_system_messages:
            raise ValueError(
                "Perplexity request has no user or assistant messages to send."
            )

        # Single plain user message with no instructions -> `input` as a
        # plain string. Anything else (history, instructions, complex
        # content) -> `input` as an array of message items.
        if (
            instructions is None
            and len(non_system_messages) == 1
            and isinstance(non_system_messages[0].content, str)
        ):
            input_value: str | list[dict[str, Any]] = non_system_messages[0].content
        else:
            input_value = [
                convert_message_to_perplexity(m) for m in non_system_messages
            ]

        # Search filters -> web_search tool entry (same param names as Sonar).
        # `return_citations` is accepted but ignored: the Agent API always
        # returns search results.
        tools: list[dict[str, Any]] | None = None
        filters: dict[str, Any] = {}
        if client_params.get("search_domain_filter"):
            filters["search_domain_filter"] = client_params["search_domain_filter"]
        if client_params.get("search_recency_filter"):
            filters["search_recency_filter"] = client_params["search_recency_filter"]
        if filters:
            tools = [{"type": "web_search", "filters": filters}]

        payload = PerplexityPayload(
            preset=preset,
            input=input_value,
            instructions=instructions,
            temperature=request.params.temperature,
            top_p=request.params.top_p,
            max_output_tokens=request.params.max_tokens,
            tools=tools,
        )

        if request.params.output_type == "structured_response":
            if request.params.response_model is None:
                raise ValueError(
                    "structured_response requires a response_model for Perplexity."
                )
            payload.response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.params.response_model.__name__,
                    # Deliberately no `strict`: Pydantic v2 emits $defs for
                    # nested models and strict mode rejects them. `strict`
                    # is optional in the Responses API.
                    "schema": request.params.response_model.model_json_schema(),
                },
            }

        return payload
```

- [x] Step 4: Run test to verify it passes

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_preset or perplexity_body or perplexity_stream or perplexity_adapter"`
Expected: PASS — `21 passed`

- [x] Step 5: Commit

```bash
cd /home/fishhouses/Brian_Code/conduit-project
git add src/conduit/core/clients/perplexity/message_adapter.py src/conduit/core/clients/perplexity/client.py tests/test_clients.py
git commit -m "feat(perplexity): PRESET_MAP (9 names), text-only message adapter, Agent API request body"
```

### Task 4: Client init — `httpx.AsyncClient` (Bearer auth, 600s timeout) + `httpx` direct dependency

**Files:**
- Modify: `src/conduit/core/clients/perplexity/client.py:17-23` (imports) and `client.py:38-54` (`__init__` + `_initialize_client`)
- Modify: `pyproject.toml:30-35` (add `httpx` to direct dependencies)
- Test: `tests/test_clients.py`

**Interfaces:**
- Consumes: `PerplexityClient` class (Tasks 1-3).
- Produces: `PerplexityClient._client: httpx.AsyncClient` with `base_url="https://api.perplexity.ai"`, header `Authorization: Bearer <key>`, `timeout=600.0`. `_raw_client` no longer exists after this task (the old generation paths referencing it are replaced in Tasks 5-6).

- [x] Step 1: Write the failing test

Insert above the anchor line `# --- end of Perplexity section ---`:

```python
def test_perplexity_client_init_httpx(pplx_env):
    """Client init builds an httpx.AsyncClient with Bearer auth + 600s timeout."""
    client = PerplexityClient()
    assert isinstance(client._client, httpx.AsyncClient)
    assert str(client._client.base_url) == "https://api.perplexity.ai"
    assert client._client.headers["authorization"] == "Bearer test-key"
    assert client._client.timeout.read == 600.0


def test_perplexity_missing_key_raises(monkeypatch):
    """Missing PERPLEXITY_API_KEY -> the existing ValueError."""
    monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
    with pytest.raises(
        ValueError, match="PERPLEXITY_API_KEY environment variable not set"
    ):
        PerplexityClient()
```

- [x] Step 2: Run test to verify it fails

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_client_init or perplexity_missing_key"`
Expected: FAIL — `test_perplexity_client_init_httpx` fails with `AssertionError` (`client._client` is an `Instructor` instance, not `httpx.AsyncClient`). `test_perplexity_missing_key_raises` passes (behavior unchanged).

- [x] Step 3: Write the minimal implementation

**Edit A** — `pyproject.toml`: in the `[project] dependencies` list, replace

```toml
    # Web/HTTP
    "headwater_api",
    "headwater_client",
    "siphon_api",
    "siphon_server",
```

with:

```toml
    # Web/HTTP
    "headwater_api",
    "headwater_client",
    "httpx",
    "siphon_api",
    "siphon_server",
```

**Edit B** — `client.py` imports: replace

```python
from conduit.domain.message.role import Role
from openai import AsyncOpenAI, AsyncStream
from typing import TYPE_CHECKING, override, Any
import instructor
from instructor import Instructor
import os
import time
import json
```

with:

```python
from conduit.domain.message.role import Role
from typing import TYPE_CHECKING, override, Any
import httpx
import json
import os
import time
```

**Edit C** — `client.py` `__init__` + `_initialize_client`: replace

```python
    def __init__(self):
        instructor_client, raw_client = self._initialize_client()
        self._client: Instructor = instructor_client
        self._raw_client: AsyncOpenAI = raw_client

    def _initialize_client(self) -> tuple[Instructor, AsyncOpenAI]:
        """
        Creates both raw and instructor-wrapped clients.
        Raw client for standard completions, Instructor for structured responses.
        Uses instructor.from_perplexity() for Perplexity-specific handling.
        """
        raw_client = AsyncOpenAI(
            api_key=self._get_api_key(),
            base_url="https://api.perplexity.ai",
        )
        instructor_client = instructor.from_perplexity(raw_client)
        return instructor_client, raw_client
```

with:

```python
    def __init__(self):
        self._client: httpx.AsyncClient = self._initialize_client()

    def _initialize_client(self) -> httpx.AsyncClient:
        """
        Plain httpx client for POST /v1/agent with Bearer auth.
        600s timeout: high/xhigh presets run long agentic loops.
        """
        return httpx.AsyncClient(
            base_url="https://api.perplexity.ai",
            headers={"Authorization": f"Bearer {self._get_api_key()}"},
            timeout=600.0,
        )
```

**Edit D** — sync the venv (httpx is already present, so this is a fast lockfile/audit step; the editable `conduit` uv tool picks up code changes without reinstall):

```bash
cd /home/fishhouses/Brian_Code/conduit-project && uv sync
```

Expected: uv resolves and finishes without installing new packages (httpx already satisfied).

- [x] Step 4: Run test to verify it passes

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_client_init or perplexity_missing_key"`
Expected: PASS — `2 passed`

- [x] Step 5: Commit

```bash
cd /home/fishhouses/Brian_Code/conduit-project
git add src/conduit/core/clients/perplexity/client.py pyproject.toml uv.lock tests/test_clients.py
git commit -m "feat(perplexity): httpx.AsyncClient init (Bearer auth, 600s timeout); httpx direct dep"
```

### Task 5: `_generate_text` — POST `/v1/agent`, answer/citations/usage/status parsing, transport errors

**Files:**
- Modify: `src/conduit/core/clients/perplexity/client.py:25-40` (add `CITATION_ITEM_TYPES` after `PRESET_MAP`) and `client.py:183-275` (replace the entire old `_generate_text` method)
- Test: `tests/test_clients.py`

**Interfaces:**
- Consumes: `self._client` (Task 4), `self._convert_request` (Task 3), fixtures + `make_mock_client` (Task 1).
- Produces:
  - `CITATION_ITEM_TYPES = ("search_results", "web_search")` (module constant in `client.py`)
  - `PerplexityClient._post_agent(payload: PerplexityPayload) -> dict[str, Any]` — raises `ValueError(f"Perplexity API error ({status_code}): {message}")` on non-2xx
  - `PerplexityClient._stop_reason(data: dict[str, Any]) -> StopReason` — static; raises `ValueError` on `status == "failed"`
  - `PerplexityClient._extract_answer(data: dict[str, Any]) -> str` — static; raises `ValueError` on missing message item or empty text
  - `PerplexityClient._extract_citations(data: dict[str, Any]) -> list[dict[str, str]]` — static; flatten + dedupe by URL; entries exactly `{title, url, source, date}`
  - working `_generate_text(request) -> GenerationResponse` (text path of `query()` is functional from this task)

- [x] Step 1: Write the failing tests

Add this import to the top import block of `tests/test_clients.py` (after the `message_adapter` import added in Task 3):

```python
from conduit.domain.result.response_metadata import StopReason
```

Insert above the anchor line `# --- end of Perplexity section ---`:

```python
@pytest.mark.asyncio
async def test_perplexity_text_generation(pplx_env):
    """Text path: POST /v1/agent, answer + citations + usage + stop reason."""
    client, captured = make_mock_client(
        load_pplx_fixture("perplexity_agent_text.json")
    )
    result = await client.query(make_pplx_request(model="fast"))

    # Request: POST /v1/agent with Bearer auth and the exact body
    assert captured["request"].url.path == "/v1/agent"
    assert captured["request"].headers["authorization"] == "Bearer test-key"
    sent = json.loads(captured["request"].content)
    assert sent == {"preset": "fast", "input": "What is the capital of France?"}

    # Answer = message item's content[].text (no top-level output_text field)
    assert isinstance(result, GenerationResponse)
    assert result.message.content == "Paris is the capital of France.[1]"
    assert result.message.metadata["provider"] == "perplexity"

    # Citations: 10 unique, exactly {title, url, source, date}
    citations = result.message.metadata["citations"]
    assert len(citations) == 10
    for citation in citations:
        assert set(citation.keys()) == {"title", "url", "source", "date"}
    assert citations[0] == {
        "title": "France | History, Maps, Flag, Population, Cities, Capital, & ...",
        "url": "https://www.britannica.com/place/France",
        "source": "web",
        "date": "2026-06-10",
    }
    assert citations[2]["date"] == ""  # fixture result index 2 has null date

    # Usage + metadata (model_slug = requested name, not the underlying model)
    # NOTE: ResponseMetadata has no total_tokens field (spec: domain types
    # unchanged) — do not assert on it.
    assert result.metadata.input_tokens == 3015
    assert result.metadata.output_tokens == 13
    assert result.metadata.model_slug == "fast"
    assert result.metadata.stop_reason == StopReason.STOP


@pytest.mark.asyncio
async def test_perplexity_alias_sonar_preset_and_slug(pplx_env):
    """sonar alias sends preset=fast and keeps model_slug=sonar (AC2 unit)."""
    client, captured = make_mock_client(
        load_pplx_fixture("perplexity_agent_text.json")
    )
    result = await client.query(make_pplx_request(model="sonar"))
    sent = json.loads(captured["request"].content)
    assert sent["preset"] == "fast"
    assert result.metadata.model_slug == "sonar"


@pytest.mark.asyncio
async def test_perplexity_citations_flatten_and_dedupe(pplx_env):
    """Multiple search items (incl. web_search type) flatten + dedupe by URL."""
    fixture = load_pplx_fixture("perplexity_agent_text.json")
    fixture["output"].insert(
        1,
        {
            "type": "web_search",
            "queries": ["second step"],
            "results": [
                {
                    "title": "Dup",
                    "url": "https://www.britannica.com/place/France",
                    "date": "2026-06-10",
                    "source": "web",
                },
                {
                    "title": "New",
                    "url": "https://new.example.com/paris",
                    "date": "2026-01-01",
                    "source": "web",
                },
            ],
        },
    )
    client, _ = make_mock_client(fixture)
    result = await client.query(make_pplx_request(model="fast"))
    citations = result.message.metadata["citations"]
    urls = [c["url"] for c in citations]
    assert len(urls) == len(set(urls)) == 11  # 10 + 1 new; dup dropped
    assert urls.count("https://www.britannica.com/place/France") == 1


@pytest.mark.asyncio
async def test_perplexity_4xx_error_includes_api_message(pplx_env):
    """400 body -> ValueError with the API's error.message (AC8)."""
    client, _ = make_mock_client(
        load_pplx_fixture("perplexity_agent_error_400.json"), status=400
    )
    with pytest.raises(
        ValueError, match=r"Perplexity API error \(400\): Unknown preset"
    ):
        await client.query(make_pplx_request(model="fast"))


@pytest.mark.asyncio
async def test_perplexity_status_failed_raises(pplx_env):
    """status=failed -> ValueError carrying the API error message."""
    fixture = load_pplx_fixture("perplexity_agent_text.json")
    fixture["status"] = "failed"
    fixture["error"] = {"code": "server_error", "message": "Internal error"}
    client, _ = make_mock_client(fixture)
    with pytest.raises(ValueError, match="Internal error"):
        await client.query(make_pplx_request(model="fast"))


@pytest.mark.asyncio
async def test_perplexity_incomplete_max_output_tokens_maps_to_length(pplx_env):
    """incomplete + max_output_tokens -> StopReason.LENGTH, partial answer kept."""
    fixture = load_pplx_fixture("perplexity_agent_text.json")
    fixture["status"] = "incomplete"
    fixture["incomplete_details"] = {"reason": "max_output_tokens"}
    client, _ = make_mock_client(fixture)
    result = await client.query(make_pplx_request(model="fast"))
    assert result.metadata.stop_reason == StopReason.LENGTH
    assert result.message.content == "Paris is the capital of France.[1]"


@pytest.mark.asyncio
async def test_perplexity_incomplete_other_reason_maps_to_error(pplx_env):
    """incomplete with any other reason -> StopReason.ERROR."""
    fixture = load_pplx_fixture("perplexity_agent_text.json")
    fixture["status"] = "incomplete"
    fixture["incomplete_details"] = {"reason": "content_filter"}
    client, _ = make_mock_client(fixture)
    result = await client.query(make_pplx_request(model="fast"))
    assert result.metadata.stop_reason == StopReason.ERROR


@pytest.mark.asyncio
async def test_perplexity_no_message_item_raises(pplx_env):
    """No assistant message item -> clear error (mirrors headwater EMPTY pattern)."""
    fixture = load_pplx_fixture("perplexity_agent_text.json")
    fixture["output"] = [i for i in fixture["output"] if i["type"] != "message"]
    client, _ = make_mock_client(fixture)
    with pytest.raises(ValueError, match="no assistant message"):
        await client.query(make_pplx_request(model="fast"))


@pytest.mark.asyncio
async def test_perplexity_empty_answer_raises(pplx_env):
    """Whitespace-only answer text -> clear error."""
    fixture = load_pplx_fixture("perplexity_agent_text.json")
    fixture["output"][1]["content"][0]["text"] = "   "
    client, _ = make_mock_client(fixture)
    with pytest.raises(ValueError, match="empty text"):
        await client.query(make_pplx_request(model="fast"))
```

- [x] Step 2: Run test to verify it fails

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_text or perplexity_alias or perplexity_citations or perplexity_4xx or perplexity_status_failed or perplexity_incomplete or perplexity_no_message or perplexity_empty_answer"`
Expected: FAIL — `test_perplexity_text_generation` fails with `AttributeError: 'PerplexityClient' object has no attribute '_raw_client'` (the old `_generate_text` still targets the removed OpenAI client).

- [x] Step 3: Write the minimal implementation

**Edit A** — add `CITATION_ITEM_TYPES` in `client.py`: immediately after the `PRESET_MAP` dict added in Task 3 (i.e. after the closing `}` of `PRESET_MAP` and before `class PerplexityClient(Client):`), insert:

```python
# Output item types that carry citation results. `search_results` is what
# the live API returns (verified 2026-10-14); `web_search` is accepted
# defensively because the docs prose mentions it.
CITATION_ITEM_TYPES = ("search_results", "web_search")
```

**Edit B** — replace the entire old `_generate_text` method (from the line `    async def _generate_text(self, request: GenerationRequest) -> GenerationResult:` through its final closing `        )`, i.e. everything just before `    async def _generate_structured_response(`) with:

```python
    async def _post_agent(self, payload: PerplexityPayload) -> dict[str, Any]:
        """
        POST the payload to /v1/agent and return the parsed JSON body.
        Non-2xx -> ValueError with the API's error.message and status code.
        """
        body = payload.model_dump(exclude_none=True)
        response = await self._client.post("/v1/agent", json=body)
        if response.status_code >= 400:
            try:
                error_body = response.json()
                message = (error_body.get("error") or {}).get("message", "")
            except (json.JSONDecodeError, AttributeError):
                message = response.text
            raise ValueError(
                f"Perplexity API error ({response.status_code}): {message}"
            )
        return response.json()

    @staticmethod
    def _stop_reason(data: dict[str, Any]) -> StopReason:
        """
        Map the Agent API's top-level `status` to a StopReason.
        "completed" -> STOP; "incomplete" -> LENGTH only when
        incomplete_details.reason == "max_output_tokens", else ERROR;
        "failed" raises with the API error.
        """
        status = data.get("status")
        if status == "completed":
            return StopReason.STOP
        if status == "incomplete":
            details = data.get("incomplete_details") or {}
            if details.get("reason") == "max_output_tokens":
                return StopReason.LENGTH
            return StopReason.ERROR
        if status == "failed":
            error = data.get("error") or {}
            message = (
                error.get("message") if isinstance(error, dict) else str(error)
            )
            raise ValueError(f"Perplexity API error (status=failed): {message}")
        return StopReason.ERROR

    @staticmethod
    def _extract_answer(data: dict[str, Any]) -> str:
        """
        Answer text = last assistant `message` item's content[].text where
        type == "output_text", joined. The raw JSON has no top-level
        output_text field (that is an SDK convenience).
        """
        message_items = [
            item
            for item in data.get("output", [])
            if item.get("type") == "message"
            and item.get("role") == "assistant"
        ]
        if not message_items:
            raise ValueError(
                "Perplexity Agent API returned no assistant message item "
                f"(status={data.get('status')!r}, error={data.get('error')!r})."
            )
        texts = [
            part.get("text", "")
            for part in message_items[-1].get("content", [])
            if part.get("type") == "output_text"
        ]
        text = "".join(texts)
        if not text.strip():
            raise ValueError(
                "Perplexity Agent API returned an assistant message "
                "with empty text."
            )
        return text

    @staticmethod
    def _extract_citations(data: dict[str, Any]) -> list[dict[str, str]]:
        """
        Flatten results[] from all search_results / web_search output items
        (multi-step presets may return several), dedupe by URL, normalize
        to exactly {title, url, source, date}.
        """
        citations: list[dict[str, str]] = []
        seen_urls: set[str] = set()
        for item in data.get("output", []):
            if item.get("type") not in CITATION_ITEM_TYPES:
                continue
            for result in item.get("results", []):
                url = result.get("url") or ""
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                citations.append(
                    {
                        "title": result.get("title") or "",
                        "url": url,
                        "source": result.get("source") or "",
                        "date": result.get("date") or "",
                    }
                )
        return citations

    async def _generate_text(self, request: GenerationRequest) -> GenerationResult:
        """
        Generate text via POST /v1/agent. Citations from search_results
        items go to message.metadata; content stays plain text.
        """
        payload = self._convert_request(request)
        start_time = time.time()
        data = await self._post_agent(payload)

        stop_reason = self._stop_reason(data)  # raises on "failed"
        answer = self._extract_answer(data)
        citations = self._extract_citations(data)

        usage = data.get("usage") or {}
        assistant_message = AssistantMessage(
            content=answer,
            metadata={"citations": citations, "provider": "perplexity"},
        )
        metadata = ResponseMetadata(
            duration=(time.time() - start_time) * 1000,
            model_slug=request.params.model,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            stop_reason=stop_reason,
        )
        return GenerationResponse(
            message=assistant_message,
            request=request,
            metadata=metadata,
        )
```

- [x] Step 4: Run test to verify it passes

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_text or perplexity_alias or perplexity_citations or perplexity_4xx or perplexity_status_failed or perplexity_incomplete or perplexity_no_message or perplexity_empty_answer"`
Expected: PASS — `9 passed`

- [x] Step 5: Commit

```bash
cd /home/fishhouses/Brian_Code/conduit-project
git add src/conduit/core/clients/perplexity/client.py tests/test_clients.py
git commit -m "feat(perplexity): _generate_text via POST /v1/agent with citation, usage, status parsing"
```

### Task 6: `_generate_structured_response` — native `json_schema`, `model_validate`, loose-parse rescue

**Files:**
- Modify: `src/conduit/core/clients/perplexity/client.py:17-23` (add pydantic import) and `client.py:277-368` (replace the entire old `_generate_structured_response` method — it is the last method in the file)
- Test: `tests/test_clients.py`

**Interfaces:**
- Consumes: `_post_agent`, `_stop_reason`, `_extract_answer`, `_extract_citations` (Task 5); `payload.response_format` from `_convert_request` (Task 3).
- Produces: `PerplexityClient._parse_structured(text: str, model_cls: type[BaseModel]) -> BaseModel` — static; raises `ValueError` containing the raw text when unresolvable. Working `_generate_structured_response(request) -> GenerationResponse` (from this task the full Perplexity client is functional).

- [x] Step 1: Write the failing tests

Insert above the anchor line `# --- end of Perplexity section ---`:

```python
@pytest.mark.asyncio
async def test_perplexity_structured_response(pplx_env):
    """Structured path: json_schema body, parsed model instance, citations kept."""
    client, captured = make_mock_client(
        load_pplx_fixture("perplexity_agent_json_schema.json")
    )
    request = make_pplx_request(
        model="fast",
        messages=[
            UserMessage(
                content="List the two tallest mountains in Europe by elevation."
            )
        ],
        response_model=MountainList,
        output_type="structured_response",
    )
    result = await client.query(request)

    # Request carried the native json_schema response_format (no strict)
    sent = json.loads(captured["request"].content)
    assert sent["response_format"]["type"] == "json_schema"
    assert sent["response_format"]["json_schema"]["name"] == "MountainList"
    assert "$defs" in sent["response_format"]["json_schema"]["schema"]
    assert "strict" not in sent["response_format"]["json_schema"]

    # Parsed into the Pydantic model (nested $defs schema round-trips)
    assert isinstance(result.message.parsed, MountainList)
    assert result.message.parsed.mountains[0].name == "Mount Elbrus"
    assert result.message.parsed.mountains[0].elevation_m == 5642
    assert result.message.parsed.mountains[1].name == "Dykh-Tau"
    assert result.message.parsed.mountains[1].elevation_m == 5205

    # Content holds the raw JSON text; citations metadata still attached
    assert isinstance(result.message.content, str)
    assert (
        json.loads(result.message.content)["mountains"][1]["name"] == "Dykh-Tau"
    )
    assert result.message.metadata["provider"] == "perplexity"
    assert result.message.metadata["citations"][0]["url"] == (
        "https://visiteurope.com/experiences/tallest-peaks-europe"
    )
    assert result.metadata.input_tokens == 5054
    assert result.metadata.output_tokens == 43
    assert result.metadata.model_slug == "fast"
    assert result.metadata.stop_reason == StopReason.STOP


@pytest.mark.asyncio
async def test_perplexity_structured_loose_parse_rescue(pplx_env):
    """Prose-wrapped JSON is rescued by first-{ to last-} extraction (AC7)."""
    fixture = load_pplx_fixture("perplexity_agent_json_schema.json")
    raw = fixture["output"][1]["content"][0]["text"]
    fixture["output"][1]["content"][0]["text"] = (
        f"Sure! Here are the two tallest mountains in Europe:\n{raw}\n"
        "Let me know if you need anything else."
    )
    client, _ = make_mock_client(fixture)
    request = make_pplx_request(
        model="fast",
        messages=[
            UserMessage(
                content="List the two tallest mountains in Europe by elevation."
            )
        ],
        response_model=MountainList,
        output_type="structured_response",
    )
    result = await client.query(request)
    assert isinstance(result.message.parsed, MountainList)
    assert result.message.parsed.mountains[0].name == "Mount Elbrus"


@pytest.mark.asyncio
async def test_perplexity_structured_unresolvable_raises_with_raw_text(pplx_env):
    """Unresolvable text -> ValueError containing the raw text (AC7)."""
    fixture = load_pplx_fixture("perplexity_agent_json_schema.json")
    fixture["output"][1]["content"][0]["text"] = "I cannot produce JSON for that."
    client, _ = make_mock_client(fixture)
    request = make_pplx_request(
        model="fast",
        messages=[
            UserMessage(
                content="List the two tallest mountains in Europe by elevation."
            )
        ],
        response_model=MountainList,
        output_type="structured_response",
    )
    with pytest.raises(ValueError, match="I cannot produce JSON for that"):
        await client.query(request)


def test_perplexity_structured_requires_response_model(pplx_env):
    """structured_response without a response_model -> ValueError pre-flight."""
    client, _ = make_mock_client(
        load_pplx_fixture("perplexity_agent_json_schema.json")
    )
    request = make_pplx_request(model="fast", output_type="structured_response")
    with pytest.raises(
        ValueError, match="structured_response requires a response_model"
    ):
        client._convert_request(request)
```

- [x] Step 2: Run test to verify it fails

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_structured"`
Expected: FAIL — `test_perplexity_structured_response` fails with `AttributeError: 'AsyncClient' object has no attribute 'chat'` (the old instructor-based path runs against the httpx client from Task 4).

- [x] Step 3: Write the minimal implementation

**Edit A** — `client.py` imports: replace

```python
from conduit.domain.message.role import Role
from typing import TYPE_CHECKING, override, Any
import httpx
```

with:

```python
from conduit.domain.message.role import Role
from pydantic import BaseModel, ValidationError
from typing import TYPE_CHECKING, override, Any
import httpx
```

**Edit B** — replace the entire old `_generate_structured_response` method (from `    async def _generate_structured_response(` to the end of the file) with:

```python
    @staticmethod
    def _parse_structured(text: str, model_cls: type[BaseModel]) -> BaseModel:
        """
        Parse the message text as JSON into model_cls. On failure, rescue
        with a loose parse (first '{' to last '}') before giving up.
        Unresolvable text raises ValueError containing the raw text.
        """
        try:
            return model_cls.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValidationError) as first_error:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end > start:
                try:
                    return model_cls.model_validate(
                        json.loads(text[start : end + 1])
                    )
                except (json.JSONDecodeError, ValidationError):
                    pass
            raise ValueError(
                f"Could not parse structured response into "
                f"{model_cls.__name__}. Raw text: {text!r}"
            ) from first_error

    async def _generate_structured_response(
        self, request: GenerationRequest
    ) -> GenerationResult:
        """
        Generate a structured response via POST /v1/agent with native
        json_schema response_format. Parses the JSON message text into
        request.params.response_model (loose-parse rescue on failure).
        Citations go to message.metadata as in the text path.
        """
        payload = self._convert_request(request)
        start_time = time.time()
        data = await self._post_agent(payload)

        stop_reason = self._stop_reason(data)
        raw_text = self._extract_answer(data)
        citations = self._extract_citations(data)

        model_cls = request.params.response_model
        parsed = self._parse_structured(raw_text, model_cls)

        usage = data.get("usage") or {}
        assistant_message = AssistantMessage(
            content=raw_text,
            parsed=parsed,
            metadata={"citations": citations, "provider": "perplexity"},
        )
        metadata = ResponseMetadata(
            duration=(time.time() - start_time) * 1000,
            model_slug=request.params.model,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            stop_reason=stop_reason,
        )
        return GenerationResponse(
            message=assistant_message,
            request=request,
            metadata=metadata,
        )
```

- [x] Step 4: Run test to verify it passes

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_structured"`
Expected: PASS — `4 passed`

- [x] Step 5: Commit

```bash
cd /home/fishhouses/Brian_Code/conduit-project
git add src/conduit/core/clients/perplexity/client.py tests/test_clients.py
git commit -m "feat(perplexity): _generate_structured_response via native json_schema + loose-parse rescue"
```

### Task 7: `models.json` — 9-name Perplexity model surface + ModelStore dispatch

**Files:**
- Modify: `src/conduit/core/model/models/models.json:29-34` (the `"perplexity"` block)
- Test: `tests/test_clients.py`

**Interfaces:**
- Consumes: the 9 names from `PRESET_MAP` (Task 3) — the block must contain exactly those names.
- Produces: `ModelStore.models()["perplexity"] == ["fast", "low", "medium", "high", "xhigh", "sonar", "sonar-pro", "sonar-reasoning", "sonar-deep-research"]`; `ModelStore.get_client(<any of the 9>, "sdk")` returns a `PerplexityClient` (AC3).

- [x] Step 1: Write the failing tests

Add this import to the top import block of `tests/test_clients.py` (after the `StopReason` import added in Task 5):

```python
from conduit.core.model.models.modelstore import ModelStore
```

Insert above the anchor line `# --- end of Perplexity section ---`:

```python
def test_perplexity_models_json_block():
    """models.json perplexity block = 5 first-class presets + 4 aliases (AC9 data)."""
    models = ModelStore.models()
    assert models["perplexity"] == [
        "fast",
        "low",
        "medium",
        "high",
        "xhigh",
        "sonar",
        "sonar-pro",
        "sonar-reasoning",
        "sonar-deep-research",
    ]


@pytest.mark.parametrize(
    "name",
    [
        "fast",
        "low",
        "medium",
        "high",
        "xhigh",
        "sonar",
        "sonar-pro",
        "sonar-reasoning",
        "sonar-deep-research",
    ],
)
def test_perplexity_modelstore_dispatches_to_client(pplx_env, name):
    """Every one of the 9 names dispatches to PerplexityClient (AC3)."""
    client = ModelStore.get_client(name, "sdk")
    assert isinstance(client, PerplexityClient)
```

- [x] Step 2: Run test to verify it fails

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_models_json or perplexity_modelstore_dispatches"`
Expected: FAIL — `test_perplexity_models_json_block` fails with `AssertionError` (current block is `["sonar-deep-research", "sonar-reasoning", "sonar-pro", "sonar"]`); with `-x` the run stops there.

- [x] Step 3: Write the minimal implementation

In `src/conduit/core/model/models/models.json`, replace

```json
  "perplexity": [
    "sonar-deep-research",
    "sonar-reasoning",
    "sonar-pro",
    "sonar"
  ],
```

with:

```json
  "perplexity": [
    "fast",
    "low",
    "medium",
    "high",
    "xhigh",
    "sonar",
    "sonar-pro",
    "sonar-reasoning",
    "sonar-deep-research"
  ],
```

- [x] Step 4: Run test to verify it passes

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_models_json or perplexity_modelstore_dispatches"`
Expected: PASS — `10 passed` (1 + 9 parametrized)

- [ ] Step 5: Commit

```bash
cd /home/fishhouses/Brian_Code/conduit-project
- [x] Step 5: Commit

```bash
cd /home/fishhouses/Brian_Code/conduit-project
git add src/conduit/core/model/models/models.json tests/test_clients.py
git commit -m "feat(perplexity): 9-name model surface in models.json (5 presets + 4 tier aliases)"
```

### Task 8: CLI help-text tidy (drop "sonar models" wording)

**Files:**
- Modify: `src/conduit/apps/cli/commands/base_commands.py:220` and `base_commands.py:278`
- Modify: `src/conduit/apps/cli/commands/batch_commands.py:33` (consistency edit — same stale "sonar models" wording in the `conduit batch -C` help; see deviation note in the final report)
- Test: `tests/test_clients.py`

**Interfaces:**
- Consumes: nothing.
- Produces: help strings — `--citations`: `"Print citations (Perplexity models; Google Gemini models via grounding)."`; `--domain`: `"Restrict Perplexity search to this domain (repeatable; Perplexity models only)."`; batch `--citations`: `"Enable web grounding and include citations (Perplexity models; Google Gemini models)."`

- [x] Step 1: Write the failing test

Insert above the anchor line `# --- end of Perplexity section ---`:

```python
def test_perplexity_cli_help_strings():
    """Query/batch help text says 'Perplexity models', not 'sonar models'."""
    from conduit.apps.cli.commands.base_commands import BaseCommands
    from conduit.apps.cli.commands.batch_commands import batch_command

    base = BaseCommands()
    query_cmd = next(c for c in base._commands if c.name == "query")
    citations_opt = next(o for o in query_cmd.params if o.name == "citations")
    assert (
        citations_opt.help
        == "Print citations (Perplexity models; Google Gemini models via grounding)."
    )
    domain_opt = next(o for o in query_cmd.params if o.name == "domain")
    assert (
        domain_opt.help
        == "Restrict Perplexity search to this domain (repeatable; Perplexity models only)."
    )
    batch_citations = next(
        o for o in batch_command.params if o.name == "citations"
    )
    assert (
        batch_citations.help
        == "Enable web grounding and include citations (Perplexity models; Google Gemini models)."
    )
```

- [x] Step 2: Run test to verify it fails

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_cli_help"`
Expected: FAIL — `test_perplexity_cli_help_strings` fails with `AssertionError` (current `--citations` help is `"Print citations (Perplexity sonar models; Google Gemini models via grounding)."`).

- [x] Step 3: Write the minimal implementation

**Edit A** — `src/conduit/apps/cli/commands/base_commands.py:220`: replace

```python
            help="Print citations (Perplexity sonar models; Google Gemini models via grounding).",
```

with:

```python
            help="Print citations (Perplexity models; Google Gemini models via grounding).",
```

**Edit B** — `src/conduit/apps/cli/commands/base_commands.py:278`: replace

```python
            help="Restrict Perplexity search to this domain (repeatable; sonar models only).",
```

with:

```python
            help="Restrict Perplexity search to this domain (repeatable; Perplexity models only).",
```

**Edit C** — `src/conduit/apps/cli/commands/batch_commands.py:33`: replace

```python
    help="Enable web grounding and include citations (Perplexity sonar models; Google Gemini models).",
```

with:

```python
    help="Enable web grounding and include citations (Perplexity models; Google Gemini models).",
```

- [x] Step 4: Run test to verify it passes

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_cli_help"`
Expected: PASS — `1 passed`

- [ ] Step 5: Commit

```bash
cd /home/fishhouses/Brian_Code/conduit-project
- [x] Step 5: Commit

```bash
cd /home/fishhouses/Brian_Code/conduit-project
git add src/conduit/apps/cli/commands/base_commands.py src/conduit/apps/cli/commands/batch_commands.py tests/test_clients.py
git commit -m "fix(cli): Perplexity help text — 'Perplexity models' instead of 'sonar models'"
```

### Task 9: Live smoke tests (skipif without `PERPLEXITY_API_KEY`; ≤3 API calls)

**Files:**
- Modify: `tests/test_clients.py:1-26` (add `import os`) and the Perplexity section (append live tests above the anchor)
- Test: `tests/test_clients.py`

**Interfaces:**
- Consumes: `make_pplx_request`, `MountainList`, `PerplexityClient` (Tasks 1-4).
- Produces: `test_perplexity_live_text`, `test_perplexity_live_structured`, `test_perplexity_live_alias_sonar` — each makes exactly one real API call when run with the key set; all skip otherwise. These run ONLY in Task 11's live verification (and for Brian self-serve), never per-task.

- [x] Step 1: Write the tests (the "implementation" here is the tests themselves)

Add `import os` to the top import block of `tests/test_clients.py` (immediately after the added `import json` line, before `import httpx`):

```python
import json
import os
import httpx
```

(That is, the import block's stdlib section becomes `import json`, `import os`, `import httpx`, `import pytest`, `import base64`, `from pathlib import Path`.)

Insert above the anchor line `# --- end of Perplexity section ---`:

```python
PPLX_LIVE_KEY_SET = bool(os.environ.get("PERPLEXITY_API_KEY"))


@pytest.mark.skipif(
    not PPLX_LIVE_KEY_SET, reason="PERPLEXITY_API_KEY not set"
)
@pytest.mark.asyncio
async def test_perplexity_live_text():
    """LIVE (1 call, costs credits): fast text query -> answer + citations."""
    client = PerplexityClient()
    result = await client.query(make_pplx_request(model="fast"))
    assert isinstance(result, GenerationResponse)
    assert isinstance(result.message.content, str)
    assert len(result.message.content) > 0
    assert result.message.metadata["provider"] == "perplexity"
    citations = result.message.metadata["citations"]
    assert isinstance(citations, list)
    for citation in citations:
        assert set(citation.keys()) == {"title", "url", "source", "date"}
    assert result.metadata.model_slug == "fast"


@pytest.mark.skipif(
    not PPLX_LIVE_KEY_SET, reason="PERPLEXITY_API_KEY not set"
)
@pytest.mark.asyncio
async def test_perplexity_live_structured():
    """LIVE (1 call, costs credits): fast structured query -> parsed model."""
    client = PerplexityClient()
    request = make_pplx_request(
        model="fast",
        messages=[
            UserMessage(
                content="List the two tallest mountains in Europe by "
                "elevation. Reply with JSON only."
            )
        ],
        response_model=MountainList,
        output_type="structured_response",
    )
    result = await client.query(request)
    assert isinstance(result.message.parsed, MountainList)
    assert len(result.message.parsed.mountains) >= 2
    for mountain in result.message.parsed.mountains:
        assert isinstance(mountain.name, str) and mountain.name


@pytest.mark.skipif(
    not PPLX_LIVE_KEY_SET, reason="PERPLEXITY_API_KEY not set"
)
@pytest.mark.asyncio
async def test_perplexity_live_alias_sonar():
    """LIVE (1 call, costs credits): sonar alias works end-to-end (AC2)."""
    client = PerplexityClient()
    result = await client.query(make_pplx_request(model="sonar"))
    assert isinstance(result, GenerationResponse)
    assert len(result.message.content) > 0
    assert result.metadata.model_slug == "sonar"
```

- [x] Step 2: Run the tests to verify they skip cleanly (no live call)

Run: `cd /home/fishhouses/Brian_Code/conduit-project && env -u PERPLEXITY_API_KEY uv run pytest tests/test_clients.py -k "perplexity_live"`
Expected: `3 skipped` (the `env -u` guarantees no accidental live call / credit spend). If a live run is wanted, it happens only in Task 11.

- [ ] Step 3: Commit

```bash
cd /home/fishhouses/Brian_Code/conduit-project
- [x] Step 3: Commit

```bash
cd /home/fishhouses/Brian_Code/conduit-project
git add tests/test_clients.py
git commit -m "test(perplexity): live smoke tests (skipif without PERPLEXITY_API_KEY, <=3 calls)"
```

### Task 10: Skill doc — `/home/fishhouses/Brian_Code/skills-project/conduit/SKILL.md`

**Files:**
- Modify: `/home/fishhouses/Brian_Code/skills-project/conduit/SKILL.md` (6 exact edits below; this file is symlinked to `~/.opencode/skills/conduit/SKILL.md`, so the live skill updates in place)
- Test: verification script (grep-based) run in the skills-project repo

**Interfaces:**
- Consumes: the 9-name surface (Task 7), preset semantics (Task 3), citations behavior (Task 5).
- Produces: skill doc per spec Interface/Scope "Skill doc" items 1-7 — no remaining "BROKEN"/workaround language for Perplexity; 9-name table; preset guidance; dynamic-preset caveat; updated `--citations` row, "When to use which model" bullet, model-aliases table, env-var section; Gemini-grounded alternative kept; `sonar-pro` batch/pipe examples untouched (still valid via aliases).

- [x] Step 1: Run the verification to confirm the current (failing) state

Run:

```bash
cd /home/fishhouses/Brian_Code/skills-project && python3 - <<'PYEOF'
from pathlib import Path

text = Path("conduit/SKILL.md").read_text()

must_be_gone = [
    "is BROKEN until conduit migrates",
    "## Perplexity Agent API migration",
    "Perplexity sonar models",
    "(sonar) models",
]
must_be_present = [
    "## Perplexity (Agent API)",
    "| `fast` | first-class | `fast` |",
    "| `xhigh` | first-class | `xhigh` |",
    "| `sonar` | tier alias | `fast` |",
    "| `sonar-deep-research` | tier alias | `high` |",
    "Dynamic-preset caveat",
    "first-class model names",
    "Print source citations (Perplexity models; Google Gemini via grounding)",
    "in `references/perplexity-agent-api.md`",
]

failures = []
for phrase in must_be_gone:
    if phrase in text:
        failures.append(f"STILL PRESENT: {phrase!r}")
for phrase in must_be_present:
    if phrase not in text:
        failures.append(f"MISSING: {phrase!r}")

if failures:
    print("SKILL DOC CHECK FAILED:")
    for f in failures:
        print(" -", f)
    raise SystemExit(1)
print("SKILL DOC CHECK PASSED")
PYEOF
```

Expected: FAIL — `SKILL DOC CHECK FAILED:` listing `STILL PRESENT: 'is BROKEN until conduit migrates'`, `STILL PRESENT: '## Perplexity Agent API migration'`, `STILL PRESENT: 'Perplexity sonar models'`, `STILL PRESENT: '(sonar) models'`, and the `MISSING:` entries.

- [x] Step 2: Apply the six exact edits to `conduit/SKILL.md`

**Edit 1** — env-var section: replace

```
`PERPLEXITY_API_KEY` must be set in the shell environment for Perplexity
(sonar) models to work. It is NOT set via hermes config — it must be in
```

with:

```
`PERPLEXITY_API_KEY` must be set in the shell environment for Perplexity
models to work. It is NOT set via hermes config — it must be in
```

**Edit 2** — replace the entire workaround section (lines 38-62 of `conduit/SKILL.md`, from the `## Perplexity Agent API migration (live-verified 2026-10-14)` heading through the `Migration reference:` line, inclusive). Use the edit tool with the following exact old text block (verbatim, including the inner `≈Sonar/Sonar Pro` bullets and the `source ~/.secrets ... curl` bash fence):

````text
## Perplexity Agent API migration (live-verified 2026-10-14)

Sonar Chat Completions **shut down 2026-09-27**. conduit's Perplexity client
(uv tool AND conduit-project source — both checked) still calls
`chat.completions.create` → hard 403. Until the client is rewritten, route
Perplexity needs through the raw Agent API or use gemini3 `--citations`.

- **The user's key/credits are NOT the problem** — the 403 is endpoint-level.
  Verify with the curl probe below before sending anyone to billing.
- **Working endpoint:** `POST https://api.perplexity.ai/v1/agent`
  (`/v1/responses` also works; `/v1/sonar` 403s).
- **Model names are gone → presets:** `fast` (≈Sonar/Sonar Pro),
  `low` (≈Sonar Reasoning Pro), `high` (≈Sonar Deep Research), `xhigh` (top).
- **Request:** `{"preset": "fast", "input": "..."}` — no messages array.
- **Response:** typed `output` array (a `message` item + `search_results`
  items; answer text also in `output_text`) instead of `choices`. The Agent
  API also fronts OpenAI/Anthropic/Google/xAI models, not just Sonar.

```bash
source ~/.secrets >/dev/null 2>&1 && curl -s "https://api.perplexity.ai/v1/agent" \
  -H "Authorization: Bearer $PERPLEXITY_API_KEY" -H "Content-Type: application/json" \
  -d '{"preset":"fast","input":"Reply with exactly: perplexity-ok"}'
```

Migration reference: https://docs.perplexity.ai/docs/agent-api/migrate-from-sonar/overview — full live-verified context brief (request/response shapes, dead-endpoint transcripts, ripple points in conduit's model surface, open questions for the client-rewrite SDD spec) in `references/perplexity-agent-api.md`.
````

with the following new block (also verbatim):

````text
## Perplexity (Agent API)

Conduit's Perplexity client speaks the Agent API
(`POST https://api.perplexity.ai/v1/agent`) — the old Sonar Chat
Completions endpoint is dead (403). All nine Perplexity model names work
with `conduit query`, `conduit batch`, `--citations` (`-C`), and `--domain`
(`-d`, repeatable).

| Model | Kind | Maps to preset |
|-------|------|----------------|
| `fast` | first-class | `fast` |
| `low` | first-class | `low` |
| `medium` | first-class | `medium` |
| `high` | first-class | `high` |
| `xhigh` | first-class | `xhigh` |
| `sonar` | tier alias | `fast` |
| `sonar-pro` | tier alias | `fast` |
| `sonar-reasoning` | tier alias | `low` |
| `sonar-deep-research` | tier alias | `high` |

**When to use which preset:**
- `fast` — quick lookups, single-step questions, most batch work
- `low` / `medium` — multi-step research
- `high` — exhaustive, well-cited research
- `xhigh` — open-ended agentic research (slowest, most expensive)

**Dynamic-preset caveat:** presets are tier selectors, not model
identifiers. Perplexity routes each preset to a model it manages, and the
routing can change at any time (verified 2026-10-14: `fast` routed to
`openai/gpt-6-luna`, not a Sonar model). The `sonar*` names survive as
backward-compat aliases; they do not pin a Sonar model.

**Citations:** `conduit query --model <perplexity> -C "..."` prints a
Sources block extracted from the Agent API's `search_results` items
(`message.metadata["citations"]`; entries are `{title, url, source, date}`).
`--domain <d>` (repeatable) restricts search to domains.

```bash
conduit query --model fast "your query"
conduit query --model sonar-pro -C "latest on X"
conduit batch -m sonar-pro "Q1" "Q2"
```

Migration reference: https://docs.perplexity.ai/docs/agent-api/migrate-from-sonar/overview — full live-verified context brief (request/response shapes, dead-endpoint transcripts, ripple points in conduit's model surface, open questions for the client-rewrite SDD spec) in `references/perplexity-agent-api.md`.
````

(Keep the extended reference line verbatim — it was added to the file on 2026-10-14 after planning started and points at `~/.hermes/skills/conduit/references/perplexity-agent-api.md`, which exists. Do not shorten it.)

(The "**Gemini-grounded alternative (conduit-native):**" block that follows is kept verbatim — spec item 6.)

**Edit 3** — `--citations` flag row: replace

```
| `--citations` / `-C` | Print source citations (Perplexity sonar models; Google Gemini via grounding) |
```

with:

```
| `--citations` / `-C` | Print source citations (Perplexity models; Google Gemini via grounding) |
```

**Edit 4** — "When to use which model" Perplexity bullet: replace

```
- **Perplexity** — web-grounded research, current events. `--model sonar` is BROKEN until conduit migrates to the Agent API (403; see migration section) — use the raw `/v1/agent` curl probe there, or gemini3 `--citations`.
```

with:

```
- **Perplexity** — web-grounded research, current events. Agent-API presets: `fast` for quick lookups, `low`/`medium` for multi-step research, `high`/`xhigh` for deep or open-ended research (presets are dynamic — see "Perplexity (Agent API)"). `-C` prints sources; `--domain` restricts search. Use gemini3 `--citations` when Google's index beats Perplexity.
```

**Edit 5** — model-aliases table: replace

```
| `qwen` | `qwen3:14b` |
| `tts` | `gemini-2.5-flash-preview-tts` |
```

with:

```
| `qwen` | `qwen3:14b` |
| `sonar` | Perplexity preset `fast` (tier alias) |
| `sonar-pro` | Perplexity preset `fast` (tier alias) |
| `sonar-reasoning` | Perplexity preset `low` (tier alias) |
| `sonar-deep-research` | Perplexity preset `high` (tier alias) |
| `tts` | `gemini-2.5-flash-preview-tts` |
```

**Edit 6** — first-class preset note after the aliases table: replace

```
| `quant` | `hf.co/unsloth/gpt-oss-20b-GGUF:Q8_0` |

---
```

with:

```
| `quant` | `hf.co/unsloth/gpt-oss-20b-GGUF:Q8_0` |

Perplexity preset names `fast`, `low`, `medium`, `high`, `xhigh` are
first-class model names (listed by `models -p perplexity`), not aliases.

---
```

- [x] Step 3: Re-run the verification

Run the same script as Step 1.
Expected: PASS — `SKILL DOC CHECK PASSED`

- [ ] Step 4: Commit in the skills-project repo (stage ONLY `conduit/SKILL.md`)

```bash
cd /home/fishhouses/Brian_Code/skills-project
- [x] Step 4: Commit in the skills-project repo (stage ONLY `conduit/SKILL.md`)

```bash
cd /home/fishhouses/Brian_Code/skills-project
git add conduit/SKILL.md
git commit -m "docs(conduit): Perplexity Agent API section — 9-name table, preset guidance, drop workaround language"
git status --short
```

Expected: commit succeeds; `git status --short` shows only the pre-existing unrelated modifications (`morgan/SKILL.md`, `postgres/SKILL.md`, `sdd/SKILL.md`) still unstaged — do NOT stage them.

### Task 11: Final verification (scoped tests, ruff, live acceptance)

**Files:** none (verification only; no commit).

**Interfaces:**
- Consumes: all of Tasks 1-10.

- [x] Step 1: Run the full Perplexity unit suite (scoped; no live calls)

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity and not live"`
Expected: PASS — `50 passed` (1 fixtures + 2 payload + 21 request-body/adapter/preset + 2 init + 9 text-path + 4 structured + 10 models/dispatch + 1 CLI help)

- [x] Step 2: Confirm live tests skip without a key (no credit spend)

Run: `cd /home/fishhouses/Brian_Code/conduit-project && env -u PERPLEXITY_API_KEY uv run pytest tests/test_clients.py -k "perplexity_live"`
Expected: `3 skipped`

- [x] Step 3: Regression check on adjacent mocked CLI suites (no API calls)

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/cli/test_models_commands.py tests/cli/test_handle_citations.py tests/cli/test_citations_e2e.py tests/cli/test_batch_commands.py`
Expected: PASS — `42 passed` (verified as the pre-change baseline on 2026-10-14)

- [x] Step 4: Ruff on changed files

Run:
```bash
cd /home/fishhouses/Brian_Code/conduit-project && uv run ruff check src/conduit/core/clients/perplexity/ src/conduit/apps/cli/commands/batch_commands.py tests/test_clients.py
```
Expected: `All checks passed!`

Run:
```bash
cd /home/fishhouses/Brian_Code/conduit-project && uv run ruff check src/conduit/apps/cli/commands/base_commands.py
```
Expected: exactly the 5 pre-existing errors (SIM115 line 125, B904 lines 151/157/169, SIM105 line 508) — out of scope, leave as-is. (The pre-change F401 `json` in `client.py` is gone because the new client uses `json`.)

- [ ] Step 5: Live acceptance (SELF-SERVE — requires `PERPLEXITY_API_KEY` in the shell; costs credits; NOT run by an unattended implementor)

Brian runs these in his own shell (key already in the environment — no `~/.secrets` sourcing):

1. `conduit query --raw --model fast "Reply with exactly: perplexity-ok"` → prints `perplexity-ok` (AC1)
2. `conduit query --raw --model sonar "Reply with exactly: alias-ok"` → prints `alias-ok` (AC2)
3. `conduit query --model sonar-pro -C "What is the capital of France? One sentence."` → answer followed by a Sources block with titles and URLs (AC4)
4. `models -p perplexity` → lists all nine names: `fast low medium high xhigh sonar sonar-pro sonar-reasoning sonar-deep-research` (AC9; requires the ModelSpec Postgres, as always)
5. `conduit batch -m sonar-pro "Q1" "Q2"` → both prompts complete (AC10)
6. From a clean shell with no repo venv activated: `conduit query --model fast "hello"` works via the installed uv tool (AC13)
7. `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "perplexity_live" -v` → `3 passed` (≤3 live API calls, ~$0.01-0.05 each) — covers AC6 live half and AC4 live half

AC11 (scoped suite) is satisfied by Steps 1-3. AC12 (skill doc review gate) is satisfied by Task 10's script plus visual review of the new "Perplexity (Agent API)" section.

---

## Appendix A: Spec coverage map

| Spec item | Task(s) |
|---|---|
| Interface: 9-name model surface | 3 (PRESET_MAP), 7 (models.json + dispatch) |
| Interface: `query`/`batch`/`--citations`/`--search-domain` restored | 3, 5 (behavior), 8 (help text), 11 Step 5 (live proof) |
| Interface: Python API text path | 3, 5 |
| Interface: Python API structured path | 3 (response_format), 6 |
| Interface: domain types unchanged | 5, 6 (metadata/content shape asserted in tests) |
| Interface: Skill doc items 1-7 | 10 |
| Non-goal: streaming | 3 (`NotImplementedError` + test) |
| Non-goal: no model pinning / third-party models | 3 (PRESET_MAP only), 5 (model_slug = requested name) |
| Non-goal: no `ResponseMetadata.cost` | 5 (cost object in usage is ignored) |
| Non-goal: `--deep-research` unchanged | not touched |
| Non-goal: history replayed as input items | 3 (input-array path + test) |
| Non-goal: citation metadata stays `{title,url,source,date}` | 5 (exact-keys assertion) |
| Non-goal: `tokenize()` unchanged | not touched |
| Non-goal: `instructor` dep stays in pyproject | 4 (only adds `httpx`; `instructor[perplexity]` untouched) |
| Design decision 1 (aliases + presets) | 3, 7 |
| Design decision 2 (tier-alias semantics) | 3, 10 |
| Design decision 3 (native json_schema + rescue) | 3, 6 |
| Design decision 4 (httpx transport) | 4, 5 |
| Design decision 5 (request construction) | 3 |
| Design decision 6 (response parsing) | 5, 6 |
| Design decision 7 (errors, 600s timeout) | 4, 5 |
| Design decision 8 (`research_models.py` unchanged) | not touched (its `sonar-pro` stays a valid alias — covered by Task 7 dispatch test) |
| Design decision 9 (editable tool, no reinstall) | Global Constraints, 4 (uv sync) |
| Design decision 10 (skill doc part of done) | 10 |
| Changes 1-8 (all files) | 2 (payload), 3 (adapter/client), 4 (client init/pyproject), 5 (client paths), 7 (models.json), 8 (CLI help), 1-9 (tests), 10 (skill doc) |
| AC1-13 | 11 (1-2, 4, 6-live, 9-13), 3+7 (3), 5 (4, 7, 8), 6 (6), 9 (live half of 2/6) |
| Risk: dynamic presets (no underlying-model assertions) | 5 (`model_slug == "fast"` while fixture model is `openai/gpt-6-luna`) |
| Risk: `strict` + `$defs` | 3 (omit strict), 6 (nested-model test) |
| Risk: `search_results` vs `web_search` | 5 (`CITATION_ITEM_TYPES` + dedupe test uses `web_search`) |
| Risk: no `output_text` in raw JSON | 5 (`_extract_answer` from `content[].text`) |
| Risk: multiple search items | 5 (flatten/dedupe test) |
| Risk: empty answer | 5 (no-message-item + empty-text tests) |
| Risk: credits ≤3 live calls | 9 (skipif + 3 tests), 11 |
| Risk: skills-project separate commit | 10 (stage only `conduit/SKILL.md`) |

## Appendix B: Deviations from the suggested decomposition

1. **Suggested Task 7 (error handling) merged into Tasks 3 and 5.** The error behaviors (stream `NotImplementedError`, unknown model/param, 4xx, `status=failed`, `incomplete`, no-message-item, empty answer) are implemented inside `_convert_request` (Task 3) and `_post_agent`/`_stop_reason`/`_extract_answer` (Task 5). A separate "error handling" task would have tested code already written, breaking TDD honesty, so its tests live with the tasks that implement the behavior.
2. **Suggested Task 9 (CLI help) expanded by one line:** `batch_commands.py:33` (`conduit batch -C` help) carries the same stale "Perplexity sonar models" wording and is tidied in the same task for consistency. The spec's Changes list names only `base_commands.py`; this is a 1-line, help-only addition and is flagged here rather than papered over.
3. **Unit tests placed in `tests/test_clients.py` (the Perplexity section) rather than a new `tests/unit/test_perplexity_client.py`**, per the spec's Changes item 7 ("replace the Perplexity section … Unit: … Live: …"), which is explicit even though `tests/unit/test_ollama_client.py` shows an alternative house pattern.
4. **Suggested Task 11's "check if skills-project is a git repo"** was resolved during planning: it IS a git repo (branch `main`), so Task 10 includes the separate commit step with an explicit "stage only `conduit/SKILL.md`" guard (the repo has unrelated dirty files).
5. **Fixtures copied from `.sdd/perplexity-agent-api-migration/fixtures/`** (verified byte-identical to the `/tmp/opencode` probes) instead of from `/tmp/opencode`, since the `.sdd` copies live inside the repo and are durable.

## Appendix C: Open ambiguities (flagged, not papered over)

1. **`instructions` precedence when both `params.system` and history `SystemMessage`s exist:** the plan defines it as `params.system` first, history system messages appended after (`"A\nB"`), with a dedicated test. The spec does not specify this; if the real CLI ever sends both, the API receives a concatenated instruction string, which is the docs-recommended shape.
2. **`stop` / other OpenAI-only DTO fields are silently dropped** by the new payload (the Agent API request body per the spec has no `stop`). The CLI exposes no `--stop` flag, so no user-visible behavior changes; noted here because the old payload inherited `stop` from `OpenAIPayload`.
3. **`models -p perplexity` depends on the ModelSpec Postgres** (`ModelStore.by_provider` → `ModelSpecRepository`), so AC9 is live-only; the plan covers the data + dispatch with offline unit tests (Task 7) and leaves the CLI listing to self-serve verification (Task 11 Step 5.4).
4. **Cache-hit reconstruction of structured responses** (`middleware/context_manager.py` re-validates `message.content` as JSON) works for pure-JSON answers but would fail on prose-wrapped answers rescued by the loose parse. This is the same semantics the old instructor path had (content = raw model string); fixing it is a cross-provider middleware change, out of scope.
5. **`adapter.py`** (`src/conduit/core/clients/perplexity/adapter.py`) is an unused duplicate of the old `message_adapter.py`; the spec does not list it, so it is left untouched (dead code).

<!-- END OF PLAN -->
