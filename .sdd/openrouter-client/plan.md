# Plan: openrouter-client

> **Goal:** Add an `OpenRouterClient` so `conduit query --model openrouter:mimo-v2.5` (and the Python API) can reach Xiaomi MiMo-V2.5 through OpenRouter's OpenAI-spec endpoint.
> **Architecture:** `OpenRouterClient(OpenAIClient)` overrides only the transport (`async_client`: base_url + `OPENROUTER_API_KEY` + attribution headers — which also redirects the inherited `instructor_client`), the request builder (conduit-name → OpenRouter-slug map, `max_tokens` instead of `max_completion_tokens`), and the output-type dispatch (text + structured_response only). Four wiring edits: `models.json`, `provider.py` (Provider Literal), `providers.jsonl`, and the `get_client` chain in `modelstore.py`.
> **Tech Stack:** Python 3.12, OpenAI Python SDK 1.109.1 (`AsyncOpenAI` with `http_client` injection for the mock-transport test — verified working in this venv on 2026-10-19), instructor (inherited), Pydantic v2, pytest (`asyncio_mode=auto`, addopts `-v -s --tb=short --no-header --showlocals --pdb -x`), uv, ruff.

## Global Constraints

- **Repo:** `/home/fishhouses/Brian_Code/conduit-project`, git branch `main` (verified 2026-10-19; do NOT create branches). Commit after every code task.
- **Dirty-file guard:** `src/conduit/core/model/models/aliases.json` has the user's uncommitted changes (verified via `git status` 2026-10-19). **Never stage or modify it.** Stage only the files listed in each task's commit step.
- **Commands:** every command runs from the repo root: `cd /home/fishhouses/Brian_Code/conduit-project && ...`.
- **Test command pattern:** `uv run pytest tests/test_clients.py -k openrouter`. **Always scope with `-k`** (or node ids): the unscoped file contains other providers' live tests that fail without API keys and are out of scope for this project.
- **pdb note:** pytest addopts include `--pdb -x`. A failing test drops into pdb; in a non-interactive shell pdb exits on EOF and pytest still prints the `FAILED` summary — red steps do NOT hang (same behavior verified for the perplexity plan).
- **Live API calls:** none in Tasks 1–2. Live tests are `skipif` on `OPENROUTER_API_KEY` and only run in Task 3 (2 calls total, ~cents).
- **Autouse conftest fixture:** `tests/conftest.py::mock_model_store_validation` mocks `ModelStore.validate_model` to pass through for every test. A test that must exercise the *real* `validate_model` must call the real implementation directly (see Task 2, `test_openrouter_validate_model`).
- **Do not modify:** `OpenAIClient` or any other existing client, `OpenAIPayload`, domain types (`GenerationRequest`, `GenerationResult`, `AssistantMessage`, `ResponseMetadata`), `aliases.json`, other provider blocks in `models.json`.
- **No `__init__.py`** for `src/conduit/core/clients/openrouter/` — match the sibling client sub-packages (openai/, perplexity/, etc. have none).
- **Ruff:** `uv run ruff check <new file>`; line-length 88 is a style target (E501 not enforced; the parent `openai/client.py` itself has 3 pre-existing findings — do NOT fix them).
- **Pydantic v2 only.** No v1 `schema()`/`parse_obj()`, no `Field(const=True)`.
- **Known deviation risks (report, don't silently work around):**
  1. If `make_openrouter_mock_client`'s `http_client` injection fails at runtime, drop that ONE test (keep the pure `_convert_request` units) and report the deviation — spec fallback: pure units + live smoke.
  2. If Task 3's live structured test fails against MiMo (instructor's default mode incompatible), STOP and report — spec fix is pinning an `instructor.Mode` in an `instructor_client` override, which is outside this plan.

---

## Task 1: `OpenRouterClient` + pure unit tests

**Files:**
- Create: `src/conduit/core/clients/openrouter/client.py`
- Create: `tests/fixtures/openrouter_text.json`
- Modify: `tests/test_clients.py` (top-level import + new OpenRouter section appended at EOF)

**Interfaces:**
- Consumes: `OpenAIClient` (`src/conduit/core/clients/openai/client.py` — parent class), `OpenAIPayload` (has both `max_tokens` and `max_completion_tokens` fields), `convert_tool_to_openai`, `GenerationRequest`/`GenerationParams`/`ConduitOptions`, existing test-file constants (`PPLX_FIXTURES_DIR` at ~line 868, `Frog`, `UserMessage`, `StopReason`, `json`, `os`, `httpx`, `pytest`).
- Produces (all in `tests/test_clients.py`, used by Tasks 2–3):
  - Top-level import `OpenRouterClient`
  - `OPENROUTER_LIVE_KEY_SET: bool` (Task 3)
  - `openrouter_env` pytest fixture (sets `OPENROUTER_API_KEY=test-key`; clears `OPENROUTER_APP_TITLE`/`OPENROUTER_SITE_URL`)
  - `load_openrouter_fixture(name: str) -> dict`
  - `make_openrouter_request(model="openrouter:mimo-v2.5", messages=None, response_model=None, output_type="text", stream=False, temperature=None, top_p=None, max_tokens=None, tool_registry=None) -> GenerationRequest` (Task 3)
  - `make_openrouter_mock_client(fixture: dict) -> tuple[OpenRouterClient, dict]`

- [x] Step 1: Create the response fixture

Create `tests/fixtures/openrouter_text.json` with exactly:

```json
{
  "id": "gen-openrouter-mock-1",
  "object": "chat.completion",
  "created": 1760000000,
  "model": "xiaomi/mimo-v2.5",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "openrouter-ok"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 10,
    "completion_tokens": 5,
    "total_tokens": 15
  }
}
```

This is a valid OpenAI-spec chat completion (shape verified against openai SDK 1.109.1 in this venv, 2026-10-19).

- [x] Step 2: Add the failing tests

2a. Add the top-level import. Run:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && .venv/bin/python - <<'PYEOF'
from pathlib import Path

p = Path("tests/test_clients.py")
src = p.read_text()

old_imports = (
    "from conduit.core.clients.perplexity.client import PerplexityClient\n"
    "from conduit.core.clients.perplexity.payload import PerplexityPayload"
)
new_imports = (
    "from conduit.core.clients.perplexity.client import PerplexityClient\n"
    "from conduit.core.clients.openrouter.client import OpenRouterClient\n"
    "from conduit.core.clients.perplexity.payload import PerplexityPayload"
)
assert old_imports in src, "import anchor not found"
assert "openrouter.client" not in src, "import already added"
src = src.replace(old_imports, new_imports)
p.write_text(src)
print("import added")
PYEOF
```

Expected: `import added`

2b. Append the OpenRouter section to the END of `tests/test_clients.py` (after the last line `assert result.metadata.stop_reason is not None`), separated from the preceding content by two blank lines (matching the file's section style), with exactly this content:

```python
####################
# OpenRouter Fixtures
####################


OPENROUTER_LIVE_KEY_SET = bool(os.environ.get("OPENROUTER_API_KEY"))


@pytest.fixture
def openrouter_env(monkeypatch):
    """Dummy OpenRouter API key; clears attribution overrides so defaults apply."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("OPENROUTER_APP_TITLE", raising=False)
    monkeypatch.delenv("OPENROUTER_SITE_URL", raising=False)


def load_openrouter_fixture(name: str) -> dict:
    """Load an OpenRouter (OpenAI-spec) response fixture from tests/fixtures/."""
    with open(PPLX_FIXTURES_DIR / name) as f:
        return json.load(f)


def make_openrouter_request(
    model: str = "openrouter:mimo-v2.5",
    messages: list | None = None,
    response_model=None,
    output_type: str = "text",
    stream: bool = False,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    tool_registry=None,
) -> GenerationRequest:
    """Build a GenerationRequest for OpenRouter unit tests."""
    if messages is None:
        messages = [UserMessage(content="What is the capital of France?")]
    params = GenerationParams(
        model=model,
        output_type=output_type,
        response_model=response_model,
        stream=stream,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    options = ConduitOptions(
        project_name="test",
        verbosity=Verbosity.PROGRESS,
        tool_registry=tool_registry,
    )
    return GenerationRequest(params=params, messages=messages, options=options)


def make_openrouter_mock_client(
    fixture: dict,
) -> tuple[OpenRouterClient, dict]:
    """
    OpenRouterClient wired to an in-memory httpx transport that returns
    `fixture` (an OpenAI-spec chat completion). The real _attribution_headers()
    ride along. Captured request details land in the returned dict.
    Pre-seeding the instance dict bypasses the async_client cached_property.
    """
    from openai import AsyncOpenAI

    client = OpenRouterClient()
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request"] = request
        return httpx.Response(200, json=fixture)

    client.__dict__["async_client"] = AsyncOpenAI(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        default_headers=client._attribution_headers(),
        http_client=httpx.AsyncClient(
            base_url="https://openrouter.ai/api/v1",
            transport=httpx.MockTransport(handler),
        ),
    )
    return client, captured


####################
# OpenRouter Tests
####################


def test_openrouter_convert_request_slug_mapping(openrouter_env):
    """openrouter:mimo-v2.5 maps to the xiaomi/mimo-v2.5 wire slug (AC5)."""
    client = OpenRouterClient()
    request = make_openrouter_request()
    payload = client._convert_request(request)
    assert payload.model == "xiaomi/mimo-v2.5"


def test_openrouter_convert_request_unknown_name_passthrough(openrouter_env):
    """Conduit names not in the map pass through verbatim (router nature)."""
    client = OpenRouterClient()
    request = make_openrouter_request(model="openrouter:some/future-model")
    payload = client._convert_request(request)
    assert payload.model == "openrouter:some/future-model"


def test_openrouter_convert_request_max_tokens(openrouter_env):
    """max_tokens is set from params; max_completion_tokens stays None (AC6)."""
    client = OpenRouterClient()
    request = make_openrouter_request(max_tokens=64)
    payload = client._convert_request(request)
    assert payload.max_tokens == 64
    assert payload.max_completion_tokens is None


def test_openrouter_convert_request_temp_top_p_passthrough(openrouter_env):
    """temperature and top_p pass through to the payload (AC7)."""
    client = OpenRouterClient()
    request = make_openrouter_request(temperature=0.3, top_p=0.9)
    payload = client._convert_request(request)
    assert payload.temperature == 0.3
    assert payload.top_p == 0.9


def test_openrouter_convert_request_tools(openrouter_env):
    """A populated tool_registry yields tools and parallel_tool_calls (AC7)."""
    from typing import Annotated
    from conduit.capabilities.tools.registry import ToolRegistry

    async def get_weather(city: Annotated[str, "The city to look up"]) -> str:
        """Get the current weather for a city."""
        return "sunny"

    registry = ToolRegistry()
    registry.register_function(get_weather)

    client = OpenRouterClient()
    request = make_openrouter_request(tool_registry=registry)
    payload = client._convert_request(request)
    assert payload.tools is not None
    assert len(payload.tools) == 1
    assert payload.tools[0]["function"]["name"] == "get_weather"
    assert payload.parallel_tool_calls is True


def test_openrouter_convert_request_no_tools_by_default(openrouter_env):
    """No tool_registry: tools is None and parallel_tool_calls is None."""
    client = OpenRouterClient()
    request = make_openrouter_request()
    payload = client._convert_request(request)
    assert payload.tools is None
    assert payload.parallel_tool_calls is None


@pytest.mark.parametrize("output_type", ["image", "audio", "transcription"])
async def test_openrouter_query_rejects_unsupported_output_types(
    openrouter_env, output_type
):
    """image / audio / transcription raise ValueError (AC8)."""
    client = OpenRouterClient()
    request = make_openrouter_request(output_type=output_type)
    with pytest.raises(ValueError, match="Unsupported output type"):
        await client.query(request)


def test_openrouter_construction_is_lazy_without_key(monkeypatch):
    """OpenRouterClient() constructs without OPENROUTER_API_KEY (AC9)."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    client = OpenRouterClient()
    assert isinstance(client, OpenRouterClient)


def test_openrouter_async_client_missing_key_raises(monkeypatch):
    """async_client without the key raises the standard ValueError (AC9)."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    client = OpenRouterClient()
    with pytest.raises(
        ValueError, match="OPENROUTER_API_KEY environment variable not set"
    ):
        _ = client.async_client


def test_openrouter_async_client_base_url_and_title_header(openrouter_env):
    """base_url points at OpenRouter; X-OpenRouter-Title defaults (AC10)."""
    client = OpenRouterClient()
    async_client = client.async_client
    # str(base_url) carries a trailing slash on this SDK version — strip it.
    assert str(async_client.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
    assert async_client.default_headers["X-OpenRouter-Title"] == "conduit"
    assert "HTTP-Referer" not in async_client.default_headers


def test_openrouter_attribution_headers_env_overrides(monkeypatch):
    """OPENROUTER_APP_TITLE / OPENROUTER_SITE_URL override the defaults."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_APP_TITLE", "conduit-plan-test")
    monkeypatch.setenv("OPENROUTER_SITE_URL", "https://brian.example.com")
    client = OpenRouterClient()
    headers = client._attribution_headers()
    assert headers["X-OpenRouter-Title"] == "conduit-plan-test"
    assert headers["HTTP-Referer"] == "https://brian.example.com"
    assert (
        client.async_client.default_headers["X-OpenRouter-Title"]
        == "conduit-plan-test"
    )
    assert (
        client.async_client.default_headers["HTTP-Referer"]
        == "https://brian.example.com"
    )


@pytest.mark.asyncio
async def test_openrouter_mock_text_path(openrouter_env):
    """
    Text path over an in-memory transport: the wire body carries the slug
    and max_tokens (not max_completion_tokens); auth + title headers ride
    along; the response parses into a GenerationResponse.
    """
    fixture = load_openrouter_fixture("openrouter_text.json")
    client, captured = make_openrouter_mock_client(fixture)
    request = make_openrouter_request(max_tokens=64)
    result = await client.query(request)

    assert isinstance(result, GenerationResponse)
    assert result.message.content == "openrouter-ok"
    assert result.metadata.model_slug == "xiaomi/mimo-v2.5"
    assert result.metadata.input_tokens == 10
    assert result.metadata.output_tokens == 5
    assert result.metadata.stop_reason == StopReason.STOP

    body = json.loads(captured["request"].content)
    assert str(captured["request"].url) == (
        "https://openrouter.ai/api/v1/chat/completions"
    )
    assert body["model"] == "xiaomi/mimo-v2.5"
    assert body["max_tokens"] == 64
    assert "max_completion_tokens" not in body
    assert captured["request"].headers["Authorization"] == "Bearer test-key"
    assert captured["request"].headers["X-OpenRouter-Title"] == "conduit"
```

Then verify the file still parses and the section landed:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && .venv/bin/python -c "import ast; ast.parse(open('tests/test_clients.py').read()); print('parses OK')" && grep -c "def test_openrouter_" tests/test_clients.py
```

Expected: `parses OK` and `11`

- [x] Step 3: Run tests to verify they fail

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k openrouter`
Expected: FAIL — a collection error containing `ModuleNotFoundError: No module named 'conduit.core.clients.openrouter'` (the new top-level import fails because `client.py` doesn't exist yet). Non-zero exit.

- [x] Step 4: Implement the client

Create `src/conduit/core/clients/openrouter/client.py` with exactly:

```python
"""
OpenRouter client: OpenAI-spec drop-in for OpenRouter-hosted models.
Subclasses OpenAIClient; overrides only the transport (base_url + auth +
attribution headers), the API-key source, the request builder (conduit-name
-> OpenRouter-slug mapping, max_tokens), and the output-type dispatch.
"""

from __future__ import annotations
from conduit.core.clients.openai.client import OpenAIClient
from conduit.core.clients.openai.payload import OpenAIPayload
from conduit.core.clients.openai.tool_adapter import convert_tool_to_openai
from functools import cached_property
import os
from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from openai import AsyncOpenAI
    from conduit.domain.request.request import GenerationRequest
    from conduit.domain.result.result import GenerationResult

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterClient(OpenAIClient):
    """
    Client for OpenRouter-hosted models (OpenAI-spec chat completions).
    First and only model in scope: openrouter:mimo-v2.5 (xiaomi/mimo-v2.5).
    """

    CONDUIT_TO_OPENROUTER = {
        "openrouter:mimo-v2.5": "xiaomi/mimo-v2.5",
    }

    @cached_property
    def async_client(self) -> AsyncOpenAI:
        """
        AsyncOpenAI pointed at OpenRouter with conduit attribution headers.
        The inherited instructor_client builds from this client, so this
        single override redirects both the raw and instructor paths.
        """
        from openai import AsyncOpenAI

        async_client = AsyncOpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=self._get_api_key(),
            default_headers=self._attribution_headers(),
        )
        return async_client

    def _get_api_key(self) -> str:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable not set.")
        return api_key

    def _attribution_headers(self) -> dict[str, str]:
        """Best-effort OpenRouter leaderboard attribution (env-overridable)."""
        headers = {
            "X-OpenRouter-Title": os.getenv("OPENROUTER_APP_TITLE", "conduit"),
        }
        site_url = os.getenv("OPENROUTER_SITE_URL")
        if site_url:
            headers["HTTP-Referer"] = site_url
        return headers

    @override
    def _convert_request(self, request: GenerationRequest) -> OpenAIPayload:
        """
        Map the conduit model name to an OpenRouter slug (unknown names pass
        through verbatim) and send max_tokens (the OpenRouter-documented
        field) instead of max_completion_tokens (OpenAI's gpt-6 field).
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

        parallel_tool_calls = request.options.parallel_tool_calls if tools else None
        final_tools = tools if tools else None

        openrouter_model = self.CONDUIT_TO_OPENROUTER.get(
            request.params.model, request.params.model
        )

        payload = OpenAIPayload(
            model=openrouter_model,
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
        OpenRouter's chat endpoint serves text and structured responses only;
        image / audio / transcription raise instead of failing opaquely upstream.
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
```

Notes:
- Import order mirrors `openai/client.py` (first-party conduit imports, then stdlib) — matches the parent's lint-clean style.
- No `__init__.py` in `openrouter/` (matches sibling sub-packages).
- `async_client`/`_get_api_key` are deliberately NOT `@override`-decorated (the parent doesn't decorate them); `_convert_request`/`query` are (the parent does).

- [x] Step 5: Run tests to verify they pass

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k openrouter`
Expected: PASS — `14 passed` (11 test functions; the output-type test is parametrized ×3).

- [x] Step 6: Lint the new file

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run ruff check src/conduit/core/clients/openrouter/client.py`
Expected: `All checks passed!` (Do NOT run/fix lint on `openai/client.py` — its 3 findings are pre-existing and out of scope.)

- [x] Step 7: Commit

Run:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && git add src/conduit/core/clients/openrouter/client.py tests/fixtures/openrouter_text.json tests/test_clients.py && git commit -m "feat(openrouter): add OpenRouterClient with unit tests"
```

Expected: commit created; `git status --short` shows only `aliases.json` (user's) and `.sdd/openrouter-client/` (untracked) as remaining.

---

## Task 2: Model registry wiring + wiring tests

**Files:**
- Modify: `src/conduit/core/model/models/models.json` (add `openrouter` block)
- Modify: `src/conduit/core/model/models/provider.py` (add `"openrouter"` to the `Provider` Literal)
- Modify: `src/conduit/core/model/models/providers.jsonl` (append one row)
- Modify: `src/conduit/core/model/models/modelstore.py` (`get_client` dispatch chain)
- Modify: `tests/test_clients.py` (append 5 wiring tests to the OpenRouter section, at EOF)

**Interfaces:**
- Consumes: `OpenRouterClient` (Task 1), `ModelStore` (`models`, `identify_provider`, `validate_model`, `get_client`, `list_providers`), `ProviderStore.get_all_providers` (reads providers.jsonl).
- Produces: `openrouter:mimo-v2.5` resolvable across the registry (Task 3's live tests call `ModelStore.get_client("openrouter:mimo-v2.5", "sdk")`); `models` (no flag) renders an `OPENROUTER` header (Task 4).

- [ ] Step 1: Append the failing wiring tests

Append exactly this to the END of `tests/test_clients.py`:

```python


def test_openrouter_models_json_block():
    """models.json has an openrouter block with the MiMo conduit name (AC12)."""
    models = ModelStore.models()
    assert models["openrouter"] == ["openrouter:mimo-v2.5"]


def test_openrouter_identify_provider():
    """openrouter:mimo-v2.5 identifies as the openrouter provider (AC3)."""
    assert ModelStore.identify_provider("openrouter:mimo-v2.5") == "openrouter"


def test_openrouter_validate_model():
    """
    Real (unmocked) validate_model accepts the openrouter name (AC4).
    The autouse conftest fixture mocks ModelStore.validate_model to pass
    through, so call the real classmethod implementation directly.
    """
    real_validate = ModelStore.__dict__["validate_model"].__func__
    assert real_validate(ModelStore, "openrouter:mimo-v2.5") == (
        "openrouter:mimo-v2.5"
    )


def test_openrouter_modelstore_get_client():
    """get_client dispatches the openrouter name to OpenRouterClient (AC2)."""
    client = ModelStore.get_client("openrouter:mimo-v2.5", "sdk")
    assert isinstance(client, OpenRouterClient)


def test_openrouter_in_list_providers():
    """openrouter is a registered provider (models -p gate; AC13 pre-req)."""
    assert "openrouter" in ModelStore.list_providers()
```

Then verify:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && .venv/bin/python -c "import ast; ast.parse(open('tests/test_clients.py').read()); print('parses OK')" && grep -c "def test_openrouter_" tests/test_clients.py
```

Expected: `parses OK` and `16`

- [ ] Step 2: Run tests to verify the new ones fail

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k openrouter`
Expected: FAIL — `1 failed, 14 passed`. Addopts include `-x`, so execution stops at the first failure: `test_openrouter_models_json_block` fails with `KeyError: 'openrouter'` (tests run in file order — all 14 Task 1 tests pass first).

The remaining 4 new tests also fail (each for its own reason):
- `test_openrouter_identify_provider` — returns `"ollama"` (the unknown-model fallback)
- `test_openrouter_validate_model` — real `validate_model` raises `ValueError` (model not supported yet)
- `test_openrouter_modelstore_get_client` — `KeyError: 'openrouter'` in `get_client`
- `test_openrouter_in_list_providers` — `"openrouter" not in [...]`

To see all 5 failures at once (optional): add `--maxfail=10` to the command.

- [ ] Step 3: Implement the four wiring edits

Run this single script (all four edits, with anchors + JSON validation):

```bash
cd /home/fishhouses/Brian_Code/conduit-project && .venv/bin/python - <<'PYEOF'
import json
from pathlib import Path

# 1) models.json: add the openrouter block after the openai block
p = Path("src/conduit/core/model/models/models.json")
src = p.read_text()
old = (
    '    "gpt-audio-1.5",\n'
    '    "gpt-transcribe"\n'
    '  ]\n'
    '}'
)
new = (
    '    "gpt-audio-1.5",\n'
    '    "gpt-transcribe"\n'
    '  ],\n'
    '  "openrouter": [\n'
    '    "openrouter:mimo-v2.5"\n'
    '  ]\n'
    '}'
)
assert old in src, "models.json anchor not found"
assert '"openrouter"' not in src, "openrouter already in models.json"
src = src.replace(old, new)
p.write_text(src)
json.loads(p.read_text())  # must still be valid JSON
print("1) models.json updated")

# 2) provider.py: add "openrouter" to the Provider Literal
p = Path("src/conduit/core/model/models/provider.py")
src = p.read_text()
old = 'Provider = Literal["openai", "ollama", "anthropic", "google", "perplexity", "mistral", "llamacpp"]'
new = 'Provider = Literal["openai", "ollama", "anthropic", "google", "perplexity", "mistral", "llamacpp", "openrouter"]'
assert old in src, "provider.py anchor not found"
src = src.replace(old, new)
p.write_text(src)
print("2) provider.py updated")

# 3) providers.jsonl: append the openrouter row
p = Path("src/conduit/core/model/models/providers.jsonl")
src = p.read_text()
line = '{"provider":"openrouter","temperature_range":[0.0,2.0]}'
assert line not in src.splitlines(), "openrouter row already in providers.jsonl"
if not src.endswith("\n"):
    src += "\n"
src += line + "\n"
p.write_text(src)
for row in src.splitlines():
    if row.strip():
        json.loads(row)  # every row must stay valid JSON
print("3) providers.jsonl updated")

# 4) modelstore.py get_client: openrouter branch before the Ollama fallthrough
p = Path("src/conduit/core/model/models/modelstore.py")
src = p.read_text()
old = (
    '        elif model_name in model_list["openai"]:\n'
    '            from conduit.core.clients.openai.client import OpenAIClient\n'
    '\n'
    '            return OpenAIClient()\n'
    '        else:'
)
new = (
    '        elif model_name in model_list["openai"]:\n'
    '            from conduit.core.clients.openai.client import OpenAIClient\n'
    '\n'
    '            return OpenAIClient()\n'
    '        elif model_name in model_list["openrouter"]:\n'
    '            from conduit.core.clients.openrouter.client import OpenRouterClient\n'
    '\n'
    '            return OpenRouterClient()\n'
    '        else:'
)
assert old in src, "modelstore.py get_client anchor not found"
assert "openrouter" not in src, "openrouter already in modelstore.py"
src = src.replace(old, new)
p.write_text(src)
print("4) modelstore.py updated")
PYEOF
```

Expected: `1) models.json updated` … `4) modelstore.py updated`

- [ ] Step 4: Run tests to verify they pass

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k openrouter`
Expected: PASS — `19 passed`.

- [ ] Step 5: Regression check on model-store-adjacent suites

The models.json / providers.jsonl / Provider-Literal changes touch shared data. Run the suites that exercise them (all mock-based, no keys/Postgres needed):

```bash
cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/storage/test_modelspec_repository.py tests/cli/test_models_commands.py -q
```

Expected: PASS (all green). `test_modelspec_repository.py::test_modelstore_update_is_idempotent` reads `ModelStore.list_models()` dynamically, so the new model name doesn't break it; `test_models_commands.py` mocks `list_providers`.

- [ ] Step 6: Commit

Run:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && git add src/conduit/core/model/models/models.json src/conduit/core/model/models/provider.py src/conduit/core/model/models/providers.jsonl src/conduit/core/model/models/modelstore.py tests/test_clients.py && git commit -m "feat(openrouter): register openrouter:mimo-v2.5 in the model registry"
```

Expected: commit created.

---

## Task 3: Live smoke tests + full scoped verification

**Files:**
- Modify: `tests/test_clients.py` (append 2 skipif live tests at EOF)

**Interfaces:**
- Consumes: `OPENROUTER_LIVE_KEY_SET`, `make_openrouter_request`, `Frog`, `ModelStore.get_client`, `OpenRouterClient` (Tasks 1–2).
- Produces: acceptance evidence for AC1 (client-level), AC11, AC14.

- [ ] Step 1: Append the live smoke tests

Append exactly this to the END of `tests/test_clients.py`:

```python


@pytest.mark.skipif(
    not OPENROUTER_LIVE_KEY_SET, reason="OPENROUTER_API_KEY not set"
)
@pytest.mark.asyncio
async def test_openrouter_live_text():
    """LIVE (1 call, ~cents): text query via OpenRouter returns content (AC1)."""
    client = ModelStore.get_client("openrouter:mimo-v2.5", "sdk")
    assert isinstance(client, OpenRouterClient)
    request = make_openrouter_request(
        messages=[UserMessage(content="Reply with exactly: openrouter-ok")]
    )
    result = await client.query(request)
    assert isinstance(result, GenerationResponse)
    assert isinstance(result.message.content, str)
    assert result.message.content.strip() == "openrouter-ok"
    # OpenRouter reports the served slug (may carry a date suffix).
    assert result.metadata.model_slug.startswith("xiaomi/mimo")


@pytest.mark.skipif(
    not OPENROUTER_LIVE_KEY_SET, reason="OPENROUTER_API_KEY not set"
)
@pytest.mark.asyncio
async def test_openrouter_live_structured():
    """LIVE (1 call, ~cents): structured query returns a parsed Frog (AC11)."""
    client = OpenRouterClient()
    request = make_openrouter_request(
        messages=[
            UserMessage(content="Create a frog to delight me.")
        ],
        response_model=Frog,
        output_type="structured_response",
    )
    result = await client.query(request)
    assert isinstance(result.message.parsed, Frog)
    assert isinstance(result.message.parsed.name, str)
```

- [ ] Step 2: Run the OpenRouter-scoped suite

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k openrouter`

Expected (no `OPENROUTER_API_KEY` in the environment): `19 passed, 2 skipped`.
Expected (with a real `OPENROUTER_API_KEY`): `21 passed` — the two live tests each make one real call (total cost ~cents; MiMo ~$0.119/M input).

**Deviation gate:** if `test_openrouter_live_structured` FAILS on a real call (e.g. instructor's default mode incompatible with MiMo), STOP and report exactly what failed and what you tried. The spec's fix — pinning an `instructor.Mode` in an `instructor_client` override — is a design change outside this plan and needs a spec-level decision.

- [ ] Step 3: AC14 — full scoped suite + regression suites

Run all three; every one must be green:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "openrouter or modelstore or models_json or perplexity_models"
```

```bash
cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/storage/test_modelspec_repository.py -q
```

```bash
cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/cli/test_models_commands.py -q
```

Expected: PASS on all three (live tests skip without the key).

- [ ] Step 4: Commit

Run:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && git add tests/test_clients.py && git commit -m "test(openrouter): add live smoke tests and scoped verification"
```

Expected: commit created.

---

## Task 4: Operational verification — CLI surface + ModelSpec seed (AC1, AC13)

No code changes in this task — manual verification only. Steps 2–4 need Postgres reachable and `PERPLEXITY_API_KEY` set (ModelSpec generation calls Perplexity); step 5 needs `OPENROUTER_API_KEY`. If credentials/VPN aren't available, record which step was deferred — the spec (AC13) explicitly allows post-deploy verification.

**Files:** none (Postgres `ModelSpec` table only).

- [ ] Step 1: `conduit models` renders the OPENROUTER header (no key needed — driven by models.json)

Run: `cd /home/fishhouses/Brian_Code/conduit-project && conduit models`
Expected: a bold `OPENROUTER` header with `openrouter:mimo-v2.5` listed under it.

- [ ] Step 2: One-time ModelSpec seed (AC13 pre-req)

Run: `cd /home/fishhouses/Brian_Code/conduit-project && conduit update modelstore`
Expected: `Created ModelSpec for openrouter:mimo-v2.5` (exactly once; on a re-run: `Model specifications are consistent with models.json. No update needed.`).

- [ ] Step 3: `models -p openrouter` lists the model (AC13)

Run: `cd /home/fishhouses/Brian_Code/conduit-project && conduit models -p openrouter`
Expected: prints `openrouter:mimo-v2.5` (and no `BadParameter` — the providers.jsonl row makes `-p` accept `openrouter`).

- [ ] Step 4: `models -m` shows the capability card

Run: `cd /home/fishhouses/Brian_Code/conduit-project && conduit models -m openrouter:mimo-v2.5`
Expected: the Rich capability card for the model (description, context window, capability flags — generated by the Perplexity call in Step 2).

- [ ] Step 5: AC1 — CLI query prints the sentinel

Run: `cd /home/fishhouses/Brian_Code/conduit-project && conduit query --raw --model openrouter:mimo-v2.5 "Reply with exactly: openrouter-ok"`
Expected: prints `openrouter-ok`.

- [ ] Step 6: Final state check (no commit — nothing to stage)

Run: `cd /home/fishhouses/Brian_Code/conduit-project && git status --short && git log --oneline -4`
Expected: only `aliases.json` (user's) and `.sdd/openrouter-client/` untracked; the three openrouter commits present on top.

**After this task:** update `project.yaml` → `phase: DONE`, fill `created`/`updated`, commit the `.sdd/openrouter-client/` directory (plan + yaml + spec) as `sdd: complete openrouter-client (spec, plan, project.yaml)`.

---

## Acceptance-criteria traceability

| AC | Where |
|----|-------|
| 1 (CLI sentinel) | Task 4 Step 5 (live); Task 3 `test_openrouter_live_text` (client-level) |
| 2 (get_client) | Task 2 `test_openrouter_modelstore_get_client` |
| 3 (identify_provider) | Task 2 `test_openrouter_identify_provider` |
| 4 (validate_model) | Task 2 `test_openrouter_validate_model` |
| 5 (slug mapping) | Task 1 `test_openrouter_convert_request_slug_mapping` + wire assertion in `test_openrouter_mock_text_path` |
| 6 (max_tokens, not max_completion_tokens) | Task 1 `test_openrouter_convert_request_max_tokens` + wire assertion in `test_openrouter_mock_text_path` |
| 7 (temp/top_p/tools) | Task 1 `test_openrouter_convert_request_temp_top_p_passthrough`, `test_openrouter_convert_request_tools`, `test_openrouter_convert_request_no_tools_by_default` |
| 8 (image/audio/transcription raise) | Task 1 `test_openrouter_query_rejects_unsupported_output_types` (×3) |
| 9 (lazy init / missing-key ValueError) | Task 1 `test_openrouter_construction_is_lazy_without_key`, `test_openrouter_async_client_missing_key_raises` |
| 10 (base_url + X-OpenRouter-Title) | Task 1 `test_openrouter_async_client_base_url_and_title_header`, `test_openrouter_attribution_headers_env_overrides`, wire assertions in `test_openrouter_mock_text_path` |
| 11 (structured → parsed model) | Task 3 `test_openrouter_live_structured` (live, skipif) |
| 12 (models() openrouter block) | Task 2 `test_openrouter_models_json_block`; Task 4 Step 1 |
| 13 (models -p after ModelSpec seed) | Task 2 `test_openrouter_in_list_providers` (gate) + Task 4 Steps 2–4 (live/operational) |
| 14 (scoped suite green) | Task 3 Steps 2–3 |
