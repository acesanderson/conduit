# Plan: alphablue-client

> **Goal:** Add an `AlphablueClient` so `conduit query --model alphablue:alphablue` (and the Python API) can reach the local GPU model through the LiteLLM proxy at `http://172.16.0.2:8086/v1`.
> **Architecture:** `AlphablueClient(OpenAIClient)` overrides only the transport (`async_client`: base_url + dummy auth — which also redirects the inherited `instructor_client`), the request builder (conduit-name → wire-ID map, `max_tokens` instead of `max_completion_tokens`), the output-type dispatch (text + structured_response only), and `discover_models` (raises `NotImplementedError`). Four wiring edits: `models.json`, `provider.py` (Provider Literal), `providers.jsonl`, and the `get_client` chain in `modelstore.py`. Mirrors the shipped `openrouter-client`.
> **Tech Stack:** Python 3.12, OpenAI Python SDK 1.109.1 (`AsyncOpenAI` with `http_client` injection for the mock-transport test — verified working in this venv on 2026-10-19), instructor 1.12.0 (inherited, default `Mode.TOOLS`), Pydantic v2, pytest (`asyncio_mode=auto`, addopts `-v -s --tb=short --no-header --showlocals --pdb -x`), uv, ruff.

## Global Constraints

- **Repo:** `/home/fishhouses/Brian_Code/conduit-project`, git branch `main` (verified 2026-10-19; do NOT create branches). Commit after every code task.
- **Dirty-file guard:** `src/conduit/core/model/models/aliases.json` is the user's dirty file (`git status` shows `MM` — verified 2026-10-19). **Never stage or modify it.** Stage only the files listed in each task's commit step. `.sdd/alphablue-client/` is untracked and is NOT staged by any task.
- **Commands:** every command runs from the repo root: `cd /home/fishhouses/Brian_Code/conduit-project && ...`.
- **Test command pattern:** `uv run pytest tests/test_clients.py -k alphablue`. **Always scope with `-k`** (or node ids): the unscoped file contains other providers' live tests that fail without API keys / reachable backends and are out of scope for this project.
- **pdb note:** pytest addopts include `--pdb -x`. A failing test drops into pdb; in a non-interactive shell pdb exits on EOF and pytest still prints the `FAILED` summary — red steps do NOT hang (same behavior verified for the openrouter plan).
- **Live calls:** none in Tasks 1–2 (all in-memory / pure units). Live tests live in Task 3 and are `skipif` on a short-timeout `GET /v1/models` reachability probe (computed once at collection time — see note below). Local inference is free.
- **Collection-time probe:** `tests/test_clients.py` gains a module-level `ALPHABLUE_LIVE_REACHABLE = _alphablue_probe()` (a single synchronous `httpx.get("http://172.16.0.2:8086/v1/models", timeout=2.0)`). Collecting the file therefore makes one LAN `GET`. On a down host this is a fast connection-refused (probe → `False` → live tests skip); on a reachable host it returns quickly (probe → `True` → live tests run). This is the spec-mandated skipif mechanism and is never a CI gate.
- **Autouse conftest fixture:** `tests/conftest.py::mock_model_store_validation` mocks `ModelStore.validate_model` to pass through for every test. A test that must exercise the *real* `validate_model` must call the real implementation directly (see Task 2, `test_alphablue_validate_model`).
- **Do not modify:** `OpenAIClient` or any other existing client, `OpenAIPayload`, domain types (`GenerationRequest`, `GenerationResult`, `AssistantMessage`, `ResponseMetadata`), `aliases.json`, other provider blocks in `models.json`.
- **No `__init__.py`** for `src/conduit/core/clients/alphablue/` — match the sibling client sub-packages (openai/, perplexity/, openrouter/ have none).
- **Ruff:** `uv run ruff check <new file>`; line-length 88 is a style target (E501 not enforced; the parent `openai/client.py` itself has 3 pre-existing findings — do NOT fix them).
- **Pydantic v2 only.** No v1 `schema()`/`parse_obj()`, no `Field(const=True)`.
- **Known deviation risks (report, don't silently work around):**
  1. **LiteLLM 500 (known, in-flight operational issue):** multiple agents share the endpoint; `POST /chat/completions` through `172.16.0.2:8086` intermittently returns `litellm.InternalServerError` even while `GET /v1/models` is healthy. The live tests must treat probe-failure as SKIP and reachable-but-500 as FAIL (deliberately surfacing the issue). Never weaken a live assertion to make it pass while the 500s persist.
  2. **Thinking-model empty content (observed live 2026-10-19):** with a tiny `max_tokens` budget the current Qwen3-class backend returns empty `content` (budget consumed by `reasoning_content`). Live tests therefore set `max_tokens=2048` (the CLI default) and assert **non-empty** content, not an exact sentinel string. Do not parse `reasoning_content`.
  3. **Instructor TOOLS mode on a local model:** the inherited structured path assumes `tool_calls` in the completion (instructor 1.12.0 default `Mode.TOOLS`). Qwen3 27B has strong function-calling. If Task 3's live structured test FAILS on local tool-calling, STOP and report — the spec's fix (override `instructor_client` with `mode=instructor.Mode.JSON` + a LlamaCpp-style `_generate_structured_response`) is a design change outside this plan.
  4. If `make_alphablue_mock_client`'s `http_client` injection fails at runtime, drop that ONE test (keep the pure `_convert_request` units) and report the deviation — spec fallback: pure units + live smoke.

---

## Task 1: `AlphablueClient` + pure unit tests

**Files:**
- Create: `src/conduit/core/clients/alphablue/client.py`
- Create: `tests/fixtures/alphablue_text.json`
- Modify: `tests/test_clients.py` (top-level import + new Alphablue section appended at EOF)

**Interfaces:**
- Consumes: `OpenAIClient` (`src/conduit/core/clients/openai/client.py` — parent class; note `discover_models` is a **sync** method pointing at the default OpenAI base URL — the landmine we override), `OpenAIPayload` (has both `max_tokens` and `max_completion_tokens` fields), `convert_tool_to_openai`, `GenerationRequest`/`GenerationParams`/`ConduitOptions`, existing test-file constants (`PPLX_FIXTURES_DIR` at ~line 869, `Frog` at ~line 60, `UserMessage`, `StopReason`, `json`, `os`, `httpx`, `pytest`).
- Produces (all in `tests/test_clients.py`, used by Tasks 2–3):
  - Top-level import `AlphablueClient`
  - `ALPHABLUE_LIVE_REACHABLE: bool` (Task 3 skipif gate)
  - `_alphablue_probe(timeout) -> bool`
  - `alphablue_env` pytest fixture (clears `ALPHABLUE_API_KEY` so the dummy-key default applies)
  - `load_alphablue_fixture(name: str) -> dict`
  - `make_alphablue_request(model="alphablue:alphablue", messages=None, response_model=None, output_type="text", stream=False, temperature=None, top_p=None, max_tokens=None, tool_registry=None) -> GenerationRequest` (Task 3)
  - `make_alphablue_mock_client(fixture: dict) -> tuple[AlphablueClient, dict]`

- [ ] Step 1: Create the response fixture

Create `tests/fixtures/alphablue_text.json` with exactly:

```json
{
  "id": "gen-alphablue-mock-1",
  "object": "chat.completion",
  "created": 1760000000,
  "model": "alphablue",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "alphablue-ok"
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

This is a valid OpenAI-spec chat completion (shape verified against openai SDK 1.109.1 in this venv, 2026-10-19, over an in-memory `httpx.MockTransport`).

- [ ] Step 2: Add the failing tests

2a. Add the top-level import. Run:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && .venv/bin/python - <<'PYEOF'
from pathlib import Path

p = Path("tests/test_clients.py")
src = p.read_text()

old_import = "from conduit.core.clients.openrouter.client import OpenRouterClient\n"
new_import = (
    "from conduit.core.clients.openrouter.client import OpenRouterClient\n"
    "from conduit.core.clients.alphablue.client import AlphablueClient\n"
)
assert old_import in src, "import anchor not found"
assert "alphablue.client" not in src, "import already added"
src = src.replace(old_import, new_import)
p.write_text(src)
print("import added")
PYEOF
```

Expected: `import added`

2b. Append the Alphablue section to the END of `tests/test_clients.py` (after the last line `assert isinstance(result.message.parsed.name, str)`), separated from the preceding content by two blank lines (matching the file's section style), with exactly this content:

```python
####################
# Alphablue Fixtures
####################


def _alphablue_probe(timeout: float = 2.0) -> bool:
    """
    True if the LiteLLM proxy is reachable (any HTTP response, including 500);
    False on connection error / timeout (host down). A reachable-but-500
    endpoint counts as reachable — the live tests then FAIL deliberately to
    surface the known LiteLLM 500 issue (spec: never weaken the assertion).
    """
    try:
        httpx.get("http://172.16.0.2:8086/v1/models", timeout=timeout)
        return True
    except httpx.HTTPError:
        return False


# Computed once at collection time. A down host is a fast connection-refused
# (skip); a reachable host returns quickly (run the live tests).
ALPHABLUE_LIVE_REACHABLE = _alphablue_probe()


@pytest.fixture
def alphablue_env(monkeypatch):
    """Clear ALPHABLUE_API_KEY so the client's dummy-key default ('not-needed') applies."""
    monkeypatch.delenv("ALPHABLUE_API_KEY", raising=False)


def load_alphablue_fixture(name: str) -> dict:
    """Load an Alphablue (OpenAI-spec) response fixture from tests/fixtures/."""
    with open(PPLX_FIXTURES_DIR / name) as f:
        return json.load(f)


def make_alphablue_request(
    model: str = "alphablue:alphablue",
    messages: list | None = None,
    response_model=None,
    output_type: str = "text",
    stream: bool = False,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    tool_registry=None,
) -> GenerationRequest:
    """Build a GenerationRequest for Alphablue unit tests."""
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


def make_alphablue_mock_client(
    fixture: dict,
) -> tuple[AlphablueClient, dict]:
    """
    AlphablueClient wired to an in-memory httpx transport that returns
    `fixture` (an OpenAI-spec chat completion). Captured request details land
    in the returned dict. Pre-seeding the instance dict bypasses the
    async_client cached_property. (No attribution headers — LAN endpoint.)
    """
    from openai import AsyncOpenAI

    client = AlphablueClient()
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request"] = request
        return httpx.Response(200, json=fixture)

    client.__dict__["async_client"] = AsyncOpenAI(
        api_key="not-needed",
        base_url="http://172.16.0.2:8086/v1",
        http_client=httpx.AsyncClient(
            base_url="http://172.16.0.2:8086/v1",
            transport=httpx.MockTransport(handler),
        ),
    )
    return client, captured


####################
# Alphablue Tests
####################


def test_alphablue_convert_request_mapping(alphablue_env):
    """alphablue:alphablue maps to the 'alphablue' wire ID (AC5)."""
    client = AlphablueClient()
    request = make_alphablue_request()
    payload = client._convert_request(request)
    assert payload.model == "alphablue"


def test_alphablue_convert_request_unknown_name_passthrough(alphablue_env):
    """Conduit names not in the map pass through verbatim (router nature, AC5)."""
    client = AlphablueClient()
    request = make_alphablue_request(model="alphablue:some-future-group")
    payload = client._convert_request(request)
    assert payload.model == "alphablue:some-future-group"


def test_alphablue_convert_request_max_tokens(alphablue_env):
    """max_tokens is set from params; max_completion_tokens stays None (AC6)."""
    client = AlphablueClient()
    request = make_alphablue_request(max_tokens=64)
    payload = client._convert_request(request)
    assert payload.max_tokens == 64
    assert payload.max_completion_tokens is None


def test_alphablue_convert_request_temp_top_p_passthrough(alphablue_env):
    """temperature and top_p pass through to the payload (AC7)."""
    client = AlphablueClient()
    request = make_alphablue_request(temperature=0.3, top_p=0.9)
    payload = client._convert_request(request)
    assert payload.temperature == 0.3
    assert payload.top_p == 0.9


def test_alphablue_convert_request_tools(alphablue_env):
    """A populated tool_registry yields tools and parallel_tool_calls (AC7)."""
    from typing import Annotated
    from conduit.capabilities.tools.registry import ToolRegistry

    async def get_weather(city: Annotated[str, "The city to look up"]) -> str:
        """Get the current weather for a city."""
        return "sunny"

    # PEP 563 (module-level `from __future__ import annotations`) stores
    # annotations as strings; Tool validation reads raw annotations, so
    # materialize the real Annotated type for this test-local function.
    get_weather.__annotations__ = {"city": Annotated[str, "The city to look up"]}

    registry = ToolRegistry()
    registry.register_function(get_weather)

    client = AlphablueClient()
    request = make_alphablue_request(tool_registry=registry)
    payload = client._convert_request(request)
    assert payload.tools is not None
    assert len(payload.tools) == 1
    assert payload.tools[0]["function"]["name"] == "get_weather"
    assert payload.parallel_tool_calls is True


def test_alphablue_convert_request_no_tools_by_default(alphablue_env):
    """No tool_registry: tools is None and parallel_tool_calls is None."""
    client = AlphablueClient()
    request = make_alphablue_request()
    payload = client._convert_request(request)
    assert payload.tools is None
    assert payload.parallel_tool_calls is None


@pytest.mark.parametrize("output_type", ["image", "audio", "transcription"])
async def test_alphablue_query_rejects_unsupported_output_types(
    alphablue_env, output_type
):
    """image / audio / transcription raise ValueError (AC8)."""
    client = AlphablueClient()
    request = make_alphablue_request(output_type=output_type)
    with pytest.raises(ValueError, match="Unsupported output type"):
        await client.query(request)


def test_alphablue_construction_is_lazy_without_key(alphablue_env):
    """AlphablueClient() constructs with no ALPHABLUE_API_KEY set (AC9)."""
    client = AlphablueClient()
    assert isinstance(client, AlphablueClient)


def test_alphablue_async_client_no_key_succeeds_with_dummy(alphablue_env):
    """
    async_client with no ALPHABLUE_API_KEY succeeds — the LAN endpoint uses a
    dummy key, so there is NO missing-key error (unlike cloud clients, AC9).
    """
    client = AlphablueClient()
    async_client = client.async_client  # must NOT raise
    assert async_client.api_key == "not-needed"


def test_alphablue_async_client_base_url(alphablue_env):
    """base_url points at the LiteLLM proxy (AC10)."""
    client = AlphablueClient()
    async_client = client.async_client
    # str(base_url) carries a trailing slash on this SDK version — strip it.
    assert str(async_client.base_url).rstrip("/") == "http://172.16.0.2:8086/v1"


def test_alphablue_api_key_env_override(alphablue_env, monkeypatch):
    """A set ALPHABLUE_API_KEY is used (enables a future LiteLLM key, AC11)."""
    monkeypatch.setenv("ALPHABLUE_API_KEY", "xyz")
    client = AlphablueClient()
    assert client.async_client.api_key == "xyz"


def test_alphablue_discover_models_raises(alphablue_env):
    """discover_models raises NotImplementedError (single pinned group, AC12)."""
    client = AlphablueClient()
    with pytest.raises(NotImplementedError):
        client.discover_models()


@pytest.mark.asyncio
async def test_alphablue_mock_text_path(alphablue_env):
    """
    Text path over an in-memory transport: the wire body carries the wire ID
    'alphablue' and max_tokens (not max_completion_tokens); the dummy auth
    header rides along; the response parses into a GenerationResponse.
    """
    fixture = load_alphablue_fixture("alphablue_text.json")
    client, captured = make_alphablue_mock_client(fixture)
    request = make_alphablue_request(max_tokens=64)
    result = await client.query(request)

    assert isinstance(result, GenerationResponse)
    assert result.message.content == "alphablue-ok"
    assert result.metadata.model_slug == "alphablue"
    assert result.metadata.input_tokens == 10
    assert result.metadata.output_tokens == 5
    assert result.metadata.stop_reason == StopReason.STOP

    body = json.loads(captured["request"].content)
    assert str(captured["request"].url) == (
        "http://172.16.0.2:8086/v1/chat/completions"
    )
    assert body["model"] == "alphablue"
    assert body["max_tokens"] == 64
    assert "max_completion_tokens" not in body
    assert captured["request"].headers["Authorization"] == "Bearer not-needed"
```

Then verify the file still parses and the section landed:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && .venv/bin/python -c "import ast; ast.parse(open('tests/test_clients.py').read()); print('parses OK')" && grep -c "def test_alphablue_" tests/test_clients.py
```

Expected: `parses OK` and `13`

- [ ] Step 3: Run tests to verify they fail

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k alphablue`

Expected: FAIL — a collection error containing `ModuleNotFoundError: No module named 'conduit.core.clients.alphablue'` (the new top-level import fails because `client.py` doesn't exist yet). Non-zero exit.

- [ ] Step 4: Implement the client

Create `src/conduit/core/clients/alphablue/client.py` with exactly:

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

Notes:
- Import order mirrors `openrouter/client.py` (first-party conduit imports, then stdlib) — matches the parent's lint-clean style.
- No `__init__.py` in `alphablue/` (matches sibling sub-packages).
- `async_client`/`_get_api_key` are deliberately NOT `@override`-decorated (the parent doesn't decorate them); `_convert_request`/`query`/`discover_models` ARE (they override existing parent methods).
- No `default_headers` on `async_client` (no attribution — LAN endpoint); no `_attribution_headers` method at all.

- [ ] Step 5: Run tests to verify they pass

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k alphablue`

Expected: PASS — `15 passed` (13 test functions; the output-type test is parametrized ×3). The live tests are not yet present (added in Task 3).

- [ ] Step 6: Lint the new file

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run ruff check src/conduit/core/clients/alphablue/client.py`

Expected: `All checks passed!` (Do NOT run/fix lint on `openai/client.py` — its 3 findings are pre-existing and out of scope.)

- [ ] Step 7: Commit

Run:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && git add src/conduit/core/clients/alphablue/client.py tests/fixtures/alphablue_text.json tests/test_clients.py && git commit -m "feat(alphablue): add AlphablueClient with unit tests"
```

Expected: commit created; `git status --short` shows only `aliases.json` (user's, `MM`) and `.sdd/alphablue-client/` (untracked) as remaining.

---

## Task 2: Model registry wiring + wiring tests

**Files:**
- Modify: `src/conduit/core/model/models/models.json` (add `alphablue` block)
- Modify: `src/conduit/core/model/models/provider.py` (add `"alphablue"` to the `Provider` Literal)
- Modify: `src/conduit/core/model/models/providers.jsonl` (append one row)
- Modify: `src/conduit/core/model/models/modelstore.py` (`get_client` dispatch chain)
- Modify: `tests/test_clients.py` (append 5 wiring tests + a real-validate-model snapshot to the Alphablue section, at EOF)

**Interfaces:**
- Consumes: `AlphablueClient` (Task 1), `ModelStore` (`models`, `identify_provider`, `validate_model`, `get_client`, `list_providers`), `ProviderStore.get_all_providers` (reads providers.jsonl).
- Produces: `alphablue:alphablue` resolvable across the registry (Task 3's live tests call `ModelStore.get_client("alphablue:alphablue", "sdk")`); `models` (no flag) renders an `ALPHABLUE` header (Task 4).

- [ ] Step 1: Append the failing wiring tests

Append exactly this to the END of `tests/test_clients.py`:

```python
def test_alphablue_models_json_block():
    """models.json has an alphablue block with the conduit name (AC14)."""
    models = ModelStore.models()
    assert models["alphablue"] == ["alphablue:alphablue"]


def test_alphablue_identify_provider():
    """alphablue:alphablue identifies as the alphablue provider (AC3)."""
    assert ModelStore.identify_provider("alphablue:alphablue") == "alphablue"


# Snapshot of the real (unpatched) validate_model classmethod, taken at
# import time — the autouse mock_model_store_validation fixture replaces the
# class attribute with a MagicMock for the duration of each test.
_AB_REAL_VALIDATE_MODEL = ModelStore.__dict__["validate_model"].__func__


def test_alphablue_validate_model():
    """
    Real (unmocked) validate_model accepts the alphablue name (AC4).
    The autouse conftest fixture mocks ModelStore.validate_model to pass
    through, so call the real classmethod implementation directly.
    """
    assert _AB_REAL_VALIDATE_MODEL(ModelStore, "alphablue:alphablue") == (
        "alphablue:alphablue"
    )


def test_alphablue_modelstore_get_client():
    """get_client dispatches the alphablue name to AlphablueClient (AC2)."""
    client = ModelStore.get_client("alphablue:alphablue", "sdk")
    assert isinstance(client, AlphablueClient)


def test_alphablue_in_list_providers():
    """alphablue is a registered provider (models -p gate; AC16 pre-req, AC15)."""
    assert "alphablue" in ModelStore.list_providers()
```

Then verify:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && .venv/bin/python -c "import ast; ast.parse(open('tests/test_clients.py').read()); print('parses OK')" && grep -c "def test_alphablue_" tests/test_clients.py
```

Expected: `parses OK` and `18`

- [ ] Step 2: Run tests to verify the new ones fail

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k alphablue`

Expected: FAIL — `1 failed, 15 passed`. Addopts include `-x`, so execution stops at the first failure: `test_alphablue_models_json_block` fails with `KeyError: 'alphablue'` (tests run in file order — all 15 Task 1 tests pass first).

The remaining 4 new tests also fail (each for its own reason):
- `test_alphablue_identify_provider` — returns `"ollama"` (the unknown-model fallback)
- `test_alphablue_validate_model` — real `validate_model` raises `ValueError` (model not supported yet)
- `test_alphablue_modelstore_get_client` — `KeyError: 'alphablue'` in `get_client`
- `test_alphablue_in_list_providers` — `"alphablue" not in [...]`

To see all 5 failures at once (optional): add `--maxfail=10` to the command.

- [ ] Step 3: Implement the four wiring edits

Run this single script (all four edits, with anchors + JSON validation):

```bash
cd /home/fishhouses/Brian_Code/conduit-project && .venv/bin/python - <<'PYEOF'
import json
from pathlib import Path

# 1) models.json: add the alphablue block after the openrouter block
p = Path("src/conduit/core/model/models/models.json")
src = p.read_text()
old = (
    '  "openrouter": [\n'
    '    "openrouter:mimo-v2.5"\n'
    '  ]\n'
    '}'
)
new = (
    '  "openrouter": [\n'
    '    "openrouter:mimo-v2.5"\n'
    '  ],\n'
    '  "alphablue": [\n'
    '    "alphablue:alphablue"\n'
    '  ]\n'
    '}'
)
assert old in src, "models.json anchor not found"
assert '"alphablue"' not in src, "alphablue already in models.json"
src = src.replace(old, new)
p.write_text(src)
json.loads(p.read_text())  # must still be valid JSON
print("1) models.json updated")

# 2) provider.py: add "alphablue" to the Provider Literal
p = Path("src/conduit/core/model/models/provider.py")
src = p.read_text()
old = 'Provider = Literal["openai", "ollama", "anthropic", "google", "perplexity", "mistral", "llamacpp", "openrouter"]'
new = 'Provider = Literal["openai", "ollama", "anthropic", "google", "perplexity", "mistral", "llamacpp", "openrouter", "alphablue"]'
assert old in src, "provider.py anchor not found"
src = src.replace(old, new)
p.write_text(src)
print("2) provider.py updated")

# 3) providers.jsonl: append the alphablue row
p = Path("src/conduit/core/model/models/providers.jsonl")
src = p.read_text()
line = '{"provider":"alphablue","temperature_range":[0.0,2.0]}'
assert line not in src.splitlines(), "alphablue row already in providers.jsonl"
if not src.endswith("\n"):
    src += "\n"
src += line + "\n"
p.write_text(src)
for row in src.splitlines():
    if row.strip():
        json.loads(row)  # every row must stay valid JSON
print("3) providers.jsonl updated")

# 4) modelstore.py get_client: alphablue branch before the Ollama fallthrough
p = Path("src/conduit/core/model/models/modelstore.py")
src = p.read_text()
old = (
    '        elif model_name in model_list["openrouter"]:\n'
    '            from conduit.core.clients.openrouter.client import OpenRouterClient\n'
    '\n'
    '            return OpenRouterClient()\n'
    '        else:'
)
new = (
    '        elif model_name in model_list["openrouter"]:\n'
    '            from conduit.core.clients.openrouter.client import OpenRouterClient\n'
    '\n'
    '            return OpenRouterClient()\n'
    '        elif model_name in model_list["alphablue"]:\n'
    '            from conduit.core.clients.alphablue.client import AlphablueClient\n'
    '\n'
    '            return AlphablueClient()\n'
    '        else:'
)
assert old in src, "modelstore.py get_client anchor not found"
assert "alphablue" not in src, "alphablue already in modelstore.py"
src = src.replace(old, new)
p.write_text(src)
print("4) modelstore.py updated")
PYEOF
```

Expected: `1) models.json updated` … `4) modelstore.py updated`

- [ ] Step 4: Run tests to verify they pass

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k alphablue`

Expected: PASS — `20 passed`.

- [ ] Step 5: Regression check on model-store-adjacent suites

The models.json / providers.jsonl / Provider-Literal changes touch shared data. Run the suites that exercise them (all mock-based, no keys/Postgres needed):

```bash
cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/storage/test_modelspec_repository.py tests/cli/test_models_commands.py -q
```

Expected: PASS (all green). `test_modelspec_repository.py::test_modelstore_update_is_idempotent` reads `ModelStore.list_models()` dynamically, so the new model name doesn't break it; `test_models_commands.py` mocks `list_providers`.

- [ ] Step 6: Commit

Run:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && git add src/conduit/core/model/models/models.json src/conduit/core/model/models/provider.py src/conduit/core/model/models/providers.jsonl src/conduit/core/model/models/modelstore.py tests/test_clients.py && git commit -m "feat(alphablue): register alphablue:alphablue in the model registry"
```

Expected: commit created.

---

## Task 3: Live smoke tests + full scoped verification

**Files:**
- Modify: `tests/test_clients.py` (append 2 skipif live tests at EOF)

**Interfaces:**
- Consumes: `ALPHABLUE_LIVE_REACHABLE`, `make_alphablue_request`, `Frog`, `ModelStore.get_client`, `AlphablueClient` (Tasks 1–2).
- Produces: acceptance evidence for AC1 (client-level), AC13, AC18.

- [ ] Step 1: Append the live smoke tests

Append exactly this to the END of `tests/test_clients.py`:

```python
@pytest.mark.skipif(
    not ALPHABLUE_LIVE_REACHABLE, reason="alphablue LiteLLM proxy unreachable"
)
@pytest.mark.asyncio
async def test_alphablue_live_text():
    """
    LIVE (1 call, free): text query via the LiteLLM proxy returns non-empty
    content (AC1, client-level). A local thinking model may not follow the
    sentinel formatting, so we assert NON-EMPTY content (not the exact
    string) and use the CLI default max_tokens=2048 for budget. A
    reachable-but-500 endpoint FAILS here deliberately (known LiteLLM issue).
    """
    client = ModelStore.get_client("alphablue:alphablue", "sdk")
    assert isinstance(client, AlphablueClient)
    request = make_alphablue_request(
        messages=[UserMessage(content="Reply with exactly: alphablue-ok")],
        max_tokens=2048,
    )
    result = await client.query(request)
    assert isinstance(result, GenerationResponse)
    assert isinstance(result.message.content, str)
    assert result.message.content.strip() != ""
    assert result.metadata.model_slug == "alphablue"


@pytest.mark.skipif(
    not ALPHABLUE_LIVE_REACHABLE, reason="alphablue LiteLLM proxy unreachable"
)
@pytest.mark.asyncio
async def test_alphablue_live_structured():
    """
    LIVE (1 call, free): structured query returns a parsed Frog (AC13). The
    parsed object comes from the tool_call (instructor TOOLS mode), so it is
    robust to an empty `content` field. max_tokens=2048 for budget.
    """
    client = AlphablueClient()
    request = make_alphablue_request(
        messages=[UserMessage(content="Create a frog to delight me.")],
        response_model=Frog,
        output_type="structured_response",
        max_tokens=2048,
    )
    result = await client.query(request)
    assert isinstance(result.message.parsed, Frog)
    assert isinstance(result.message.parsed.name, str)
```

- [ ] Step 2: Run the Alphablue-scoped suite

Run: `cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k alphablue`

Expected (alphablue host down / unreachable): `20 passed, 2 skipped`.
Expected (alphablue host reachable, backend healthy): `22 passed` — the two live tests each make one real local call (free; keep calls ≤2).
Expected (alphablue host reachable, backend returning 500): the relevant live test FAILS with an `openai.APIStatusError` (status 500) carrying LiteLLM's message — this is the intended signal of the known operational issue; do NOT weaken the assertion.

**Deviation gate:** if `test_alphablue_live_structured` FAILS on a reachable endpoint because of local tool-calling (not a 500), STOP and report exactly what failed and what you tried. The spec's fix — pinning `instructor.Mode.JSON` in an `instructor_client` override plus a LlamaCpp-style `_generate_structured_response` — is a design change outside this plan and needs a spec-level decision.

- [ ] Step 3: AC18 — full scoped suite + regression suites

Run all three; every one must be green (live tests skip when the proxy is unreachable):

```bash
cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/test_clients.py -k "alphablue or modelstore or models_json or perplexity_models"
```

```bash
cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/storage/test_modelspec_repository.py -q
```

```bash
cd /home/fishhouses/Brian_Code/conduit-project && uv run pytest tests/cli/test_models_commands.py -q
```

Expected: PASS on all three.

- [ ] Step 4: Commit

Run:

```bash
cd /home/fishhouses/Brian_Code/conduit-project && git add tests/test_clients.py && git commit -m "test(alphablue): add live smoke tests and scoped verification"
```

Expected: commit created.

---

## Task 4: Operational verification — CLI surface + ModelSpec seed (AC1, AC16, AC17)

No code changes in this task — manual verification only. Steps 2–6 need Postgres reachable and `PERPLEXITY_API_KEY` set (ModelSpec generation calls Perplexity); step 5 needs the alphablue LiteLLM proxy reachable. If credentials/VPN aren't available, record which step was deferred — the spec (AC16) explicitly allows post-deploy verification.

**Files:** none (Postgres `ModelSpec` table + the odometer only).

- [ ] Step 1: `conduit models` renders the ALPHABLUE header (no key needed — driven by models.json)

Run: `cd /home/fishhouses/Brian_Code/conduit-project && conduit models`
Expected: a bold `ALPHABLUE` header with `alphablue:alphablue` listed under it.

- [ ] Step 2: One-time ModelSpec seed (AC16 pre-req)

Run: `cd /home/fishhouses/Brian_Code/conduit-project && conduit update modelstore`
Expected: `Created ModelSpec for alphablue:alphablue` (exactly once; on a re-run: `Model specifications are consistent with models.json. No update needed.`).

- [ ] Step 3: `models -p alphablue` lists the model (AC16)

Run: `cd /home/fishhouses/Brian_Code/conduit-project && conduit models -p alphablue`
Expected: prints `alphablue:alphablue` (and no `BadParameter` — the providers.jsonl row makes `-p` accept `alphablue`).

- [ ] Step 4: `models -m` shows the capability card

Run: `cd /home/fishhouses/Brian_Code/conduit-project && conduit models -m alphablue:alphablue`
Expected: the Rich capability card for the model (description, context window, capability flags — generated by the Perplexity call in Step 2).

- [ ] Step 5: AC1 — CLI query prints non-empty text

Run: `cd /home/fishhouses/Brian_Code/conduit-project && conduit query --raw --model alphablue:alphablue "Reply with exactly: alphablue-ok"`
Expected: exits 0 and prints **non-empty** text. The magic-string match is best-effort ONLY (a local thinking model may not follow formatting instructions) — a transport failure (host down / 500) shows the SDK exception instead. CLI default is `max_tokens=2048` (`GenerationParams.defaults`), sufficient for reasoning + a short answer.

- [ ] Step 6: AC17 — odometer recorded a TokenEvent

Run: `cd /home/fishhouses/Brian_Code/conduit-project && conduit tokens`
Expected: after the successful query in Step 5, the odometer shows a `TokenEvent` for the request's model with non-zero `output_tokens` (the middleware auto-records it post-yield for successful non-cached results with `output_tokens > 0`, flushed on CLI exit). Verifiable via the Postgres odometer table if the command output is inconclusive.

- [ ] Step 7: Final state check (no commit — nothing to stage)

Run: `cd /home/fishhouses/Brian_Code/conduit-project && git status --short && git log --oneline -4`
Expected: only `aliases.json` (user's, `MM`) and `.sdd/alphablue-client/` (untracked); the three alphablue commits present on top.

**After this task:** update `project.yaml` → `phase: DONE`, fill `created`/`updated`, commit the `.sdd/alphablue-client/` directory (plan + yaml + spec) as `sdd: complete alphablue-client (spec, plan, project.yaml)`.

---

## Acceptance-criteria traceability

| AC | Where |
|----|-------|
| 1 (CLI non-empty text) | Task 4 Step 5 (live); Task 3 `test_alphablue_live_text` (client-level) |
| 2 (get_client) | Task 2 `test_alphablue_modelstore_get_client` |
| 3 (identify_provider) | Task 2 `test_alphablue_identify_provider` |
| 4 (validate_model) | Task 2 `test_alphablue_validate_model` |
| 5 (wire-ID mapping + pass-through) | Task 1 `test_alphablue_convert_request_mapping`, `test_alphablue_convert_request_unknown_name_passthrough` + wire assertion in `test_alphablue_mock_text_path` |
| 6 (max_tokens, not max_completion_tokens) | Task 1 `test_alphablue_convert_request_max_tokens` + wire assertion in `test_alphablue_mock_text_path` |
| 7 (temp/top_p/tools) | Task 1 `test_alphablue_convert_request_temp_top_p_passthrough`, `test_alphablue_convert_request_tools`, `test_alphablue_convert_request_no_tools_by_default` |
| 8 (image/audio/transcription raise) | Task 1 `test_alphablue_query_rejects_unsupported_output_types` (×3) |
| 9 (lazy init / dummy key, no missing-key error) | Task 1 `test_alphablue_construction_is_lazy_without_key`, `test_alphablue_async_client_no_key_succeeds_with_dummy` |
| 10 (base_url) | Task 1 `test_alphablue_async_client_base_url` + wire assertion in `test_alphablue_mock_text_path` |
| 11 (api_key env override) | Task 1 `test_alphablue_api_key_env_override` |
| 12 (discover_models raises) | Task 1 `test_alphablue_discover_models_raises` |
| 13 (structured → parsed model) | Task 3 `test_alphablue_live_structured` (live, skipif on probe) |
| 14 (models() alphablue block) | Task 2 `test_alphablue_models_json_block`; Task 4 Step 1 |
| 15 (list_providers) | Task 2 `test_alphablue_in_list_providers` |
| 16 (models -p after ModelSpec seed) | Task 2 `test_alphablue_in_list_providers` (gate) + Task 4 Steps 2–3 (live/operational) |
| 17 (odometer TokenEvent) | Task 4 Step 6 (live/operational) |
| 18 (scoped suites green) | Task 3 Steps 2–3 |
