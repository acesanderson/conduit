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
from typing import TYPE_CHECKING, ClassVar, override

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

    CONDUIT_TO_OPENROUTER: ClassVar = {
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
