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

ALPHABLUE_BASE_URL = os.getenv(
    "ALPHABLUE_BASE_URL", "http://172.16.0.2:8086/v1"
)


class AlphablueClient(OpenAIClient):
    """
    Client for the local alphablue model (OpenAI-spec chat completions via
    LiteLLM). First and only model in scope: alphablue:alphablue (wire ID
    "alphablue").
    """

    CONDUIT_TO_API: ClassVar = {
        "alphablue:alphablue": "alphablue-one-shot",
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
