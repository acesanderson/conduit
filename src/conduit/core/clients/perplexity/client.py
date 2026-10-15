"""
For Perplexity models.
Uses the Perplexity Agent API (POST /v1/agent) over plain httpx.
The response `output` array carries typed items: a `message` item (the
answer) and `search_results` items (citations). Citations are attached as
message metadata so `content` stays standard text.
"""

from __future__ import annotations
from conduit.core.clients.client_base import Client
from conduit.core.clients.payload_base import Payload
from conduit.core.clients.perplexity.payload import PerplexityPayload
from conduit.core.clients.perplexity.message_adapter import (
    convert_message_to_perplexity,
    message_text,
)
from conduit.domain.result.response import GenerationResponse
from conduit.domain.result.response_metadata import ResponseMetadata, StopReason
from conduit.domain.message.message import AssistantMessage
from conduit.domain.message.role import Role
from typing import TYPE_CHECKING, override, Any
import httpx
import json
import os
import time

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

# Output item types that carry citation results. `search_results` is what
# the live API returns (verified 2026-10-14); `web_search` is accepted
# defensively because the docs prose mentions it.
CITATION_ITEM_TYPES = ("search_results", "web_search")


class PerplexityClient(Client):
    """
    Client implementation for Perplexity API using OpenAI-compatible endpoint.
    Async only.
    """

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

    def _get_api_key(self) -> str:
        api_key = os.getenv("PERPLEXITY_API_KEY")
        if not api_key:
            raise ValueError("PERPLEXITY_API_KEY environment variable not set.")
        else:
            return api_key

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

    @override
    async def tokenize(self, model: str, payload: str | Sequence[Message]) -> int:
        """
        Return the token count for a string, per model's tokenization function.
        cl100k_base is good enough for Perplexity approximation.
        """
        import tiktoken

        # Perplexity models are often Llama-based, but cl100k_base is the
        # standard fallback for OpenAI-compatible APIs in Python without
        # heavy `transformers` dependencies.
        encoding = tiktoken.get_encoding("cl100k_base")

        # CASE 1: Raw String
        if isinstance(payload, str):
            return len(encoding.encode(payload))

        # CASE 2: Message History
        if isinstance(payload, list):
            # Standard OpenAI-compatible overhead approximation
            tokens_per_message = 3
            num_tokens = 0

            for message in payload:
                num_tokens += tokens_per_message

                # Role
                num_tokens += len(encoding.encode(message.role.value))

                # Content
                # Perplexity generally only handles Text.
                # If ImageMessage/AudioMessage are passed, we only count their text content.
                content_str = ""
                if hasattr(message, "text_content") and message.text_content:
                    content_str = message.text_content
                elif isinstance(message.content, str):
                    content_str = message.content
                elif isinstance(message.content, list):
                    # Handle complex content (list of BaseModels) by dumping to string
                    try:
                        # Extract text parts only to be safe
                        texts = []
                        for block in message.content:
                            if isinstance(block, str):
                                texts.append(block)
                            elif hasattr(block, "text"):
                                texts.append(block.text)
                        content_str = " ".join(texts)
                    except Exception:
                        content_str = str(message.content)
                else:
                    content_str = str(message.content)

                num_tokens += len(encoding.encode(content_str))

            num_tokens += 3  # reply primer
            return num_tokens
        raise ValueError("Payload must be string or Sequence[Message]")

    @override
    async def query(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        match request.params.output_type:
            case "text":
                return await self._generate_text(request)
            case "structured_response":
                return await self._generate_structured_response(request)
            case _:
                raise ValueError(
                    f"Unsupported output type: {request.params.output_type}"
                )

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

    async def _generate_structured_response(
        self, request: GenerationRequest
    ) -> GenerationResponse:
        """
        Generate a structured response using Perplexity's function calling.
        Also extracts citations from search_results into metadata.

        Returns:
            - GenerationResponse object with parsed structured data in AssistantMessage.parsed
        """
        payload = self._convert_request(request)
        payload_dict = payload.model_dump(exclude_none=True)

        # The OpenAI SDK rejects these if passed as top-level kwargs.
        pplx_params = {
            "return_citations",
            "return_images",
            "return_related_questions",
            "search_recency_filter",
            "search_domain_filter",
        }

        extra_body = {}
        for param in list(payload_dict.keys()):
            if param in pplx_params:
                extra_body[param] = payload_dict.pop(param)

        if extra_body:
            payload_dict["extra_body"] = extra_body

        # Track timing
        start_time = time.time()

        # Make the API call with function calling using instructor client
        (
            user_obj,
            completion,
        ) = await self._client.chat.completions.create_with_completion(
            response_model=request.params.response_model, **payload_dict
        )

        # Assemble response metadata
        duration = (time.time() - start_time) * 1000  # Convert to milliseconds
        model_stem = completion.model
        input_tokens = completion.usage.prompt_tokens
        output_tokens = completion.usage.completion_tokens

        # Determine stop reason
        stop_reason = StopReason.STOP
        if hasattr(completion.choices[0], "finish_reason"):
            finish_reason = completion.choices[0].finish_reason
            if finish_reason == "length":
                stop_reason = StopReason.LENGTH

        # Extract citations from Perplexity response
        citations_raw = (
            completion.search_results if hasattr(completion, "search_results") else []
        )

        citations = [
            {
                "title": c.get("title", ""),
                "url": c.get("url", ""),
                "source": c.get("source", ""),
                "date": c.get("date", ""),
            }
            for c in citations_raw
        ]

        # Create AssistantMessage with parsed structured data
        # Citations stored in metadata to avoid polluting the content or parsed object
        assistant_message = AssistantMessage(
            content=completion.choices[0].message.content,
            parsed=user_obj,
            metadata={"citations": citations, "provider": "perplexity"},
        )

        # Create ResponseMetadata
        metadata = ResponseMetadata(
            duration=duration,
            model_slug=model_stem,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            stop_reason=stop_reason,
        )

        # Create and return Response
        return GenerationResponse(
            message=assistant_message,
            request=request,
            metadata=metadata,
        )
