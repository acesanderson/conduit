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
