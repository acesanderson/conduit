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
