"""OpenAI Chat Completions request model and response builders."""

import json
import re
import time
import uuid
from typing import Any, Iterator

from pydantic import BaseModel, ConfigDict, Field, field_validator

ROLES = {"system", "developer", "user", "assistant", "tool", "function"}
ZERO_USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
DONE = "data: [DONE]\n\n"


class ChatCompletionRequest(BaseModel):
    """Only the fields the gateway acts on are declared. Everything else
    (top_p, max_tokens, seed, provider-specific extras...) is kept and passed
    through to the provider unchanged."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool = False
    stream_options: dict[str, Any] | None = None

    @field_validator("messages")
    @classmethod
    def known_roles(cls, messages):
        for i, m in enumerate(messages):
            if m.get("role") not in ROLES:
                raise ValueError(f"messages[{i}].role must be one of {sorted(ROLES)}")
        return messages

    @property
    def include_usage(self) -> bool:
        return bool(self.stream and self.stream_options and self.stream_options.get("include_usage"))

    def upstream_body(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


def message_text(message: dict) -> str | None:
    """Plain text of a message, or None if it has non-text parts (images, audio...)."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(p, dict) and p.get("type") == "text" for p in content
    ):
        return "".join(p.get("text", "") for p in content)
    return None


def new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def usage_object(prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def completion_object(model: str, text: str, finish_reason: str, usage: dict) -> dict:
    return {
        "id": new_completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }


def split_preserving_whitespace(text: str) -> list[str]:
    """Split into word-sized pieces whose concatenation is exactly `text`."""
    return [p for p in re.split(r"(?<=\s)(?=\S)", text) if p]


def completion_chunks(
    model: str, text: str, finish_reason: str, usage: dict | None
) -> Iterator[dict]:
    """The chunk sequence OpenAI streams for a plain text answer."""
    base = {
        "id": new_completion_id(),
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
    }

    def choice(delta, finish=None):
        return {**base, "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}]}

    yield choice({"role": "assistant", "content": ""})
    for piece in split_preserving_whitespace(text):
        yield choice({"content": piece})
    yield choice({}, finish_reason)
    if usage is not None:
        yield {**base, "choices": [], "usage": usage}


def sse(obj: dict) -> str:
    return f"data: {json.dumps(obj)}\n\n"
