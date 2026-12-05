"""Which requests may use the semantic cache, and what their cache key covers."""

import hashlib
import json
from dataclasses import dataclass
from typing import Callable

from app import config
from app.openai_schema import message_text

# Fields that cannot change the answer. Everything else in the body, including
# provider-specific extras the gateway doesn't know about, is part of the cache
# key: unknown fields are treated as answer-shaping by default.
KEY_EXCLUDED_FIELDS = ("messages", "stream", "stream_options", "user", "metadata", "store")

# Parameters whose answers can't be replayed from a stored text answer.
UNCACHEABLE_PARAMS = (
    "tools",
    "tool_choice",
    "functions",
    "function_call",
    "logprobs",
    "top_logprobs",
    "audio",
    "modalities",
    "prediction",
)


@dataclass(frozen=True)
class Decision:
    cacheable: bool
    reason: str | None = None  # why the cache was skipped
    question: str | None = None  # text to embed
    ctx_hash: str | None = None


def context_hash(body: dict) -> str:
    """Hash of everything that can shape the answer except the last message's text.

    Two requests may only share a cached answer when this hash matches, so a
    "yes" in one conversation can never be answered with a "yes" from another,
    and an answer generated with different parameters is never reused.
    """
    payload = {
        "params": {k: v for k, v in body.items() if k not in KEY_EXCLUDED_FIELDS},
        "history": body["messages"][:-1],
        "last_message_fields": {k: v for k, v in body["messages"][-1].items() if k != "content"},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def decide(body: dict, *, no_cache: bool, fits_window: Callable[[str], bool]) -> Decision:
    def skip(reason: str) -> Decision:
        return Decision(cacheable=False, reason=reason)

    if no_cache:
        return skip("client sent X-Cache-Control: no-cache")
    for param in UNCACHEABLE_PARAMS:
        if body.get(param) not in (None, False, [], {}):
            return skip(f"`{param}` is set")
    if (body.get("n") or 1) > 1:
        return skip("`n` > 1")
    temperature = body.get("temperature")
    if temperature is not None and temperature > config.CACHE_MAX_TEMPERATURE:
        return skip("temperature above CACHE_MAX_TEMPERATURE")

    messages = body["messages"]
    for m in messages:
        if m.get("role") in ("tool", "function") or m.get("tool_calls") or m.get("function_call"):
            return skip("tool calls in conversation")
        if m.get("content") is not None and message_text(m) is None:
            return skip("non-text content")

    if messages[-1].get("role") != "user":
        return skip("last message is not from the user")
    question = message_text(messages[-1]) or ""
    if len(question.split()) < config.MIN_CACHEABLE_WORDS:
        return skip("message too short")
    if not fits_window(question):
        return skip("message longer than the embedding window")

    return Decision(cacheable=True, question=question, ctx_hash=context_hash(body))
