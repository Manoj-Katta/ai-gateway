"""Which requests may use the semantic cache, and what their cache key covers."""

import hashlib
import json
from dataclasses import dataclass
from typing import Callable

from app import config
from app.openai_schema import message_text

# Parameters that change the answer: two requests share a cached answer only
# when these match exactly.
ANSWER_SHAPING_PARAMS = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "seed",
    "response_format",
    "frequency_penalty",
    "presence_penalty",
    "logit_bias",
    "reasoning_effort",
)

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
    """Hash of everything that shapes the answer except the final user message.

    Two requests may only share a cached answer when this hash matches, so a
    "yes" in one conversation can never be answered with a "yes" from another.
    """
    payload = {
        "model": body["model"],
        "history": body["messages"][:-1],
        "params": {k: body[k] for k in ANSWER_SHAPING_PARAMS if k in body},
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
