"""Request flow for /v1/chat/completions: rate limit -> cache policy -> cache or upstream."""

import asyncio
import contextlib
import json
import logging
import time
from typing import AsyncIterator

from fastapi.responses import JSONResponse, StreamingResponse

from app import cache, cache_policy, config
from app.config import estimate_tokens
from app.errors import GatewayError
from app.openai_schema import (
    DONE,
    ZERO_USAGE,
    ChatCompletionRequest,
    completion_chunks,
    completion_object,
    sse,
)
from app.rate_limiter import deduct_completion_tokens, enforce_token_rate_limit
from app.upstream import HttpUpstream, MockUpstream, Upstream

log = logging.getLogger(__name__)

upstream: Upstream = None

# Strong references so pending charge tasks aren't garbage-collected.
_pending_charges: set[asyncio.Task] = set()


def init_upstream():
    global upstream
    if config.UPSTREAM_BASE_URL:
        upstream = HttpUpstream(
            config.UPSTREAM_BASE_URL,
            config.UPSTREAM_API_KEY,
            idle_timeout=config.UPSTREAM_TIMEOUT_S,
            request_timeout=config.UPSTREAM_REQUEST_TIMEOUT_S,
        )
    else:
        log.warning("No upstream configured; using the mock provider.")
        upstream = MockUpstream()


async def close_upstream():
    if upstream:
        await upstream.aclose()


def _charge_in_background(org_id: str, tokens: int):
    """Bill completion tokens in a separate task.

    A separate task is not cancelled when the request's own task is cancelled
    by a client disconnect, so the charge still lands.
    """
    if tokens <= 0:
        return
    task = asyncio.create_task(deduct_completion_tokens(org_id, tokens))
    _pending_charges.add(task)
    task.add_done_callback(_pending_charges.discard)


def _billable_text(message) -> str:
    """Text a provider generated in one message: content plus any tool calls.

    Tolerates malformed messages (null, non-dict) so billing never crashes.
    """
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    text = content if isinstance(content, str) else ""
    for key in ("tool_calls", "function_call"):
        if message.get(key):
            text += json.dumps(message[key])
    return text


def _completion_tokens(usage: dict | None, text: str) -> int:
    if usage and isinstance(usage.get("completion_tokens"), int):
        return usage["completion_tokens"]
    return estimate_tokens(text) if text else 0


async def handle_chat(
    req: ChatCompletionRequest, org_id: str, budget: int, no_cache: bool
):
    t0 = time.perf_counter()
    body = req.upstream_body()

    # The whole body: tool definitions and other passthrough fields are sent to
    # the provider too, so they count against the budget.
    prompt_tokens = estimate_tokens(json.dumps(body))
    remaining = await enforce_token_rate_limit(org_id, prompt_tokens, budget)
    headers = {"X-Tokens-Remaining": str(remaining)}

    decision = cache_policy.decide(
        body, no_cache=no_cache, fits_window=cache.fits_embedding_window
    )
    store = None
    if decision.cacheable:
        vector = await cache.encode_prompt(decision.question)
        result = await cache.query_semantic_cache(vector, org_id, req.model, decision.ctx_hash)
        lookup_ms = round((time.perf_counter() - t0) * 1000, 2)
        score = result.points[0].score if result.points else 0.0
        headers["X-Similarity-Score"] = f"{score:.4f}"
        headers["X-Lookup-Latency-Ms"] = str(lookup_ms)

        if result.points and score >= config.SIMILARITY_THRESHOLD:
            headers["X-Cache"] = "HIT"
            return _respond_from_cache(req, result.points[0].payload["response"], headers, score, lookup_ms)

        headers["X-Cache"] = "MISS"
        store = _cache_writer(org_id, req.model, decision, vector)
    else:
        headers["X-Cache"] = "BYPASS"
        headers["X-Cache-Bypass-Reason"] = decision.reason

    if req.stream:
        return await _stream_from_upstream(body, org_id, headers, store)
    return await _complete_from_upstream(body, org_id, headers, store)


def _cache_writer(org_id: str, model: str, decision: cache_policy.Decision, vector: list[float]):
    async def store(text: str):
        await cache.upsert_cache_record(
            org_id, model, decision.ctx_hash, decision.question, text, vector
        )

    return store


def _respond_from_cache(req, text: str, headers: dict, score: float, lookup_ms: float):
    # Nothing was spent with the provider, so usage is zero.
    if not req.stream:
        return JSONResponse(completion_object(req.model, text, "stop", ZERO_USAGE), headers=headers)

    async def events():
        # SSE comment: visible when debugging, ignored by clients.
        yield f": cache_hit score={score:.4f} lookup_ms={lookup_ms}\n\n"
        usage = ZERO_USAGE if req.include_usage else None
        for chunk in completion_chunks(req.model, text, "stop", usage):
            yield sse(chunk)
        yield DONE

    return StreamingResponse(events(), media_type="text/event-stream", headers=headers)


def _storable_text(choice: dict) -> str | None:
    """The answer text if it's safe to cache: a complete, plain-text answer."""
    message = choice.get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if (
        choice.get("finish_reason") == "stop"
        and not message.get("tool_calls")
        and isinstance(content, str)
        and content.strip()
    ):
        return content
    return None


async def _complete_from_upstream(body: dict, org_id: str, headers: dict, store):
    resp = await upstream.complete(body)
    choices = [c for c in resp.get("choices") or [] if isinstance(c, dict)]
    # Every choice is billed, not just the first (n > 1).
    all_text = "".join(_billable_text(c.get("message")) for c in choices)
    usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else None
    await deduct_completion_tokens(org_id, _completion_tokens(usage, all_text))
    if store and len(choices) == 1 and (answer := _storable_text(choices[0])):
        await store(answer)
    return JSONResponse(resp, headers=headers)


async def _stream_from_upstream(body: dict, org_id: str, headers: dict, store):
    chunks = upstream.stream(body)
    # Pull the first chunk before answering, so a provider that fails up front
    # turns into a proper HTTP error status instead of a broken 200 stream.
    try:
        first = await chunks.__anext__()
    except StopAsyncIteration:
        raise GatewayError(502, "Upstream returned an empty stream.")
    return StreamingResponse(
        _relay(first, chunks, org_id, store),
        media_type="text/event-stream",
        headers=headers,
    )


async def _relay(first: dict, chunks: AsyncIterator[dict], org_id: str, store):
    parts: list[str] = []  # choice 0: the text that may be cached
    billed_parts: list[str] = []  # every choice: what the caller is billed for
    finish_reason = None
    saw_tool_calls = False
    usage = None
    completed = False

    def observe(chunk):
        # Tolerates malformed chunks (non-dict pieces) so billing never crashes.
        nonlocal finish_reason, saw_tool_calls, usage
        if not isinstance(chunk, dict):
            return
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                delta = {}
            content = delta.get("content")
            if isinstance(content, str):
                billed_parts.append(content)
            for key in ("tool_calls", "function_call"):
                if delta.get(key):
                    billed_parts.append(json.dumps(delta[key]))
            if choice.get("index", 0) != 0:
                continue
            if isinstance(content, str):
                parts.append(content)
            if delta.get("tool_calls") or delta.get("function_call"):
                saw_tool_calls = True
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

    try:
        observe(first)
        yield sse(first)
        async for chunk in chunks:
            observe(chunk)
            yield sse(chunk)
        completed = True
    except GatewayError as exc:
        log.warning("Upstream failed mid-stream for org %s: %s", org_id, exc.message)
        yield sse(exc.body())
        return
    finally:
        # Runs even when the client disconnects mid-stream (the generator is
        # closed at a yield), so tokens already generated are always billed.
        _charge_in_background(org_id, _completion_tokens(usage, "".join(billed_parts)))
        with contextlib.suppress(Exception):
            await chunks.aclose()

    text = "".join(parts)
    # Only complete, plain-text answers are cached: never a failure, a
    # truncated answer, a tool call or a partial stream.
    if store and completed and finish_reason == "stop" and not saw_tool_calls and text.strip():
        await store(text)
    yield DONE
