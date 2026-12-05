import asyncio
import json
import logging
import re
from typing import AsyncGenerator

from openai import AsyncOpenAI

from app.cache import upsert_cache_record
from app.config import UPSTREAM_API_KEY, UPSTREAM_BASE_URL, UPSTREAM_TIMEOUT_S, Message, estimate_tokens
from app.rate_limiter import deduct_completion_tokens

log = logging.getLogger(__name__)

llm_client: AsyncOpenAI = None

DONE = "data: [DONE]\n\n"
FALLBACK_TEXT = "[Upstream LLM unavailable. Please retry shortly.]"


# Strong references so pending charge tasks aren't garbage-collected.
_pending_charges: set[asyncio.Task] = set()


def _charge_in_background(org_id: str, text: str):
    """Bill completion tokens in a separate task.

    A separate task is not cancelled when the request's own task is cancelled
    by a client disconnect, so the charge still lands.
    """
    if not text:
        return
    task = asyncio.create_task(deduct_completion_tokens(org_id, estimate_tokens(text)))
    _pending_charges.add(task)
    task.add_done_callback(_pending_charges.discard)


def init_upstream_client():
    global llm_client
    if UPSTREAM_API_KEY:
        llm_client = AsyncOpenAI(api_key=UPSTREAM_API_KEY, base_url=UPSTREAM_BASE_URL)


def sse_chunk(text: str) -> str:
    """One SSE event in OpenAI's chunk shape.

    JSON-encoding the text keeps newlines inside the payload; writing raw text
    after `data:` would end the event at the first newline and lose the rest.
    """
    payload = {"choices": [{"index": 0, "delta": {"content": text}}]}
    return f"data: {json.dumps(payload)}\n\n"


def split_preserving_whitespace(text: str) -> list[str]:
    """Split into word-sized pieces whose concatenation is exactly `text`."""
    return [p for p in re.split(r"(?<=\s)(?=\S)", text) if p]


async def stream_cached_sse(
    cached_text: str, score: float, lookup_ms: float
) -> AsyncGenerator[str, None]:
    # SSE comment line: visible for debugging, ignored by clients, not part of the answer.
    yield f": cache_hit score={score:.4f} lookup_ms={lookup_ms}\n\n"
    for piece in split_preserving_whitespace(cached_text):
        yield sse_chunk(piece)
    yield DONE


async def _iter_with_idle_timeout(stream, timeout: float):
    """Yield from an async iterator, failing if any single chunk takes too long."""
    iterator = stream.__aiter__()
    while True:
        try:
            chunk = await asyncio.wait_for(iterator.__anext__(), timeout=timeout)
        except StopAsyncIteration:
            return
        yield chunk


async def stream_upstream_and_cache(
    org_id: str,
    model: str,
    messages: list[Message],
    ctx_hash: str,
    vector: list[float] | None,
) -> AsyncGenerator[str, None]:
    """Stream the upstream answer; cache it only if the upstream call fully succeeded.

    `vector` is None when the request is not cacheable.
    """
    collected: list[str] = []
    succeeded = False

    try:
        async for event in _generate(model, messages, org_id, collected):
            yield event
        succeeded = True
    except UpstreamFailed:
        pass  # fallback already streamed; don't cache
    finally:
        # Runs even when the client disconnects mid-stream (the generator is
        # closed at a yield), so tokens already generated are always billed.
        _charge_in_background(org_id, "".join(collected))

    full_response = "".join(collected)
    # Never cache a fallback or a partial answer: every later similar prompt
    # would be served the failure.
    if succeeded and full_response.strip() and vector is not None:
        await upsert_cache_record(
            org_id, model, ctx_hash, messages[-1].content, full_response, vector
        )

    yield DONE


class UpstreamFailed(Exception):
    pass


async def _generate(model, messages, org_id, collected: list[str]):
    """Yield SSE events, appending answer text to `collected`.

    On upstream failure, yields the fallback event and then raises
    UpstreamFailed so the caller knows not to cache.
    """
    if llm_client:
        try:
            stream = await asyncio.wait_for(
                llm_client.chat.completions.create(
                    model=model,
                    messages=[m.model_dump() for m in messages],
                    stream=True,
                ),
                timeout=UPSTREAM_TIMEOUT_S,
            )
            async for chunk in _iter_with_idle_timeout(stream, UPSTREAM_TIMEOUT_S):
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    collected.append(delta)
                    yield sse_chunk(delta)
        except Exception as exc:
            log.warning("Upstream failed for org %s: %s", org_id, type(exc).__name__)
            yield sse_chunk(FALLBACK_TEXT)
            raise UpstreamFailed from exc
    else:
        # Mock upstream for local runs without an API key.
        simulated = (
            f"Semantic cache miss for '{messages[-1].content}'. Streaming tokens "
            "asynchronously over SSE and persisting the embedding vector to Qdrant."
        )
        for piece in split_preserving_whitespace(simulated):
            collected.append(piece)
            yield sse_chunk(piece)
            await asyncio.sleep(0.005)
