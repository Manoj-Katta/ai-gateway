import asyncio

import httpx

from app import streaming
from app.config import Message
from tests.conftest import FakeLLM, ask, cached_points, sse_text

Q = "Explain the CAP theorem in distributed systems."


async def test_upstream_failure_is_not_cached(gateway):
    streaming.llm_client = FakeLLM([httpx.ConnectError("boom")])
    resp = await ask(gateway.client, prompt=Q)
    assert sse_text(resp.text) == streaming.FALLBACK_TEXT
    assert await cached_points() == 0

    streaming.llm_client = FakeLLM(["The CAP theorem says..."])
    assert (await ask(gateway.client, prompt=Q)).headers["x-cache"] == "MISS"


async def test_partial_answer_after_mid_stream_failure_is_not_cached(gateway):
    streaming.llm_client = FakeLLM(["The CAP ", "theorem ", RuntimeError("connection reset")])
    resp = await ask(gateway.client, prompt=Q)
    assert sse_text(resp.text).startswith("The CAP theorem ")
    assert streaming.FALLBACK_TEXT in sse_text(resp.text)
    assert await cached_points() == 0


async def test_stalled_stream_times_out_and_is_not_cached(gateway, monkeypatch):
    monkeypatch.setattr(streaming, "UPSTREAM_TIMEOUT_S", 0.05)
    streaming.llm_client = FakeLLM(["The CAP ", ("sleep", 1.0), "never arrives"])
    resp = await ask(gateway.client, prompt=Q)
    assert streaming.FALLBACK_TEXT in sse_text(resp.text)
    assert "never arrives" not in sse_text(resp.text)
    assert await cached_points() == 0


async def test_fallback_does_not_echo_the_prompt(gateway):
    streaming.llm_client = FakeLLM([RuntimeError("down")])
    resp = await ask(gateway.client, prompt="My secret plan is to ship on Friday")
    assert "secret plan" not in resp.text


async def test_upstream_receives_full_conversation(gateway):
    llm = FakeLLM(["ok"])
    streaming.llm_client = llm
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Should I rename the README file?"},
        {"role": "assistant", "content": "Yes, shall I?"},
        {"role": "user", "content": "yes go ahead please"},
    ]
    await ask(gateway.client, messages=messages)
    assert llm.calls[0]["messages"] == messages


async def test_multiline_answers_survive_streaming_and_cache_hits(gateway):
    answer = "Steps:\n\n1. Consistency\n2. Availability  (double space)\n3. Partition tolerance\n"
    streaming.llm_client = FakeLLM([answer[:10], answer[10:]])

    miss = await ask(gateway.client, prompt=Q)
    assert miss.headers["x-cache"] == "MISS"
    assert sse_text(miss.text) == answer

    hit = await ask(gateway.client, prompt=Q)
    assert hit.headers["x-cache"] == "HIT"
    assert sse_text(hit.text) == answer
    # Cache metadata travels as an SSE comment, not as answer text.
    assert "cache_hit" not in sse_text(hit.text)


async def test_client_disconnect_still_bills_generated_tokens(gateway):
    streaming.llm_client = FakeLLM(["word " * 40, "word " * 40, "never sent"])
    stream = streaming.stream_upstream_and_cache(
        "org_dc", "m", [Message(role="user", content=Q)], "ctx", None
    )
    await stream.__anext__()  # first chunk reaches the client...
    await stream.aclose()  # ...then the client disconnects
    await asyncio.gather(*streaming._pending_charges)

    assert int(await gateway.redis.get("rate_limit:tokens:org_dc")) > 0
    assert await cached_points() == 0
