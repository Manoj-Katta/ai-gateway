"""Drive the gateway with the official OpenAI SDK: changing base_url must be enough."""

import openai
import pytest

from tests.conftest import FakeUpstream, cached_points, create, stream_text, upstream_error, user

Q = "How do I scale Kubernetes pods horizontally?"
ANSWER = "Use a HorizontalPodAutoscaler.\n\nIt scales on CPU  or custom metrics.\n"


async def test_non_streaming_miss_then_hit(gw):
    gw.set_upstream(FakeUpstream([ANSWER]))
    client = gw.sdk()

    headers, miss = await create(client, messages=user(Q))
    assert headers["x-cache"] == "MISS"
    assert miss.choices[0].message.content == ANSWER
    assert miss.usage.completion_tokens == 5  # provider's usage passed through

    headers, hit = await create(client, messages=user(Q))
    assert headers["x-cache"] == "HIT"
    assert hit.object == "chat.completion"
    assert hit.choices[0].message.role == "assistant"
    assert hit.choices[0].message.content == ANSWER
    assert hit.choices[0].finish_reason == "stop"
    assert hit.usage.total_tokens == 0  # nothing spent with the provider


async def test_streaming_miss_then_hit(gw):
    gw.set_upstream(FakeUpstream([ANSWER]))
    client = gw.sdk()

    headers, text, finish, _ = await stream_text(client, messages=user(Q))
    assert (headers["x-cache"], text, finish) == ("MISS", ANSWER, "stop")

    headers, text, finish, chunks = await stream_text(client, messages=user(Q))
    assert (headers["x-cache"], text, finish) == ("HIT", ANSWER, "stop")
    assert chunks[0].choices[0].delta.role == "assistant"
    assert all(c.object == "chat.completion.chunk" for c in chunks)


async def test_hit_and_miss_send_usage_chunk_only_when_asked(gw):
    client = gw.sdk()
    for expected in ("MISS", "HIT"):
        headers, _, _, chunks = await stream_text(client, messages=user(Q))
        assert headers["x-cache"] == expected
        assert all(c.usage is None for c in chunks)

    _, _, _, chunks = await stream_text(client, messages=user(Q), stream_options={"include_usage": True})
    assert chunks[-1].choices == [] and chunks[-1].usage.total_tokens == 0


async def test_unknown_parameters_pass_through_to_provider(gw):
    upstream = FakeUpstream()
    gw.set_upstream(upstream)
    await create(gw.sdk(), messages=user(Q), top_p=0.5, max_tokens=50, extra_body={"top_k": 7})
    body = upstream.bodies[0]
    assert (body["top_p"], body["max_tokens"], body["top_k"]) == (0.5, 50, 7)


async def test_upstream_receives_full_conversation(gw):
    upstream = FakeUpstream()
    gw.set_upstream(upstream)
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Should I rename the README file?"},
        {"role": "assistant", "content": "Yes, shall I?"},
        {"role": "user", "content": "yes go ahead please"},
    ]
    await create(gw.sdk(), messages=messages)
    assert upstream.bodies[0]["messages"] == messages


# --- errors map to the SDK's exception types --------------------------------


async def test_provider_failure_before_streaming_is_a_real_error(gw):
    gw.set_upstream(FakeUpstream([upstream_error(502)]))
    with pytest.raises(openai.InternalServerError) as exc:
        await stream_text(gw.sdk(), messages=user(Q))
    assert exc.value.status_code == 502
    assert await cached_points() == 0


async def test_provider_timeout_is_504(gw):
    gw.set_upstream(FakeUpstream([upstream_error(504, "timed out")]))
    with pytest.raises(openai.InternalServerError) as exc:
        await create(gw.sdk(), messages=user(Q))
    assert exc.value.status_code == 504


async def test_provider_bad_request_is_forwarded(gw):
    gw.set_upstream(FakeUpstream([upstream_error(400, "model not found")]))
    with pytest.raises(openai.BadRequestError, match="model not found"):
        await create(gw.sdk(), messages=user(Q))


async def test_failure_mid_stream_raises_in_client_and_is_not_cached(gw):
    gw.set_upstream(FakeUpstream(["The first half ", upstream_error(502), "never sent"]))
    with pytest.raises(openai.APIError):
        await stream_text(gw.sdk(), messages=user(Q))
    assert await cached_points() == 0


async def test_invalid_request_is_400(gw):
    with pytest.raises(openai.BadRequestError):
        await create(gw.sdk(), messages=[])
    with pytest.raises(openai.BadRequestError):
        await create(gw.sdk(), messages=[{"role": "wizard", "content": "hi"}])
