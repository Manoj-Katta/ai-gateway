import asyncio

import openai
import pytest

from app import config, gateway, rate_limiter
from app.errors import GatewayError
from tests.conftest import FakeUpstream, cached_points, create, user

KEY = rate_limiter._key("org_x")
Q = "How do I scale Kubernetes pods horizontally?"


async def test_settling_after_window_expired_sets_a_ttl(gw):
    await rate_limiter.enforce_token_rate_limit("org_x", 10, 0, 100)
    await gw.redis.delete(KEY)  # window expires while the answer is streaming
    await rate_limiter.settle_tokens("org_x", reserved=10, actual=60, window_id="w")
    assert 0 < await gw.redis.ttl(KEY) <= rate_limiter.WINDOW_SECONDS


async def test_reserve_repairs_a_key_without_ttl(gw):
    await gw.redis.set(KEY, 5)  # e.g. left behind by the old INCRBY path
    await rate_limiter.enforce_token_rate_limit("org_x", 1, 0, 100)
    assert await gw.redis.ttl(KEY) > 0


async def test_limiter_survives_redis_script_cache_flush(gw):
    await rate_limiter.enforce_token_rate_limit("org_x", 10, 0, 15)
    await gw.redis.script_flush()  # what a Redis restart does
    with pytest.raises(GatewayError) as exc:
        await rate_limiter.enforce_token_rate_limit("org_x", 10, 0, 15)
    assert exc.value.status == 429


async def test_over_budget_is_sdk_rate_limit_error_with_retry_after(gw, monkeypatch):
    monkeypatch.setattr(config, "ORG_TOKEN_BUDGET_PER_MIN", 40)
    client = gw.sdk(**{"X-Org-Id": "tight"})
    await create(client, messages=user(Q))
    with pytest.raises(openai.RateLimitError) as exc:
        await create(client, messages=user(Q))
    assert 0 < int(exc.value.response.headers["retry-after"]) <= rate_limiter.WINDOW_SECONDS


async def test_client_disconnect_still_bills_generated_tokens(gw):
    gw.set_upstream(FakeUpstream(["word " * 40, "word " * 40]))
    body = {"model": "m", "messages": user(Q), "stream": True}
    chunks = gateway.upstream.stream(body)
    first = await chunks.__anext__()
    relay = gateway._relay(first, chunks, gateway.Billing("org_dc", 0, 0), store=None)
    await relay.__anext__()  # first chunk reaches the client...
    await relay.__anext__()
    await relay.aclose()  # ...then the client disconnects
    await asyncio.gather(*gateway._pending_charges)

    assert int(await gw.redis.get(rate_limiter._key("org_dc"))) > 0
    assert await cached_points() == 0


@pytest.fixture
def auth_on(monkeypatch):
    monkeypatch.setattr(config, "API_KEYS", {"key-a": "org_a"})


async def test_missing_or_wrong_key_is_rejected(gw, auth_on):
    with pytest.raises(openai.AuthenticationError):
        await create(gw.sdk(api_key="nope"), messages=user(Q))
    assert (await gw.http.post("/v1/chat/completions", json={})).status_code == 401
    assert (await gw.http.post("/embed", json={"text": "hi"})).status_code == 401


async def test_org_comes_from_the_key_not_headers(gw, auth_on):
    client = gw.sdk(api_key="key-a", **{"X-Org-Id": "someone_else"})
    await create(client, messages=user(Q))
    assert await gw.redis.get(rate_limiter._key("org_a")) is not None
    assert await gw.redis.get(rate_limiter._key("someone_else")) is None


def test_parse_api_keys():
    assert config.parse_api_keys("k1:org_a, k2:org_b") == {"k1": "org_a", "k2": "org_b"}
    assert config.parse_api_keys("") == {}
    with pytest.raises(ValueError):
        config.parse_api_keys("no-colon")


async def test_tool_definitions_count_against_the_budget(gw, monkeypatch):
    monkeypatch.setattr(config, "ORG_TOKEN_BUDGET_PER_MIN", 300)
    big_tool = {"type": "function", "function": {
        "name": "f", "description": "x" * 4000, "parameters": {"type": "object", "properties": {}}}}
    with pytest.raises(openai.RateLimitError):
        await create(gw.sdk(**{"X-Org-Id": "tools"}), messages=user(Q), tools=[big_tool])


class TwoChoiceUpstream:
    """Provider that returns n=2 answers of 400 chars each and no usage."""

    def _choice(self, i):
        return {"index": i, "message": {"role": "assistant", "content": "x" * 400}, "finish_reason": "stop"}

    async def complete(self, body):
        return {"id": "c", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [self._choice(0), self._choice(1)]}

    async def stream(self, body):
        base = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": body["model"]}
        for i in (0, 1):
            yield {**base, "choices": [{"index": i, "delta": {"content": "x" * 400}, "finish_reason": None}]}
        for i in (0, 1):
            yield {**base, "choices": [{"index": i, "delta": {}, "finish_reason": "stop"}]}

    async def aclose(self):
        pass


@pytest.mark.parametrize("stream", [False, True])
async def test_every_choice_is_billed_without_provider_usage(gw, stream):
    gw.set_upstream(TwoChoiceUpstream())
    org = f"n2_{stream}"
    client = gw.sdk(**{"X-Org-Id": org})
    if stream:
        _, s = await create(client, messages=user(Q), n=2, stream=True)
        [c async for c in s]
        await asyncio.gather(*gateway._pending_charges)
    else:
        await create(client, messages=user(Q), n=2)
    # ~25 prompt tokens + 2 x 100 completion tokens; billing only choice 0 gives ~125.
    assert int(await gw.redis.get(rate_limiter._key(org))) >= 200


class MalformedUpstream:
    """Provider returning null messages / junk chunks, with no usage."""

    async def complete(self, body):
        return {"choices": [
            {"index": 0, "message": None, "finish_reason": "stop"},
            "junk",
            {"index": 1, "message": {"role": "assistant", "content": None,
                                     "tool_calls": [{"id": "t", "type": "function",
                                                     "function": {"name": "f", "arguments": "y" * 800}}]},
             "finish_reason": "tool_calls"},
        ]}

    async def stream(self, body):
        yield {"choices": [{"index": 0, "delta": None}], "usage": "junk"}
        yield {"choices": ["junk", {"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"name": "f", "arguments": "y" * 800}}]}, "finish_reason": "tool_calls"}]}

    async def aclose(self):
        pass


@pytest.mark.parametrize("stream", [False, True])
async def test_malformed_provider_responses_are_still_billed(gw, stream):
    gw.set_upstream(MalformedUpstream())
    org = f"malformed_{stream}"
    client = gw.http
    resp = await client.post(
        "/v1/chat/completions",
        headers={"X-Org-Id": org},
        json={"model": "m", "messages": user(Q), "stream": stream},
    )
    assert resp.status_code == 200
    await asyncio.gather(*gateway._pending_charges)
    # ~25 prompt tokens + ~200 for the tool-call arguments.
    assert int(await gw.redis.get(rate_limiter._key(org))) >= 200
    assert await cached_points() == 0


async def test_requests_still_served_when_redis_is_down(gw, monkeypatch):
    async def down(*args, **kwargs):
        raise ConnectionError("redis down")

    monkeypatch.setattr(rate_limiter, "reserve_script", down)
    monkeypatch.setattr(rate_limiter, "settle_script", down)
    for stream in (False, True):
        resp = await gw.http.post(
            "/v1/chat/completions", json={"model": "m", "messages": user(Q), "stream": stream}
        )
        assert resp.status_code == 200


def test_both_limiter_keys_share_a_cluster_hash_slot():
    key, gen_key = rate_limiter._keys("acme")
    assert key == "rate_limit:tokens:{acme}" and gen_key == "rate_limit:tokens:{acme}:gen"
