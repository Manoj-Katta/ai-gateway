import asyncio

import openai
import pytest

from app import config, gateway, rate_limiter
from app.errors import GatewayError
from tests.conftest import FakeUpstream, cached_points, create, user

KEY = "rate_limit:tokens:org_x"
Q = "How do I scale Kubernetes pods horizontally?"


async def test_charging_after_window_expired_sets_a_ttl(gw):
    await rate_limiter.enforce_token_rate_limit("org_x", 10, 100)
    await gw.redis.delete(KEY)  # window expires while the answer is streaming
    await rate_limiter.deduct_completion_tokens("org_x", 50)
    assert 0 < await gw.redis.ttl(KEY) <= rate_limiter.WINDOW_SECONDS


async def test_reserve_repairs_a_key_without_ttl(gw):
    await gw.redis.set(KEY, 5)  # e.g. left behind by the old INCRBY path
    await rate_limiter.enforce_token_rate_limit("org_x", 1, 100)
    assert await gw.redis.ttl(KEY) > 0


async def test_limiter_survives_redis_script_cache_flush(gw):
    await rate_limiter.enforce_token_rate_limit("org_x", 10, 15)
    await gw.redis.script_flush()  # what a Redis restart does
    with pytest.raises(GatewayError) as exc:
        await rate_limiter.enforce_token_rate_limit("org_x", 10, 15)
    assert exc.value.status == 429


async def test_over_budget_is_sdk_rate_limit_error_with_retry_after(gw, monkeypatch):
    monkeypatch.setattr(config, "ORG_TOKEN_BUDGET_PER_MIN", 30)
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
    relay = gateway._relay(first, chunks, "org_dc", store=None)
    await relay.__anext__()  # first chunk reaches the client...
    await relay.__anext__()
    await relay.aclose()  # ...then the client disconnects
    await asyncio.gather(*gateway._pending_charges)

    assert int(await gw.redis.get("rate_limit:tokens:org_dc")) > 0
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
    assert await gw.redis.get("rate_limit:tokens:org_a") is not None
    assert await gw.redis.get("rate_limit:tokens:someone_else") is None


def test_parse_api_keys():
    assert config.parse_api_keys("k1:org_a, k2:org_b") == {"k1": "org_a", "k2": "org_b"}
    assert config.parse_api_keys("") == {}
    with pytest.raises(ValueError):
        config.parse_api_keys("no-colon")
