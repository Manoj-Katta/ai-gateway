import pytest
from fastapi import HTTPException

from app import config, rate_limiter
from tests.conftest import ask

KEY = "rate_limit:tokens:org_x"


async def test_charging_after_window_expired_sets_a_ttl(gateway):
    await rate_limiter.enforce_token_rate_limit("org_x", 10, 100)
    await gateway.redis.delete(KEY)  # window expires while the answer is streaming
    await rate_limiter.deduct_completion_tokens("org_x", 50)
    assert 0 < await gateway.redis.ttl(KEY) <= rate_limiter.WINDOW_SECONDS


async def test_reserve_repairs_a_key_without_ttl(gateway):
    await gateway.redis.set(KEY, 5)  # e.g. left behind by the old INCRBY path
    await rate_limiter.enforce_token_rate_limit("org_x", 1, 100)
    assert await gateway.redis.ttl(KEY) > 0


async def test_limiter_survives_redis_script_cache_flush(gateway):
    await rate_limiter.enforce_token_rate_limit("org_x", 10, 15)
    await gateway.redis.script_flush()  # what a Redis restart does
    with pytest.raises(HTTPException) as exc:
        await rate_limiter.enforce_token_rate_limit("org_x", 10, 15)
    assert exc.value.status_code == 429


async def test_budget_is_enforced_end_to_end(gateway):
    body = dict(org_id="tight", prompt="How do I scale Kubernetes pods horizontally?", token_budget=15)
    assert (await ask(gateway.client, **body)).status_code == 200
    assert (await ask(gateway.client, **body)).status_code == 429


@pytest.fixture
def auth_on(monkeypatch):
    monkeypatch.setattr(config, "API_KEYS", {"key-a": "org_a"})
    monkeypatch.setattr(config, "ORG_TOKEN_BUDGET_PER_MIN", 15)


async def test_missing_or_wrong_key_is_rejected(gateway, auth_on):
    prompt = "How do I scale Kubernetes pods horizontally?"
    assert (await ask(gateway.client, prompt=prompt)).status_code == 401
    bad = {"Authorization": "Bearer nope"}
    assert (await ask(gateway.client, headers=bad, prompt=prompt)).status_code == 401
    resp = await gateway.client.post("/embed", json={"text": "hi"})
    assert resp.status_code == 401


async def test_org_and_budget_come_from_the_key_not_the_body(gateway, auth_on):
    headers = {"Authorization": "Bearer key-a"}
    body = dict(org_id="someone_else", prompt="How do I scale Kubernetes pods horizontally?",
                token_budget=1_000_000)
    assert (await ask(gateway.client, headers=headers, **body)).status_code == 200
    assert await gateway.redis.get("rate_limit:tokens:org_a") is not None
    assert await gateway.redis.get("rate_limit:tokens:someone_else") is None
    # Server budget (15) applies, not the 1M the client asked for.
    assert (await ask(gateway.client, headers=headers, **body)).status_code == 429


def test_parse_api_keys():
    assert config.parse_api_keys("k1:org_a, k2:org_b") == {"k1": "org_a", "k2": "org_b"}
    assert config.parse_api_keys("") == {}
    with pytest.raises(ValueError):
        config.parse_api_keys("no-colon")
