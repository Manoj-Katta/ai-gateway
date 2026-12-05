import httpx
import openai
import pytest

from app import cache, config, gateway
from app.circuit_breaker import BreakerUpstream, CircuitBreaker
from app.errors import GatewayError
from app.upstream import HttpUpstream
from tests.conftest import MODEL, FakeUpstream, create, stream_text, user

Q = "How do I scale Kubernetes pods horizontally?"


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def fail(breaker, status=502, trial=False, fault=True):
    breaker.record(GatewayError(status, "x", provider_fault=fault), trial)


# --- breaker state machine ---------------------------------------------------


def test_opens_after_consecutive_provider_faults_only():
    b = CircuitBreaker(3, 30, clock=Clock())
    fail(b); fail(b)
    b.record(None, False)  # a success resets the count
    fail(b); fail(b)
    assert b.state == "closed"
    fail(b, status=400, fault=False); fail(b, status=429, fault=False)  # provider is up
    fail(b, status=502, fault=False)  # caller-triggerable, e.g. a forbidden model
    assert b.state == "closed"
    fail(b); fail(b); fail(b, status=504)
    assert b.state == "open"


def test_open_circuit_rejects_with_retry_after():
    clock = Clock()
    b = CircuitBreaker(1, 30, clock=clock)
    fail(b)
    clock.now += 10
    with pytest.raises(GatewayError) as exc:
        b.acquire()
    assert exc.value.status == 503
    assert exc.value.headers["Retry-After"] == "20"


def test_half_open_allows_one_trial_then_closes_or_reopens():
    clock = Clock()
    b = CircuitBreaker(1, 30, clock=clock)
    fail(b)
    clock.now += 30
    assert b.state == "half_open"
    assert b.acquire() is True
    with pytest.raises(GatewayError):
        b.acquire()  # only one trial at a time
    fail(b, trial=True)
    assert b.state == "open"  # trial failed: another full cooldown

    clock.now += 30
    assert b.acquire() is True
    b.record(None, trial=True)
    assert b.state == "closed"
    assert b.acquire() is False


def test_released_trial_lets_the_next_request_try():
    clock = Clock()
    b = CircuitBreaker(1, 30, clock=clock)
    fail(b)
    clock.now += 30
    b.release(b.acquire())
    assert b.acquire() is True


# --- breaker through the gateway ----------------------------------------------


@pytest.mark.parametrize("stream", [False, True])
async def test_gateway_fails_fast_once_circuit_opens(gw, monkeypatch, stream):
    inner = FakeUpstream([GatewayError(502, "provider down", provider_fault=True)])
    breaker = CircuitBreaker(2, 30)
    gw.set_upstream(BreakerUpstream(inner, breaker))
    monkeypatch.setattr(gateway, "breaker", breaker)
    call = stream_text if stream else create

    for _ in range(2):
        with pytest.raises(openai.InternalServerError) as exc:
            await call(gw.sdk(), messages=user(Q))
        assert exc.value.status_code == 502
    with pytest.raises(openai.InternalServerError) as exc:
        await call(gw.sdk(), messages=user(Q))
    assert exc.value.status_code == 503
    assert int(exc.value.response.headers["retry-after"]) > 0
    assert len(inner.bodies) == 2  # the provider wasn't called a third time


async def test_client_disconnect_during_trial_releases_it(gw):
    clock = Clock()
    breaker = CircuitBreaker(1, 30, clock=clock)
    fail(breaker)
    clock.now += 30
    up = BreakerUpstream(FakeUpstream([GatewayError(502, "x", provider_fault=True)]), breaker)
    stream = up.stream({"model": "m", "messages": user(Q)})
    # Simulate a disconnect before any verdict: open the generator, then close it.
    gen = stream.__aiter__()
    await gen.aclose()
    assert breaker.acquire() is True


async def test_stream_trial_succeeds_on_first_chunk_not_at_the_end(gw):
    clock = Clock()
    breaker = CircuitBreaker(1, 30, clock=clock)
    fail(breaker)
    clock.now += 30
    up = BreakerUpstream(FakeUpstream(["word " * 20]), breaker)
    stream = up.stream({"model": "m", "messages": user(Q)})
    await stream.__anext__()  # a slow client is still reading...
    assert breaker.state == "closed"  # ...but the trial already succeeded
    await stream.aclose()


def test_non_fault_errors_neither_close_the_circuit_nor_reset_the_count():
    clock = Clock()
    b = CircuitBreaker(2, 30, clock=clock)
    fail(b)
    fail(b, status=400, fault=False)  # a caller's bad request in between...
    fail(b)  # ...doesn't reset the count
    assert b.state == "open"

    clock.now += 30
    trial = b.acquire()
    fail(b, status=504, trial=trial, fault=False)  # trial hits a read timeout
    assert b.state == "half_open"  # not closed
    assert b.acquire() is True  # slot released for the next trial


async def test_errors_after_the_stream_started_dont_count(gw):
    breaker = CircuitBreaker(1, 30)
    up = BreakerUpstream(
        FakeUpstream(["word " * 20, GatewayError(502, "dropped", provider_fault=True), "never"]), breaker
    )
    with pytest.raises(GatewayError):
        [c async for c in up.stream({"model": "m", "messages": user(Q)})]
    assert breaker.state == "closed"


def test_stuck_trial_is_abandoned_after_a_cooldown():
    clock = Clock()
    b = CircuitBreaker(1, 30, clock=clock)
    fail(b)
    clock.now += 30
    assert b.acquire() is True  # trial never reports back
    clock.now += 30
    assert b.acquire() is True


@pytest.mark.parametrize(
    "handler, fault",
    [
        # Can't connect: the only provider faults.
        (lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused", request=r)), True),
        (lambda r: (_ for _ in ()).throw(httpx.ConnectTimeout("no route", request=r)), True),
        # A caller can cause all of these with what they send.
        (lambda r: httpx.Response(500, text="boom"), False),
        (lambda r: httpx.Response(503, text="model overloaded"), False),
        (lambda r: httpx.Response(504, text="generation too long for proxy"), False),
        (lambda r: httpx.Response(403, json={"error": {"message": "model not allowed"}}), False),
        (lambda r: httpx.Response(400, json={"error": {"message": "bad"}}), False),
        (lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("long answer", request=r)), False),
        (lambda r: (_ for _ in ()).throw(httpx.PoolTimeout("pool full of slow streams", request=r)), False),
        (lambda r: (_ for _ in ()).throw(httpx.ReadError("reset after huge body", request=r)), False),
    ],
)
async def test_only_provider_side_failures_are_faults(handler, fault):
    up = HttpUpstream("https://llm.example/v1", "k", idle_timeout=1, request_timeout=1,
                      transport=httpx.MockTransport(handler))
    with pytest.raises(GatewayError) as exc:
        await up.complete({"model": "m", "messages": user(Q)})
    assert exc.value.provider_fault is fault


# --- /v1/models -------------------------------------------------------------------


async def test_models_lists_provider_models(gw):
    models = await gw.sdk().models.list()
    assert [m.id for m in models.data] == [MODEL]


async def test_models_requires_auth_when_keys_set(gw, monkeypatch):
    monkeypatch.setattr(config, "API_KEYS", {"key-a": "org_a"})
    with pytest.raises(openai.AuthenticationError):
        await gw.sdk(api_key="nope").models.list()


async def test_http_upstream_list_models():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"object": "list", "data": [{"id": "gpt-x", "object": "model"}]})

    up = HttpUpstream("https://llm.example/v1", "k", idle_timeout=1, request_timeout=1,
                      transport=httpx.MockTransport(handler))
    assert (await up.list_models())["data"][0]["id"] == "gpt-x"
    assert seen["url"] == "https://llm.example/v1/models"

    bad = HttpUpstream("https://llm.example/v1", "k", idle_timeout=1, request_timeout=1,
                       transport=httpx.MockTransport(lambda r: httpx.Response(500, text="boom")))
    with pytest.raises(GatewayError) as exc:
        await bad.list_models()
    assert exc.value.status == 502


# --- /health ----------------------------------------------------------------------


async def test_health_ok(gw):
    resp = await gw.http.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "checks": {"qdrant": "ok", "redis": "ok", "upstream_circuit": "n/a"}}


async def test_health_degraded_when_redis_down_or_circuit_open(gw, monkeypatch):
    async def broken():
        raise ConnectionError("redis down")

    monkeypatch.setattr(gw.redis, "ping", broken)
    breaker = CircuitBreaker(1, 30)
    fail(breaker)
    monkeypatch.setattr(gateway, "breaker", breaker)
    resp = await gw.http.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "degraded"
    assert resp.json()["checks"]["redis"] == "down"
    assert resp.json()["checks"]["upstream_circuit"] == "open"


async def test_health_503_when_qdrant_down(gw, monkeypatch):
    async def broken():
        raise ConnectionError("qdrant down")

    monkeypatch.setattr(cache.qdrant, "get_collections", broken)
    resp = await gw.http.get("/health")
    assert resp.status_code == 503
    assert resp.json()["checks"]["qdrant"] == "down"
