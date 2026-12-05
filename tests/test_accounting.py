"""Reserve up front, settle against real usage."""

import asyncio

import openai
import pytest

from app import config, gateway, rate_limiter
from tests.conftest import FakeUpstream, create, stream_text, upstream_error, user

Q = "How do I scale Kubernetes pods horizontally?"
KEY = "rate_limit:tokens:{}"


async def used(gw, org):
    await asyncio.gather(*gateway._pending_charges)
    return int(await gw.redis.get(KEY.format(org)) or 0)


async def test_reservation_is_capped_at_remaining_budget(gw):
    remaining, reserved, window = await rate_limiter.enforce_token_rate_limit("o", 30, 1000, 100)
    assert (remaining, reserved) == (0, 100)
    # Settling to real usage frees the rest of the budget again.
    await rate_limiter.settle_tokens("o", reserved, 40, window)
    assert await used(gw, "o") == 40
    remaining, reserved, _ = await rate_limiter.enforce_token_rate_limit("o", 30, 1000, 100)
    assert (remaining, reserved) == (0, 60)


async def test_settle_never_goes_negative(gw):
    _, _, window = await rate_limiter.enforce_token_rate_limit("o", 10, 0, 100)
    await rate_limiter.settle_tokens("o", reserved=100, actual=0, window_id=window)
    assert await used(gw, "o") == 0


async def test_refund_never_lands_in_a_later_window(gw):
    _, reserved, old_window = await rate_limiter.enforce_token_rate_limit("o", 10, 1000, 2000)
    # The window expires while the answer streams; a new window starts.
    await gw.redis.delete(KEY.format("o"), KEY.format("o") + ":gen")
    await rate_limiter.enforce_token_rate_limit("o", 500, 0, 2000)
    await rate_limiter.settle_tokens("o", reserved, actual=20, window_id=old_window)
    assert await used(gw, "o") == 500  # the old reservation's refund isn't taken from it

    # Extra charges still apply to the current window.
    await rate_limiter.settle_tokens("o", reserved=10, actual=60, window_id=old_window)
    assert await used(gw, "o") == 550


@pytest.mark.parametrize("stream", [False, True])
async def test_org_is_billed_provider_usage_not_the_reservation(gw, stream):
    from app.openai_schema import usage_object

    gw.set_upstream(FakeUpstream(["The answer."], usage=usage_object(123, 45)))
    client = gw.sdk(**{"X-Org-Id": f"real_{stream}"})
    if stream:
        await stream_text(client, messages=user(Q), max_tokens=500)
    else:
        await create(client, messages=user(Q), max_tokens=500)
    assert await used(gw, f"real_{stream}") == 168


async def test_stream_asks_provider_for_usage_but_hides_it_from_client(gw):
    upstream = FakeUpstream()
    gw.set_upstream(upstream)
    _, _, _, chunks = await stream_text(gw.sdk(), messages=user(Q))
    assert upstream.bodies[0]["stream_options"] == {"include_usage": True}
    assert all(c.usage is None for c in chunks)

    _, _, _, chunks = await stream_text(gw.sdk(), messages=user(Q + " again please"),
                                        stream_options={"include_usage": True})
    assert chunks[-1].usage is not None


async def test_stream_usage_request_can_be_disabled(gw, monkeypatch):
    monkeypatch.setattr(config, "UPSTREAM_STREAM_USAGE", False)
    upstream = FakeUpstream()
    gw.set_upstream(upstream)
    await stream_text(gw.sdk(), messages=user(Q))
    assert "stream_options" not in upstream.bodies[0]


@pytest.mark.parametrize("stream", [False, True])
async def test_provider_error_releases_the_answer_reservation(gw, stream):
    gw.set_upstream(FakeUpstream([upstream_error(502)]))
    org = f"err_{stream}"
    with pytest.raises(openai.InternalServerError):
        if stream:
            await stream_text(gw.sdk(**{"X-Org-Id": org}), messages=user(Q))
        else:
            await create(gw.sdk(**{"X-Org-Id": org}), messages=user(Q))
    assert 0 < await used(gw, org) < 100  # prompt estimate only, not +1024


async def test_cache_hit_is_billed_prompt_only(gw):
    client = gw.sdk(**{"X-Org-Id": "hits"})
    await create(client, messages=user(Q))
    before = await used(gw, "hits")
    headers, _ = await create(client, messages=user(Q))
    assert headers["x-cache"] == "HIT"
    assert 0 < await used(gw, "hits") - before < 100


async def test_reserve_scales_with_n_and_max_tokens():
    assert gateway._completion_reserve({"max_tokens": 50}) == 50
    assert gateway._completion_reserve({"max_completion_tokens": 70, "max_tokens": 50}) == 70
    assert gateway._completion_reserve({"max_tokens": 50, "n": 3}) == 150
    assert gateway._completion_reserve({}) == config.DEFAULT_COMPLETION_RESERVE
