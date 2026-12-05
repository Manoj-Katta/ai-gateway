import pytest

from app import cache, cache_policy
from tests.conftest import FakeUpstream, cached_points, create, stream_text, user

Q = "How do I scale Kubernetes pods horizontally?"


async def hit_after_seed(client, **kwargs):
    await create(client, **kwargs)
    headers, _ = await create(client, **kwargs)
    return headers["x-cache"]


async def test_answers_are_not_shared_across_orgs(gw):
    org_a, org_b = gw.sdk(**{"X-Org-Id": "a"}), gw.sdk(**{"X-Org-Id": "b"})
    assert (await create(org_a, messages=user(Q)))[0]["x-cache"] == "MISS"
    assert (await create(org_b, messages=user(Q)))[0]["x-cache"] == "MISS"
    assert (await create(org_a, messages=user(Q)))[0]["x-cache"] == "HIT"


async def test_answers_are_not_shared_across_models(gw):
    client = gw.sdk()
    await create(client, model="model-small", messages=user(Q))
    headers, _ = await create(client, model="model-large", messages=user(Q))
    assert headers["x-cache"] == "MISS"


async def test_answer_shaping_params_are_part_of_the_key(gw):
    client = gw.sdk()
    await create(client, messages=user(Q), temperature=0)
    assert (await create(client, messages=user(Q), temperature=1))[0]["x-cache"] == "MISS"
    assert (await create(client, messages=user(Q), temperature=0, max_tokens=10))[0]["x-cache"] == "MISS"
    assert (await create(client, messages=user(Q), temperature=0))[0]["x-cache"] == "HIT"


def convo(history_question, followup):
    return [
        {"role": "user", "content": history_question},
        {"role": "assistant", "content": "Here is a plan. Shall I go ahead?"},
        {"role": "user", "content": followup},
    ]


async def test_same_followup_in_different_conversations_does_not_hit(gw):
    client = gw.sdk()
    followup = "yes go ahead please"
    await create(client, messages=convo("Should I delete the staging database?", followup))
    headers, _ = await create(client, messages=convo("Should I rename the README file?", followup))
    assert headers["x-cache"] == "MISS"


async def test_same_followup_in_same_conversation_hits(gw):
    messages = convo("Should I rename the README file?", "yes go ahead please")
    assert await hit_after_seed(gw.sdk(), messages=messages) == "HIT"


TOOL = {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        (dict(messages=user("yes")), "too short"),
        (dict(messages=user("Review this log output please. " + "x" * 4000)), "embedding window"),
        (dict(messages=user(Q), tools=[TOOL]), "`tools`"),
        (dict(messages=user(Q), n=2), "`n`"),
        (dict(messages=user(Q), logprobs=True), "`logprobs`"),
        (
            dict(messages=[{"role": "user", "content": [
                {"type": "text", "text": Q},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            ]}]),
            "non-text",
        ),
        (
            dict(messages=[
                {"role": "user", "content": Q},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "42"},
                {"role": "user", "content": "and what does that mean"},
            ]),
            "tool calls",
        ),
    ],
)
async def test_uncacheable_requests_bypass(gw, kwargs, reason):
    client = gw.sdk()
    for _ in range(2):
        headers, _ = await create(client, **kwargs)
        assert headers["x-cache"] == "BYPASS"
        assert reason in headers["x-cache-bypass-reason"]
    assert await cached_points() == 0


async def test_text_parts_count_as_text(gw):
    messages = [{"role": "user", "content": [{"type": "text", "text": Q}]}]
    assert await hit_after_seed(gw.sdk(), messages=messages) == "HIT"


async def test_no_cache_header_bypasses(gw):
    client = gw.sdk(**{"X-Cache-Control": "no-cache"})
    assert await hit_after_seed(client, messages=user(Q)) == "BYPASS"
    assert await cached_points() == 0


async def test_temperature_cap(gw, monkeypatch):
    monkeypatch.setattr(cache_policy.config, "CACHE_MAX_TEMPERATURE", 0.5)
    headers, _ = await create(gw.sdk(), messages=user(Q), temperature=0.9)
    assert headers["x-cache"] == "BYPASS"


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
async def test_incomplete_answers_are_not_stored(gw, finish_reason):
    gw.set_upstream(FakeUpstream(["cut off mid"], finish_reason=finish_reason))
    client = gw.sdk()
    await create(client, messages=user(Q))
    await stream_text(client, messages=user(Q))
    assert await cached_points() == 0


async def test_expired_entries_are_ignored(gw, monkeypatch):
    client = gw.sdk()
    await create(client, messages=user(Q))
    monkeypatch.setattr(cache, "CACHE_TTL_SECONDS", 0)
    assert (await create(client, messages=user(Q)))[0]["x-cache"] == "MISS"
