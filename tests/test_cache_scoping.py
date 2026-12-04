from app import cache
from tests.conftest import ask, cached_points

Q = "How do I scale Kubernetes pods horizontally?"


async def test_answers_are_not_shared_across_orgs(gateway):
    assert (await ask(gateway.client, org_id="org_a", prompt=Q)).headers["x-cache"] == "MISS"
    assert (await ask(gateway.client, org_id="org_b", prompt=Q)).headers["x-cache"] == "MISS"
    assert (await ask(gateway.client, org_id="org_a", prompt=Q)).headers["x-cache"] == "HIT"


async def test_answers_are_not_shared_across_models(gateway):
    await ask(gateway.client, prompt=Q, model="model-small")
    resp = await ask(gateway.client, prompt=Q, model="model-large")
    assert resp.headers["x-cache"] == "MISS"


def convo(history_question, followup):
    return [
        {"role": "user", "content": history_question},
        {"role": "assistant", "content": "Here is a plan. Shall I go ahead?"},
        {"role": "user", "content": followup},
    ]


async def test_same_followup_in_different_conversations_does_not_hit(gateway):
    followup = "yes go ahead please"
    first = convo("Should I delete the staging database?", followup)
    second = convo("Should I rename the README file?", followup)

    assert (await ask(gateway.client, messages=first)).headers["x-cache"] == "MISS"
    assert (await ask(gateway.client, messages=second)).headers["x-cache"] == "MISS"


async def test_same_followup_in_same_conversation_hits(gateway):
    messages = convo("Should I rename the README file?", "yes go ahead please")
    await ask(gateway.client, messages=messages)
    assert (await ask(gateway.client, messages=messages)).headers["x-cache"] == "HIT"


async def test_short_messages_bypass_the_cache(gateway):
    for _ in range(2):
        resp = await ask(gateway.client, prompt="yes")
        assert resp.headers["x-cache"] == "BYPASS"
    assert await cached_points() == 0


async def test_prompts_longer_than_embedding_window_bypass_the_cache(gateway):
    long_prompt = "Review this log output please. " + "x" * 4000
    resp = await ask(gateway.client, prompt=long_prompt)
    assert resp.headers["x-cache"] == "BYPASS"
    assert await cached_points() == 0


async def test_expired_entries_are_ignored(gateway, monkeypatch):
    await ask(gateway.client, prompt=Q)
    monkeypatch.setattr(cache, "CACHE_TTL_SECONDS", 0)
    assert (await ask(gateway.client, prompt=Q)).headers["x-cache"] == "MISS"


async def test_request_needs_exactly_one_of_prompt_or_messages(gateway):
    assert (await ask(gateway.client)).status_code == 422
    both = await ask(gateway.client, prompt=Q, messages=[{"role": "user", "content": Q}])
    assert both.status_code == 422


async def test_last_message_must_be_from_user(gateway):
    resp = await ask(gateway.client, messages=[{"role": "assistant", "content": "hi there friend"}])
    assert resp.status_code == 422
