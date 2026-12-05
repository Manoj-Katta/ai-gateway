"""HttpUpstream against a mocked provider: status mapping, SSE parsing, timeouts."""

import json

import httpx
import pytest

from app.errors import GatewayError
from app.openai_schema import completion_chunks, completion_object, usage_object
from app.upstream import HttpUpstream, MockUpstream

BODY = {"model": "m", "messages": [{"role": "user", "content": "hello there friend"}]}


def provider(handler):
    return HttpUpstream(
        "https://llm.example/v1", "sk-test", idle_timeout=1, request_timeout=1,
        transport=httpx.MockTransport(handler),
    )


def sse_body(chunks, tail="data: [DONE]\n\n"):
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + tail


async def test_forwards_body_path_and_credentials():
    seen = {}

    def handler(request):
        seen.update(url=str(request.url), auth=request.headers["authorization"], body=json.loads(request.content))
        return httpx.Response(200, json=completion_object("m", "hi", "stop", usage_object(1, 1)))

    resp = await provider(handler).complete({**BODY, "top_k": 3})
    assert resp["choices"][0]["message"]["content"] == "hi"
    assert seen["url"] == "https://llm.example/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["top_k"] == 3 and seen["body"]["stream"] is False


async def test_parses_stream():
    chunks = list(completion_chunks("m", "hello world", "stop", None))
    up = provider(lambda r: httpx.Response(200, text=": keepalive\n\n" + sse_body(chunks)))
    got = [c async for c in up.stream(BODY)]
    assert got == chunks


@pytest.mark.parametrize(
    "status, expected",
    [(400, 400), (404, 404), (422, 400), (401, 502), (429, 429), (500, 502), (503, 502)],
)
async def test_status_mapping(status, expected):
    up = provider(lambda r: httpx.Response(status, json={"error": {"message": "nope"}}))
    with pytest.raises(GatewayError) as exc:
        await up.complete(BODY)
    assert exc.value.status == expected
    with pytest.raises(GatewayError) as exc:
        [c async for c in up.stream(BODY)]
    assert exc.value.status == expected


async def test_timeouts_and_connection_errors():
    def timeout(r):
        raise httpx.ReadTimeout("slow", request=r)

    def refused(r):
        raise httpx.ConnectError("refused", request=r)

    with pytest.raises(GatewayError) as exc:
        await provider(timeout).complete(BODY)
    assert exc.value.status == 504
    with pytest.raises(GatewayError) as exc:
        [c async for c in provider(refused).stream(BODY)]
    assert exc.value.status == 502


async def test_error_event_mid_stream():
    first = next(completion_chunks("m", "x", "stop", None))
    up = provider(lambda r: httpx.Response(200, text=sse_body([first, {"error": {"message": "overloaded"}}])))
    got = []
    with pytest.raises(GatewayError, match="overloaded"):
        async for c in up.stream(BODY):
            got.append(c)
    assert got == [first]


async def test_mock_upstream_shapes():
    mock = MockUpstream()
    resp = await mock.complete(BODY)
    assert resp["object"] == "chat.completion" and resp["usage"]["total_tokens"] > 0
    chunks = [c async for c in mock.stream({**BODY, "stream_options": {"include_usage": True}})]
    assert chunks[-1]["usage"] is not None
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"


async def test_non_object_json_is_502():
    with pytest.raises(GatewayError) as exc:
        await provider(lambda r: httpx.Response(200, json=["not", "an", "object"])).complete(BODY)
    assert exc.value.status == 502
