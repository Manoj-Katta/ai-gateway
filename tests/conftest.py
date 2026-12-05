import asyncio
import hashlib
from types import SimpleNamespace

import fakeredis
import httpx
import numpy as np
import openai
import pytest
from qdrant_client import AsyncQdrantClient

from app import cache, config, gateway, rate_limiter
from app.errors import GatewayError
from app.openai_schema import completion_chunks, completion_object, usage_object
from main import app

MODEL = "test-model"


class FakeEmbedder:
    """Deterministic bag-of-words embedder: same words -> same vector."""

    max_seq_length = 256
    tokenizer = None

    def encode(self, text: str, normalize_embeddings: bool = True):
        vec = np.zeros(config.EMBEDDING_DIM)
        for word in text.lower().split():
            idx = int(hashlib.md5(word.encode()).hexdigest(), 16) % config.EMBEDDING_DIM
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec


class FakeUpstream:
    """Scripted provider.

    `script` is a list of answer pieces; an Exception in it is raised at that
    point (at the start = the provider fails before sending anything).
    """

    def __init__(self, script=("The answer.",), finish_reason="stop", usage=None):
        self.script = list(script)
        self.finish_reason = finish_reason
        self.usage = usage
        self.bodies: list[dict] = []

    def _text(self):
        for item in self.script:
            if isinstance(item, Exception):
                raise item
        return "".join(self.script)

    async def complete(self, body):
        self.bodies.append(body)
        text = self._text()
        return completion_object(body["model"], text, self.finish_reason, self.usage or usage_object(10, 5))

    async def stream(self, body):
        self.bodies.append(body)
        if self.script and isinstance(self.script[0], Exception):
            raise self.script[0]
        include_usage = (body.get("stream_options") or {}).get("include_usage")
        text = "".join(p for p in self.script if isinstance(p, str))
        fail_at = next((i for i, p in enumerate(self.script) if isinstance(p, Exception)), None)
        sent = 0
        for chunk in completion_chunks(
            body["model"], text, self.finish_reason, (self.usage or usage_object(10, 5)) if include_usage else None
        ):
            content = chunk["choices"][0]["delta"].get("content") if chunk["choices"] else None
            if fail_at is not None and content:
                if len("".join(self.script[:fail_at])) <= sent:
                    raise self.script[fail_at]
                sent += len(content)
            yield chunk

    async def list_models(self):
        return {"object": "list", "data": [{"id": MODEL, "object": "model", "created": 0, "owned_by": "test"}]}

    async def aclose(self):
        pass


def upstream_error(status=502, message="provider down"):
    return GatewayError(status, message)


@pytest.fixture
async def gw(monkeypatch):
    cache.embedder = FakeEmbedder()
    cache.embed_lock = asyncio.Lock()
    cache.qdrant = AsyncQdrantClient(location=":memory:")
    await cache.ensure_collection()

    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    await rate_limiter.init_redis(redis)

    monkeypatch.setattr(gateway, "upstream", FakeUpstream())
    monkeypatch.setattr(gateway, "breaker", None)
    monkeypatch.setattr(config, "API_KEYS", {})
    monkeypatch.setattr(config, "ORG_TOKEN_BUDGET_PER_MIN", 1_000_000)

    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    def sdk(api_key="dev", **headers):
        return openai.AsyncOpenAI(
            base_url="http://test/v1",
            api_key=api_key,
            http_client=http,
            max_retries=0,
            default_headers=headers or None,
        )

    yield SimpleNamespace(http=http, redis=redis, sdk=sdk, set_upstream=lambda u: setattr(gateway, "upstream", u))

    await http.aclose()
    await cache.qdrant.close()
    await redis.aclose()


async def cached_points() -> int:
    return (await cache.qdrant.count(config.COLLECTION_NAME)).count


def user(text):
    return [{"role": "user", "content": text}]


async def create(client, **kwargs):
    """Call chat.completions.create and return (headers, parsed result)."""
    kwargs.setdefault("model", MODEL)
    raw = await client.chat.completions.with_raw_response.create(**kwargs)
    return raw.headers, raw.parse()


async def stream_text(client, **kwargs):
    """Stream a completion; return (headers, text, finish_reason, chunks)."""
    headers, stream = await create(client, stream=True, **kwargs)
    chunks = [c async for c in stream]
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    finish = next((c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason), None)
    return headers, text, finish, chunks
