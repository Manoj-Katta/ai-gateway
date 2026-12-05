import asyncio
import hashlib
import json
from types import SimpleNamespace

import fakeredis
import httpx
import numpy as np
import pytest
from qdrant_client import AsyncQdrantClient

from app import cache, config, rate_limiter, streaming
from main import app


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


def chunk(text):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


class FakeLLM:
    """Stands in for AsyncOpenAI. `script` is a list of str pieces, Exceptions, or ("sleep", s)."""

    def __init__(self, script):
        self.script = script
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        script = self.script

        async def gen():
            for item in script:
                if isinstance(item, Exception):
                    raise item
                if isinstance(item, tuple) and item[0] == "sleep":
                    await asyncio.sleep(item[1])
                    continue
                yield chunk(item)

        return gen()


@pytest.fixture
async def gateway(monkeypatch):
    cache.embedder = FakeEmbedder()
    cache.embed_lock = asyncio.Lock()
    cache.qdrant = AsyncQdrantClient(location=":memory:")
    await cache.ensure_collection()

    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    await rate_limiter.init_redis(redis)

    streaming.llm_client = None
    monkeypatch.setattr(config, "API_KEYS", {})

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield SimpleNamespace(client=client, redis=redis)

    await cache.qdrant.close()
    await redis.aclose()


async def cached_points() -> int:
    return (await cache.qdrant.count(config.COLLECTION_NAME)).count


def sse_text(body: str) -> str:
    """Reassemble the answer text from an SSE body."""
    out = []
    for line in body.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        out.append(json.loads(line[len("data: "):])["choices"][0]["delta"]["content"])
    return "".join(out)


async def ask(client, headers=None, **body):
    body.setdefault("token_budget", 1_000_000)
    resp = await client.post("/v1/chat/completions", json=body, headers=headers or {})
    return resp
