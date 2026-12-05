import hashlib
import json
import os
from typing import Literal

from pydantic import BaseModel, model_validator

COLLECTION_NAME = "llm_semantic_cache"
SIMILARITY_THRESHOLD = 0.90
ORG_TOKEN_BUDGET_PER_MIN = int(os.getenv("ORG_TOKEN_BUDGET_PER_MIN", 5000))
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Cached answers older than this are ignored on lookup.
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", 24 * 3600))
# Prompts shorter than this ("yes", "do it", "ok go") carry no meaning on their own
# and are never semantically cached.
MIN_CACHEABLE_WORDS = int(os.getenv("MIN_CACHEABLE_WORDS", 3))
# Upstream must produce its next chunk within this many seconds.
UPSTREAM_TIMEOUT_S = float(os.getenv("UPSTREAM_TIMEOUT_S", 8.0))

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

UPSTREAM_API_KEY = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
UPSTREAM_BASE_URL = (
    "https://api.groq.com/openai/v1" if os.getenv("GROQ_API_KEY") else None
)


def parse_api_keys(raw: str | None) -> dict[str, str]:
    """Parse GATEWAY_API_KEYS="key1:org_a,key2:org_b" into {key: org_id}."""
    keys: dict[str, str] = {}
    for pair in (raw or "").split(","):
        pair = pair.strip()
        if not pair:
            continue
        key, sep, org = pair.partition(":")
        if not sep or not key.strip() or not org.strip():
            raise ValueError(f"Malformed GATEWAY_API_KEYS entry: {pair!r}")
        keys[key.strip()] = org.strip()
    return keys


# When set, callers must send `Authorization: Bearer <key>`; org and budget come
# from the server, not the request body. When empty, the gateway runs in dev mode
# and trusts org_id / token_budget from the body.
API_KEYS: dict[str, str] = parse_api_keys(os.getenv("GATEWAY_API_KEYS"))


class EmbedRequest(BaseModel):
    text: str


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    org_id: str = "org_default"
    session_id: str | None = None  # accepted for compatibility; caching keys on context, not session
    prompt: str | None = None
    messages: list[Message] | None = None
    model: str = "llama-3.1-8b-instant"
    token_budget: int = ORG_TOKEN_BUDGET_PER_MIN

    @model_validator(mode="after")
    def normalise_messages(self):
        if (self.prompt is None) == (self.messages is None):
            raise ValueError("Send exactly one of `prompt` or `messages`.")
        if self.messages is None:
            self.messages = [Message(role="user", content=self.prompt)]
        if not self.messages or self.messages[-1].role != "user":
            raise ValueError("The last message must have role 'user'.")
        return self

    @property
    def last_user_message(self) -> str:
        return self.messages[-1].content


def context_hash(model: str, messages: list[Message]) -> str:
    """Hash of everything that shapes the answer except the final user message.

    Two requests may only share a cached answer when this hash matches, so a
    "yes" in one conversation can never be answered with a "yes" from another.
    """
    prefix = {
        "model": model,
        "history": [m.model_dump() for m in messages[:-1]],
    }
    return hashlib.sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest()


def is_cacheable(text: str) -> bool:
    return len(text.split()) >= MIN_CACHEABLE_WORDS


def estimate_tokens(text: str) -> int:
    """Heuristic token estimation (~4 characters per token)."""
    return max(1, len(text) // 4)
