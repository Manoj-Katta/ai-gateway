import os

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
# Requests with a higher temperature skip the cache. The default (2.0, OpenAI's
# maximum) caches everything; temperature is always part of the cache key.
CACHE_MAX_TEMPERATURE = float(os.getenv("CACHE_MAX_TEMPERATURE", 2.0))

# Streaming: max wait for the first byte and between chunks.
UPSTREAM_TIMEOUT_S = float(os.getenv("UPSTREAM_TIMEOUT_S", 8.0))
# Non-streaming: max wait for the whole completion.
UPSTREAM_REQUEST_TIMEOUT_S = float(os.getenv("UPSTREAM_REQUEST_TIMEOUT_S", 120.0))

# Answer tokens reserved up front when the request sets no max_tokens. The
# reservation is settled against real usage once the answer is done.
DEFAULT_COMPLETION_RESERVE = int(os.getenv("DEFAULT_COMPLETION_RESERVE", 1024))
# Ask the provider for usage in streams (stream_options.include_usage) so
# billing uses real counts. Disable for providers that reject stream_options.
UPSTREAM_STREAM_USAGE = os.getenv("UPSTREAM_STREAM_USAGE", "true").lower() not in ("0", "false", "no")

# Circuit breaker: after this many consecutive provider failures (502/504),
# fail fast with 503 for CIRCUIT_COOLDOWN_S, then let one trial request through.
CIRCUIT_FAILURE_THRESHOLD = int(os.getenv("CIRCUIT_FAILURE_THRESHOLD", 5))
CIRCUIT_COOLDOWN_S = float(os.getenv("CIRCUIT_COOLDOWN_S", 30.0))

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

# Any OpenAI-compatible provider (OpenAI, Groq, Together, OpenRouter, Ollama, vLLM).
# With no base URL and no provider key, the gateway uses a built-in mock provider.
UPSTREAM_API_KEY = (
    os.getenv("UPSTREAM_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
)
UPSTREAM_BASE_URL = os.getenv("UPSTREAM_BASE_URL") or (
    "https://api.groq.com/openai/v1"
    if os.getenv("GROQ_API_KEY")
    else "https://api.openai.com/v1"
    if os.getenv("OPENAI_API_KEY")
    else None
)

DEV_DEFAULT_ORG = "org_default"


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


# When set, callers must send `Authorization: Bearer <key>` and the org comes from
# the key. When empty, the gateway runs in dev mode: any bearer token is accepted
# and the org comes from the `X-Org-Id` header.
API_KEYS: dict[str, str] = parse_api_keys(os.getenv("GATEWAY_API_KEYS"))


def estimate_tokens(text: str) -> int:
    """Heuristic token estimation (~4 characters per token)."""
    return max(1, len(text) // 4)
