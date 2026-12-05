# High-Performance AI Gateway (Semantic Cache + Token Rate Limiter)

A drop-in, **OpenAI-compatible** LLM proxy built with **FastAPI**, **Qdrant**, **Redis (Lua)**, and **Sentence-Transformers**. Point any OpenAI SDK at it by changing `base_url`: repeated questions are answered from a semantic cache, and every org gets an atomic per-minute token budget.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="gw-key-123")
client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[{"role": "user", "content": "How do I scale Kubernetes pods horizontally?"}],
)
```

---

## When to use it

**Good fit:** many users asking similar standalone questions: support or FAQ bots, internal docs Q&A, search front-ends, batch classification or extraction over repetitive inputs.

**Poor fit:** coding agents, long multi-turn chats, personalised answers, tool-calling agents. These requests either bypass the cache automatically or would rarely hit. Use your provider's prompt caching for those.

---

## System Architecture

```mermaid
flowchart TD
    Client([OpenAI SDK\nPOST /v1/chat/completions]) --> RL{Redis + Lua\nToken Rate Limiter}

    RL -- "Budget Exceeded" --> HTTP429([HTTP 429 + Retry-After])
    RL -- "Tokens Reserved" --> Policy{Cache policy}

    Policy -- "tools / images / n>1 /\nshort or long message" --> Upstream
    Policy -- "cacheable" --> Embed[Sentence-Transformers\nall-MiniLM-L6-v2]

    Embed --> Qdrant[(Qdrant\nfiltered by org + model + context)]

    Qdrant -- "Similarity >= 0.90\n(CACHE HIT)" --> Hit[OpenAI-shaped response\nX-Cache: HIT, usage = 0]
    Qdrant -- "Similarity < 0.90\n(CACHE MISS)" --> Upstream[Any OpenAI-compatible provider\nOpenAI / Groq / Ollama / vLLM ...]

    Upstream -- "Timeout / 5xx" --> Err([502 / 504 in OpenAI error format])
    Upstream -- "finish_reason = stop" --> Upsert[Charge completion tokens\n& store answer]

    Hit --> ClientOut([JSON or SSE stream])
    Upstream --> ClientOut
```

---

## Project Structure

```text
ai-gateway/
├── app/
│   ├── config.py         # Environment configuration
│   ├── openai_schema.py  # OpenAI request model and response/chunk builders
│   ├── cache_policy.py   # Which requests may be cached, and the cache key
│   ├── cache.py          # SentenceTransformer encoding & filtered Qdrant lookup
│   ├── upstream.py       # OpenAI-compatible provider client + local mock provider
│   ├── gateway.py        # Request flow: rate limit -> cache -> provider
│   ├── rate_limiter.py   # Atomic Redis Lua token budget
│   └── errors.py         # OpenAI-format error responses
├── main.py               # FastAPI routes and auth
├── benchmark.py          # Concurrent load & rate-limiter check (httpx)
├── tests/                # pytest suite, driven through the official OpenAI SDK
├── Dockerfile
└── docker-compose.yaml   # Gateway + Qdrant + Redis
```

---

## Behaviour

**API.** `POST /v1/chat/completions` with the standard OpenAI body, streaming (`"stream": true`) or not. Parameters the gateway doesn't act on (`top_p`, `seed`, provider extras...) pass through to the provider unchanged.

**Cache.**
- An answer is reused only when the **org, the conversation before the last message, and every request parameter** (model, `temperature`, `max_tokens`, provider extras, ...; only `stream`, `stream_options`, `user`, `metadata` and `store` are ignored) all match, and the last message is semantically similar (cosine ≥ 0.90). A "yes, go ahead" in one conversation is never answered with another conversation's reply.
- Requests **bypass** the cache when they use tools, include tool calls or non-text content, set `n > 1` or `logprobs`, have a very short or very long last message, exceed `CACHE_MAX_TEMPERATURE`, or send `X-Cache-Control: no-cache`.
- Only complete answers (`finish_reason: "stop"`, no tool calls) are stored. Errors, truncated answers and interrupted streams never are.
- Cache hits return the normal response shape with `usage` set to zero, because nothing was spent with the provider.

**Token budget.** Each request reserves its prompt plus room for the answer (`max_tokens` per choice, or `DEFAULT_COMPLETION_RESERVE`), capped at what's left of the org's budget, in one atomic Lua call. Once the answer is done, the reservation is replaced with the provider's reported usage, or with an estimate when the provider sends none. Failed requests release the answer reservation, and cache hits are billed for the prompt only.

**Response headers.** `X-Cache: HIT | MISS | BYPASS`, `X-Cache-Bypass-Reason`, `X-Similarity-Score`, `X-Lookup-Latency-Ms`, `X-Tokens-Remaining`.

**Errors** use OpenAI's format, so SDKs raise their usual exceptions and retry as normal: 400 invalid request, 401 bad key, 429 over budget (with `Retry-After`), 502 provider error, 503 circuit open (with `Retry-After`), 504 provider timeout. A failure after streaming has started is sent as an error event.

**Circuit breaker.** After `CIRCUIT_FAILURE_THRESHOLD` consecutive failures to connect to the provider, requests that need the provider fail fast with 503 and `Retry-After` for `CIRCUIT_COOLDOWN_S`, instead of each waiting for a timeout. Then one trial request goes through: success closes the circuit, failure reopens it. Cache hits keep working while it's open.

**Other endpoints.** `GET /v1/models` returns the provider's model list (used by many tools on startup). `GET /health` reports Qdrant, Redis and circuit state; it returns 503 only when Qdrant is down, since requests can't be served without it.

**Auth.** With `GATEWAY_API_KEYS="key1:org_a,key2:org_b"` set, callers must send `Authorization: Bearer <key>` and the org comes from the key. Without it the gateway runs in dev mode: any key is accepted and the org comes from the `X-Org-Id` header.

---

## Configuration

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `UPSTREAM_BASE_URL` | OpenAI or Groq, based on which key is set | Any OpenAI-compatible endpoint, e.g. `http://localhost:11434/v1` for Ollama |
| `UPSTREAM_API_KEY` | `GROQ_API_KEY` / `OPENAI_API_KEY` | Provider key. With no URL and no key, a built-in mock provider answers. |
| `GATEWAY_API_KEYS` | *(empty: dev mode)* | `key:org` pairs, comma-separated |
| `ORG_TOKEN_BUDGET_PER_MIN` | `5000` | Per-org token budget per minute |
| `DEFAULT_COMPLETION_RESERVE` | `1024` | Answer tokens reserved up front when a request sets no `max_tokens` |
| `UPSTREAM_STREAM_USAGE` | `true` | Ask the provider for usage in streams; set `false` for providers that reject `stream_options` |
| `CIRCUIT_FAILURE_THRESHOLD` | `5` | Consecutive failures to connect to the provider before the circuit opens |
| `CIRCUIT_COOLDOWN_S` | `30` | How long an open circuit fails fast before one trial request |
| `CACHE_TTL_SECONDS` | `86400` | Ignore cached answers older than this |
| `MIN_CACHEABLE_WORDS` | `3` | Shorter messages bypass the cache |
| `CACHE_MAX_TEMPERATURE` | `2.0` | Requests with a higher temperature bypass the cache |
| `UPSTREAM_TIMEOUT_S` | `8.0` | Streaming: max wait for the first byte and between chunks |
| `UPSTREAM_REQUEST_TIMEOUT_S` | `120` | Non-streaming: max wait for the whole answer |

---

## Benchmark Results

Measured with `benchmark.py` (`httpx.AsyncClient`, 50 requests, concurrency = 4, mixed exact and paraphrased queries) on v1.0. Re-run after upgrading.

| Metric | Result | Target |
| :--- | :--- | :--- |
| **Single-Request Cache Hit TTFT** | **52.8 ms** | `< 150 ms` |
| **Concurrent Cache Hit TTFT (p50)** | **119.1 ms** | `< 150 ms` |
| **Concurrent Cache Hit TTFT (p95)** | **166.2 ms** | `< 200 ms` |
| **Throughput (Concurrency = 4)** | **31.2 req/s** | `> 20 req/s` |
| **Paraphrase Cache Hit Rate** | **100.0%** | `> 90%` |
| **Redis + Lua Rate Limit Rejection** | **5.2 ms** | `< 10 ms` |

---

## Quick Start

### Option A: Run Entire Stack in Docker
```bash
docker compose up --build -d          # set OPENAI_API_KEY or GROQ_API_KEY first, or use the mock
python benchmark.py
```

### Option B: Local Development (Qdrant & Redis in Docker, FastAPI on Host)
```bash
docker compose up -d qdrant redis
pip install -r requirements.txt
uvicorn main:app --reload
python benchmark.py
```

### Tests
No Docker needed: tests use in-memory Qdrant, fakeredis and a stub embedder, and drive the gateway through the official OpenAI SDK.
```bash
pip install -r requirements-dev.txt
pytest
```
