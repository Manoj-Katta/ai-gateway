import hmac
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app import config
from app.cache import (
    close_cache,
    encode_prompt,
    fits_embedding_window,
    init_cache,
    query_semantic_cache,
)
from app.config import (
    SIMILARITY_THRESHOLD,
    ChatRequest,
    EmbedRequest,
    context_hash,
    estimate_tokens,
    is_cacheable,
)
from app.rate_limiter import close_redis, enforce_token_rate_limit, init_redis
from app.streaming import init_upstream_client, stream_cached_sse, stream_upstream_and_cache


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_cache()
    await init_redis()
    init_upstream_client()
    yield
    await close_cache()
    await close_redis()


app = FastAPI(
    title="High-Performance AI Gateway",
    version="1.1.0",
    lifespan=lifespan,
)


def authenticated_org(request: Request) -> str | None:
    """Org for the caller's API key, or None in dev mode (no keys configured)."""
    if not config.API_KEYS:
        return None
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer" and token:
        for key, org_id in config.API_KEYS.items():
            if hmac.compare_digest(token.encode(), key.encode()):
                return org_id
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid API key.",
        headers={"WWW-Authenticate": "Bearer"},
    )


@app.post("/embed")
async def create_embedding(req: EmbedRequest, _org: str | None = Depends(authenticated_org)):
    t0 = time.perf_counter()
    vector = await encode_prompt(req.text)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "dimensions": len(vector),
        "latency_ms": latency_ms,
        "embedding_preview": vector[:5],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, auth_org: str | None = Depends(authenticated_org)):
    t0 = time.perf_counter()

    # With API keys configured, org and budget come from the server, never the body.
    org_id = auth_org or req.org_id
    budget = config.ORG_TOKEN_BUDGET_PER_MIN if auth_org else req.token_budget

    # Rate limiting on the whole conversation, which is what upstream is billed for.
    prompt_tokens = sum(estimate_tokens(m.content) for m in req.messages)
    remaining_tokens = await enforce_token_rate_limit(org_id, prompt_tokens, budget)

    question = req.last_user_message
    ctx_hash = context_hash(req.model, req.messages)
    cacheable = is_cacheable(question) and fits_embedding_window(question)

    headers = {"X-Tokens-Remaining": str(remaining_tokens)}

    if not cacheable:
        headers["X-Cache"] = "BYPASS"
        return StreamingResponse(
            stream_upstream_and_cache(org_id, req.model, req.messages, ctx_hash, None),
            media_type="text/event-stream",
            headers=headers,
        )

    # Vector Generation & Cache Lookup, scoped to this org, model and conversation.
    vector = await encode_prompt(question)
    search_result = await query_semantic_cache(vector, org_id, req.model, ctx_hash)
    lookup_ms = round((time.perf_counter() - t0) * 1000, 2)
    top_score = search_result.points[0].score if search_result.points else 0.0
    headers["X-Similarity-Score"] = f"{top_score:.4f}"
    headers["X-Lookup-Latency-Ms"] = str(lookup_ms)

    if search_result.points and top_score >= SIMILARITY_THRESHOLD:
        headers["X-Cache"] = "HIT"
        return StreamingResponse(
            stream_cached_sse(search_result.points[0].payload["response"], top_score, lookup_ms),
            media_type="text/event-stream",
            headers=headers,
        )

    headers["X-Cache"] = "MISS"
    return StreamingResponse(
        stream_upstream_and_cache(org_id, req.model, req.messages, ctx_hash, vector),
        media_type="text/event-stream",
        headers=headers,
    )
