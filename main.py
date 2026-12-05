import asyncio
import hmac
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from app import cache, config, gateway, rate_limiter
from app.cache import close_cache, encode_prompt, init_cache
from app.errors import GatewayError, install_error_handlers
from app.openai_schema import ChatCompletionRequest
from app.rate_limiter import close_redis, init_redis
from pydantic import BaseModel


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_cache()
    await init_redis()
    gateway.init_upstream()
    yield
    await gateway.close_upstream()
    await close_cache()
    await close_redis()


app = FastAPI(
    title="High-Performance AI Gateway",
    version="2.0.0",
    lifespan=lifespan,
)
install_error_handlers(app)


def caller_org(request: Request) -> str:
    """Org for this request.

    With GATEWAY_API_KEYS set, the org comes from the bearer key. In dev mode
    any bearer token is accepted and the org comes from `X-Org-Id`.
    """
    if not config.API_KEYS:
        return request.headers.get("x-org-id") or config.DEV_DEFAULT_ORG
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer" and token:
        for key, org_id in config.API_KEYS.items():
            if hmac.compare_digest(token.encode(), key.encode()):
                return org_id
    raise GatewayError(
        401,
        "Missing or invalid API key.",
        code="invalid_api_key",
        headers={"WWW-Authenticate": "Bearer"},
    )


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest, request: Request, org_id: str = Depends(caller_org)
):
    no_cache = "no-cache" in request.headers.get("x-cache-control", "").lower()
    return await gateway.handle_chat(req, org_id, config.ORG_TOKEN_BUDGET_PER_MIN, no_cache)


@app.get("/v1/models")
async def list_models(_org: str = Depends(caller_org)):
    """The provider's model list, so tools that call it on startup work."""
    return await gateway.upstream.list_models()


async def _check(coro) -> str:
    try:
        await asyncio.wait_for(coro, timeout=2.0)
        return "ok"
    except Exception:
        return "down"


@app.get("/health")
async def health():
    """Liveness/readiness for load balancers and orchestrators.

    503 only when Qdrant is down, since requests fail without it. Redis down
    (rate limiter fails open) or an open circuit are reported as degraded.
    """
    checks = {
        "qdrant": await _check(cache.qdrant.get_collections()) if cache.qdrant else "down",
        "redis": await _check(rate_limiter.redis_client.ping()) if rate_limiter.redis_client else "down",
        "upstream_circuit": gateway.breaker.state if gateway.breaker else "n/a",
    }
    healthy = checks["qdrant"] == "ok" and checks["redis"] == "ok" and checks["upstream_circuit"] in ("closed", "n/a")
    return JSONResponse(
        {"status": "ok" if healthy else "degraded", "checks": checks},
        status_code=200 if checks["qdrant"] == "ok" else 503,
    )


class EmbedRequest(BaseModel):
    text: str


@app.post("/embed")
async def create_embedding(req: EmbedRequest, _org: str = Depends(caller_org)):
    t0 = time.perf_counter()
    vector = await encode_prompt(req.text)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "dimensions": len(vector),
        "latency_ms": latency_ms,
        "embedding_preview": vector[:5],
    }
