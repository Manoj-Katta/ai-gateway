import logging

import redis.asyncio as aioredis

from app.config import REDIS_URL
from app.errors import GatewayError

log = logging.getLogger(__name__)

WINDOW_SECONDS = 60

# Reserve tokens only if the whole request fits in the remaining budget.
RESERVE_LUA = """
local key = KEYS[1]
local requested = tonumber(ARGV[1])
local budget = tonumber(ARGV[2])
local window = tonumber(ARGV[3])

local current = tonumber(redis.call("GET", key) or "0")
if current + requested > budget then
    return -1
end

local updated = redis.call("INCRBY", key, requested)
if redis.call("TTL", key) < 0 then
    redis.call("EXPIRE", key, window)
end
return budget - updated
"""

# Charge tokens after the fact. Always leaves the key with a TTL: if the window
# expired mid-stream, a bare INCRBY would recreate the key with no expiry and
# lock the org out until someone deleted it by hand.
CHARGE_LUA = """
local key = KEYS[1]
local tokens = tonumber(ARGV[1])
local window = tonumber(ARGV[2])

local updated = redis.call("INCRBY", key, tokens)
if redis.call("TTL", key) < 0 then
    redis.call("EXPIRE", key, window)
end
return updated
"""

redis_client: aioredis.Redis = None
reserve_script = None
charge_script = None


def _key(org_id: str) -> str:
    return f"rate_limit:tokens:{org_id}"


async def init_redis(client: aioredis.Redis | None = None):
    global redis_client, reserve_script, charge_script
    redis_client = client or aioredis.from_url(REDIS_URL, decode_responses=True)
    # register_script runs EVALSHA and falls back to EVAL on NOSCRIPT, so the
    # limiter keeps working if Redis was down at startup or restarts later.
    reserve_script = redis_client.register_script(RESERVE_LUA)
    charge_script = redis_client.register_script(CHARGE_LUA)


async def close_redis():
    if redis_client:
        await redis_client.aclose()


async def enforce_token_rate_limit(org_id: str, tokens: int, budget: int) -> int:
    """Reserve prompt tokens atomically. Fails open if Redis is unreachable."""
    if reserve_script is None:
        return budget
    try:
        remaining = await reserve_script(
            keys=[_key(org_id)], args=[tokens, budget, WINDOW_SECONDS]
        )
    except Exception:
        log.warning("Rate limiter unavailable; allowing request for org %s", org_id, exc_info=True)
        return budget

    if int(remaining) < 0:
        retry_after = WINDOW_SECONDS
        try:
            retry_after = max(1, int(await redis_client.ttl(_key(org_id))))
        except Exception:
            pass
        raise GatewayError(
            429,
            f"Token budget ({budget} tokens/min) exceeded for org '{org_id}'.",
            code="rate_limit_exceeded",
            headers={"Retry-After": str(retry_after)},
        )
    return int(remaining)


async def deduct_completion_tokens(org_id: str, tokens: int):
    """Charge completion tokens once the upstream stream finishes."""
    if charge_script is None:
        return
    try:
        await charge_script(keys=[_key(org_id)], args=[tokens, WINDOW_SECONDS])
    except Exception:
        log.warning("Could not charge %d completion tokens to org %s", tokens, org_id, exc_info=True)
