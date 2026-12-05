import logging
import uuid

import redis.asyncio as aioredis

from app.config import REDIS_URL
from app.errors import GatewayError

log = logging.getLogger(__name__)

WINDOW_SECONDS = 60

# Each budget window has a random ID in a companion key ({key}:gen) with the
# same lifetime. Reservations remember the ID so settlement can tell whether
# their window is still the current one.

# Reserve the prompt plus room for the answer, atomically.
# The prompt must fit in what's left of the budget; the answer reservation is
# capped at whatever remains after the prompt, so a large max_tokens can't
# lock out an org that still has budget. Returns {remaining, reserved, window_id},
# or {-1, 0, ""} when the prompt doesn't fit.
RESERVE_LUA = """
local key = KEYS[1]
local gen_key = KEYS[2]
local prompt = tonumber(ARGV[1])
local completion = tonumber(ARGV[2])
local budget = tonumber(ARGV[3])
local window = tonumber(ARGV[4])
local new_window_id = ARGV[5]

local current = tonumber(redis.call("GET", key) or "0")
if current + prompt > budget then
    return {-1, 0, ""}
end

local reserved = prompt + math.max(0, math.min(completion, budget - current - prompt))
local updated = redis.call("INCRBY", key, reserved)
if redis.call("TTL", key) < 0 then
    redis.call("EXPIRE", key, window)
end
local window_id = redis.call("GET", gen_key)
if not window_id then
    window_id = new_window_id
    redis.call("SET", gen_key, window_id)
end
redis.call("EXPIRE", gen_key, redis.call("TTL", key))
return {budget - updated, reserved, window_id}
"""

# Replace a reservation with the real cost by adding (actual - reserved).
# A refund (negative delta) applies only if the reservation's window is still
# current: refunding into a newer window would hand the org free budget there.
# Extra charges always apply. Never goes below zero, and always leaves the key
# with a TTL: a bare INCRBY after the window expired would recreate the key
# with no expiry and lock the org out.
SETTLE_LUA = """
local key = KEYS[1]
local gen_key = KEYS[2]
local delta = tonumber(ARGV[1])
local window_id = ARGV[2]
local window = tonumber(ARGV[3])

if delta < 0 and redis.call("GET", gen_key) ~= window_id then
    return tonumber(redis.call("GET", key) or "0")
end

local updated = redis.call("INCRBY", key, delta)
if updated < 0 then
    updated = redis.call("INCRBY", key, -updated)
end
if redis.call("TTL", key) < 0 then
    redis.call("EXPIRE", key, window)
end
return updated
"""

redis_client: aioredis.Redis = None
reserve_script = None
settle_script = None


def _key(org_id: str) -> str:
    # The {org} hash tag keeps both keys in one Redis Cluster slot, which the
    # two-key Lua scripts require.
    return f"rate_limit:tokens:{{{org_id}}}"


def _keys(org_id: str) -> list[str]:
    return [_key(org_id), f"{_key(org_id)}:gen"]


async def init_redis(client: aioredis.Redis | None = None):
    global redis_client, reserve_script, settle_script
    redis_client = client or aioredis.from_url(REDIS_URL, decode_responses=True)
    # register_script runs EVALSHA and falls back to EVAL on NOSCRIPT, so the
    # limiter keeps working if Redis was down at startup or restarts later.
    reserve_script = redis_client.register_script(RESERVE_LUA)
    settle_script = redis_client.register_script(SETTLE_LUA)


async def close_redis():
    if redis_client:
        await redis_client.aclose()


async def enforce_token_rate_limit(
    org_id: str, prompt_tokens: int, completion_reserve: int, budget: int
) -> tuple[int, int, str]:
    """Reserve tokens atomically; returns (remaining, reserved, window_id).

    Fails open (reserves nothing) if Redis is unreachable.
    """
    if reserve_script is None:
        return budget, 0, ""
    try:
        remaining, reserved, window_id = await reserve_script(
            keys=_keys(org_id),
            args=[prompt_tokens, completion_reserve, budget, WINDOW_SECONDS, uuid.uuid4().hex],
        )
    except Exception:
        log.warning("Rate limiter unavailable; allowing request for org %s", org_id, exc_info=True)
        return budget, 0, ""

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
    return int(remaining), int(reserved), window_id


async def settle_tokens(org_id: str, reserved: int, actual: int, window_id: str):
    """Replace a reservation with the real token cost."""
    delta = actual - reserved
    if settle_script is None or delta == 0:
        return
    try:
        await settle_script(keys=_keys(org_id), args=[delta, window_id, WINDOW_SECONDS])
    except Exception:
        log.warning("Could not settle %d tokens for org %s", delta, org_id, exc_info=True)
