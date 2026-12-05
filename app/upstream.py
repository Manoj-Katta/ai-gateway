"""Providers the gateway forwards to.

HttpUpstream talks to any OpenAI-compatible /chat/completions endpoint and
passes the request body through unchanged. MockUpstream answers locally when
no provider is configured.
"""

import asyncio
import json
from typing import Any, AsyncIterator, Protocol

import httpx

from app.config import estimate_tokens
from app.errors import GatewayError
from app.openai_schema import (
    completion_chunks,
    completion_object,
    message_text,
    usage_object,
)


class Upstream(Protocol):
    async def complete(self, body: dict) -> dict: ...

    def stream(self, body: dict) -> AsyncIterator[dict]: ...

    async def list_models(self) -> dict: ...

    async def aclose(self) -> None: ...


def _error_from_response(resp: httpx.Response) -> GatewayError:
    try:
        message = resp.json()["error"]["message"]
    except Exception:
        message = resp.text[:500] or resp.reason_phrase
    status = resp.status_code
    if status in (401, 403):
        # The provider rejected the gateway's own credentials: not the caller's fault.
        # Not a provider fault: a caller can trigger 403 by picking a model the
        # gateway's key can't use.
        return GatewayError(502, "Upstream provider rejected the gateway's credentials.")
    if status == 429:
        headers = {"Retry-After": resp.headers["retry-after"]} if "retry-after" in resp.headers else None
        return GatewayError(429, f"Upstream rate limit: {message}", headers=headers)
    if 400 <= status < 500:
        return GatewayError(400 if status == 422 else status, message)
    # Not a provider fault: any status, even 502/503/504, can be tied to the
    # request (a very long generation, one model being down).
    return GatewayError(502, f"Upstream error ({status}): {message}")


# Provider faults (what trips the circuit breaker) are failures to *connect*:
# they happen before any of the request is sent, so no caller can cause them.
# Everything else (read timeouts, resets, 5xx, pool exhaustion from many slow
# streams) can be caused by what a caller sends.
CONNECT_FAILURES = (httpx.ConnectError, httpx.ConnectTimeout)


def _timeout_error(exc: httpx.TimeoutException) -> GatewayError:
    return GatewayError(
        504, "Upstream LLM timed out.", provider_fault=isinstance(exc, CONNECT_FAILURES)
    )


class HttpUpstream:
    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        *,
        idle_timeout: float,
        request_timeout: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), headers=headers, transport=transport
        )
        self.idle_timeout = idle_timeout
        self.request_timeout = request_timeout

    async def complete(self, body: dict) -> dict:
        try:
            resp = await self.client.post(
                "/chat/completions",
                json={**body, "stream": False},
                timeout=httpx.Timeout(self.request_timeout, connect=self.idle_timeout),
            )
        except httpx.TimeoutException as exc:
            raise _timeout_error(exc) from exc
        except httpx.HTTPError as exc:
            raise GatewayError(
                502,
                f"Upstream LLM unreachable ({type(exc).__name__}).",
                provider_fault=isinstance(exc, CONNECT_FAILURES),
            ) from exc
        if resp.status_code >= 400:
            raise _error_from_response(resp)
        try:
            data = resp.json()
        except ValueError as exc:
            raise GatewayError(502, "Upstream returned invalid JSON.") from exc
        if not isinstance(data, dict):
            raise GatewayError(502, "Upstream returned an unexpected response.")
        return data

    async def list_models(self) -> dict:
        try:
            resp = await self.client.get("/models", timeout=httpx.Timeout(self.idle_timeout))
        except httpx.TimeoutException as exc:
            raise _timeout_error(exc) from exc
        except httpx.HTTPError as exc:
            raise GatewayError(
                502,
                f"Upstream LLM unreachable ({type(exc).__name__}).",
                provider_fault=isinstance(exc, CONNECT_FAILURES),
            ) from exc
        if resp.status_code >= 400:
            raise _error_from_response(resp)
        try:
            data = resp.json()
        except ValueError as exc:
            raise GatewayError(502, "Upstream returned invalid JSON.") from exc
        if not isinstance(data, dict):
            raise GatewayError(502, "Upstream returned an unexpected response.")
        return data

    async def stream(self, body: dict) -> AsyncIterator[dict]:
        try:
            # httpx's read timeout applies to each read, so it bounds both the
            # wait for the first byte and every gap between chunks.
            async with self.client.stream(
                "POST",
                "/chat/completions",
                json={**body, "stream": True},
                timeout=httpx.Timeout(self.idle_timeout),
            ) as resp:
                if resp.status_code >= 400:
                    await resp.aread()
                    raise _error_from_response(resp)
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        return
                    chunk = json.loads(data)
                    if isinstance(chunk, dict) and "error" in chunk:
                        message = (chunk["error"] or {}).get("message", "unknown error")
                        raise GatewayError(502, f"Upstream error mid-stream: {message}")
                    yield chunk
        except httpx.TimeoutException as exc:
            raise _timeout_error(exc) from exc
        except httpx.HTTPError as exc:
            raise GatewayError(
                502,
                f"Upstream LLM unreachable ({type(exc).__name__}).",
                provider_fault=isinstance(exc, CONNECT_FAILURES),
            ) from exc
        except json.JSONDecodeError as exc:
            raise GatewayError(502, "Upstream sent a malformed stream event.") from exc

    async def aclose(self):
        await self.client.aclose()


class MockUpstream:
    """Deterministic local provider for running without an API key."""

    def _answer(self, body: dict) -> tuple[str, dict[str, Any]]:
        question = message_text(body["messages"][-1]) or ""
        text = (
            f"Mock answer to '{question[:80]}'. Set UPSTREAM_BASE_URL / "
            "UPSTREAM_API_KEY to forward to a real model."
        )
        prompt_tokens = estimate_tokens(json.dumps(body["messages"]))
        return text, usage_object(prompt_tokens, estimate_tokens(text))

    async def list_models(self) -> dict:
        return {"object": "list", "data": [{"id": "mock", "object": "model", "created": 0, "owned_by": "ai-gateway"}]}

    async def complete(self, body: dict) -> dict:
        text, usage = self._answer(body)
        return completion_object(body["model"], text, "stop", usage)

    async def stream(self, body: dict) -> AsyncIterator[dict]:
        text, usage = self._answer(body)
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        for chunk in completion_chunks(body["model"], text, "stop", usage if include_usage else None):
            yield chunk
            await asyncio.sleep(0.005)

    async def aclose(self):
        pass
