"""Fail fast while the provider is down, instead of making every caller wait for a timeout."""

import math
import time

from app.errors import GatewayError


class CircuitBreaker:
    """closed -> (N consecutive provider faults) -> open -> (cooldown) -> half-open.

    In half-open, one trial request goes through: success closes the circuit,
    failure opens it for another cooldown. A trial that hasn't reported back
    within one cooldown is abandoned so another request can try.

    Only errors marked provider_fault count: failures to connect to the
    provider, which no caller can cause. So no tenant can open the circuit
    for everyone, or keep it open by making its own trial request fail.
    Only a real success closes it.
    """

    def __init__(self, failure_threshold: int, cooldown_s: float, clock=time.monotonic):
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._trial_started_at: float | None = None

    @property
    def state(self) -> str:
        if self._opened_at is None:
            return "closed"
        if self.clock() - self._opened_at >= self.cooldown_s:
            return "half_open"
        return "open"

    def acquire(self) -> bool:
        """Raise 503 if calls aren't allowed. Returns True if this call is the half-open trial."""
        state = self.state
        if state == "closed":
            return False
        if state == "half_open" and (
            self._trial_started_at is None
            or self.clock() - self._trial_started_at >= self.cooldown_s
        ):
            self._trial_started_at = self.clock()
            return True
        retry_after = 1 if state == "half_open" else self.cooldown_s - (self.clock() - self._opened_at)
        raise GatewayError(
            503,
            "Upstream LLM is unavailable (circuit open). Retry shortly.",
            code="upstream_unavailable",
            headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
        )

    def record(self, exc: BaseException | None, trial: bool):
        """Record a call's outcome: None for success, else the error it raised.

        Errors that aren't provider faults (4xx, read timeouts...) are neutral:
        they neither count as failures nor prove the provider healthy, so a
        caller can't use them to reset the count or close an open circuit.
        """
        if exc is None:
            self._failures = 0
            self._opened_at = None
            self._trial_started_at = None
            return
        if not getattr(exc, "provider_fault", False):
            self.release(trial)
            return
        if trial or self._opened_at is not None:
            self._opened_at = self.clock()
        else:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_at = self.clock()
        if trial:
            self._trial_started_at = None

    def release(self, trial: bool):
        """The call ended with no verdict (e.g. client disconnect)."""
        if trial:
            self._trial_started_at = None


class BreakerUpstream:
    """Wraps an upstream so its provider faults trip the breaker."""

    def __init__(self, inner, breaker: CircuitBreaker):
        self.inner = inner
        self.breaker = breaker

    async def _guarded(self, call):
        trial = self.breaker.acquire()
        try:
            result = await call()
        except GatewayError as exc:
            self.breaker.record(exc, trial)
            raise
        except BaseException:
            self.breaker.release(trial)
            raise
        self.breaker.record(None, trial)
        return result

    async def complete(self, body: dict) -> dict:
        return await self._guarded(lambda: self.inner.complete(body))

    async def list_models(self) -> dict:
        return await self._guarded(self.inner.list_models)

    async def stream(self, body: dict):
        trial = self.breaker.acquire()
        recorded = False
        try:
            async for chunk in self.inner.stream(body):
                if not recorded:
                    # The provider is answering: that's the verdict. Don't hold
                    # the trial slot for the life of a client-paced stream.
                    self.breaker.record(None, trial)
                    recorded = True
                yield chunk
            if not recorded:
                self.breaker.record(None, trial)
                recorded = True
        except GatewayError as exc:
            # Errors after the provider started answering aren't counted: a
            # slow-reading client can cause the provider to drop the stream.
            if not recorded:
                self.breaker.record(exc, trial)
                recorded = True
            raise
        finally:
            if not recorded:
                self.breaker.release(trial)

    async def aclose(self):
        await self.inner.aclose()
