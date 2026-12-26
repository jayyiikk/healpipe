from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class OllamaStatus:
    endpoint: str
    model: str
    available: bool
    circuit_state: str
    calls_attempted: int
    calls_succeeded: int
    calls_degraded: int


class OllamaCircuitClient:
    """Resilient Ollama HTTP client (LLaMA 3.2) with CLOSED -> OPEN -> HALF_OPEN circuit breaker."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "llama3.2",
        timeout_s: float = 3.0,
        failure_threshold: int = 2,
        recovery_timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s

        self._failures = 0
        self._state = "CLOSED"
        self._opened_at: float | None = None
        self.calls_attempted = 0
        self.calls_succeeded = 0
        self.calls_degraded = 0
        self._available = False

    def probe(self) -> bool:
        """Fast health check against Ollama /api/tags; opens circuit immediately if unreachable."""
        try:
            with httpx.Client(timeout=min(self.timeout_s, 1.0)) as client:
                r = client.get(f"{self.base_url}/api/tags")
                if r.status_code == 200:
                    self._available = True
                    self._state = "CLOSED"
                    self._failures = 0
                    return True
        except Exception:
            pass
        self._available = False
        self._state = "OPEN"
        self._opened_at = time.monotonic()
        return False

    def _can_call(self) -> bool:
        if self._state == "CLOSED":
            return True
        if self._state == "OPEN" and self._opened_at is not None:
            if (time.monotonic() - self._opened_at) >= self.recovery_timeout_s:
                self._state = "HALF_OPEN"
                return True
        return False

    def _record_success(self) -> None:
        self._failures = 0
        self._state = "CLOSED"
        self._available = True
        self.calls_succeeded += 1

    def _record_failure(self) -> None:
        self._failures += 1
        self.calls_degraded += 1
        if self._failures >= self.failure_threshold:
            self._state = "OPEN"
            self._opened_at = time.monotonic()
            self._available = False

    def infer_star_rating(self, review_text: str) -> int | None:
        """Ask local Ollama LLaMA 3.2 to infer a 1-5 star rating in strict JSON format."""
        if not self._can_call():
            self.calls_degraded += 1
            return None

        self.calls_attempted += 1
        prompt = (
            "You are a data-quality repair engine. Given this Yelp review, return ONLY JSON "
            '{"stars": <integer 1 to 5>}.\n\nReview: '
            f"{review_text[:600]}"
        )
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": self.model,
                        "stream": False,
                        "format": "json",
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                resp.raise_for_status()
                content = resp.json()["message"]["content"]
                parsed = json.loads(content)
                stars = int(parsed["stars"])
                if 1 <= stars <= 5:
                    self._record_success()
                    return stars
        except Exception:
            pass
        self._record_failure()
        return None

    def status(self) -> dict[str, Any]:
        return {
            "endpoint": self.base_url,
            "model": self.model,
            "available": self._available,
            "circuit_state": self._state,
            "calls_attempted": self.calls_attempted,
            "calls_succeeded": self.calls_succeeded,
            "calls_degraded": self.calls_degraded,
        }
