"""Small requests client with polite pacing, bounded retries, and redacted logging."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from urllib.parse import urljoin

import requests

from brainlab.auth import authenticate
from brainlab.config import Settings

logger = logging.getLogger(__name__)


class BrainClient:
    def __init__(
        self,
        settings: Settings,
        *,
        session: requests.Session | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        random_fn: Callable[[], float] = random.random,
    ) -> None:
        self.settings = settings
        self.session = session or requests.Session()
        self._sleep = sleep_fn
        self._random = random_fn
        self._authenticated = False
        self._last_request = 0.0

    def login(self) -> None:
        authenticate(self.session, self.settings)
        self._authenticated = True

    def request(self, method: str, path_or_url: str, **kwargs: object) -> requests.Response:
        """Make a GET/POST/etc call with retries; callers own endpoint selection."""
        if not self._authenticated:
            self.login()
        url = urljoin(f"{self.settings.base_url}/", path_or_url.lstrip("/"))
        for attempt in range(self.settings.max_retries + 1):
            self._pace()
            response = self.session.request(
                method,
                url,
                timeout=self.settings.timeout_seconds,
                **kwargs,
            )
            logger.debug("BRAIN %s %s -> %s", method.upper(), _safe_url(url), response.status_code)
            if response.status_code == 401 and attempt == 0:
                self._authenticated = False
                self.login()
                continue
            if response.status_code == 429 and attempt < self.settings.max_retries:
                delay = _retry_delay(response.headers.get("Retry-After"), attempt, self._random)
                self._sleep(delay)
                continue
            if response.status_code >= 500 and attempt < self.settings.max_retries:
                self._sleep(_retry_delay(None, attempt, self._random))
                continue
            response.raise_for_status()
            return response
        raise RuntimeError("BRAIN request retries exhausted.")

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if self._last_request:
            self._sleep(max(0.0, 2.0 + self._random() * 3.0 - elapsed))
        self._last_request = time.monotonic()


def _retry_delay(value: str | None, attempt: int, random_fn: Callable[[], float]) -> float:
    try:
        if value:
            return max(0.0, min(float(value), 60.0))
    except ValueError:
        pass
    base = min(2**attempt, 30)
    return min(60.0, base + random_fn() * min(base, 5))


def _safe_url(url: str) -> str:
    """Drop query strings and any accidentally embedded user info from log output."""
    parts = requests.utils.urlparse(url)
    host = parts.hostname or "unknown-host"
    if parts.port:
        host = f"{host}:{parts.port}"
    return f"{parts.scheme}://{host}{parts.path}"

