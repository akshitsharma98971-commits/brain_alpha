"""Small requests client with polite pacing, bounded retries, and redacted logging."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests

from brainlab.auth import authenticate
from brainlab.config import Settings

logger = logging.getLogger(__name__)
DEFAULT_COOKIE_PATH = Path(".session/cookies.json")


class BrainClient:
    def __init__(
        self,
        settings: Settings,
        *,
        session: requests.Session | None = None,
        cookie_path: Path | None = DEFAULT_COOKIE_PATH,
        sleep_fn: Callable[[float], None] = time.sleep,
        random_fn: Callable[[], float] = random.random,
    ) -> None:
        self.settings = settings
        self.session = session or requests.Session()
        self.cookie_path = cookie_path
        self._sleep = sleep_fn
        self._random = random_fn
        self._authenticated = False
        self._last_request = 0.0
        if self.cookie_path is not None and len(self.session.cookies) == 0:
            if _load_cookies(self.session, self.cookie_path, base_url=self.settings.base_url):
                self._authenticated = True

    def login(self) -> None:
        if len(self.session.cookies) > 0:
            self._pace()
            check = self.session.get(
                f"{self.settings.base_url}/authentication",
                timeout=self.settings.timeout_seconds,
            )
            if check.status_code == 200:
                self._authenticated = True
                return
            self.session.cookies.clear()

        self._pace()
        authenticate(self.session, self.settings)
        self._authenticated = True
        if self.cookie_path is not None:
            _save_cookies(self.session, self.cookie_path, base_url=self.settings.base_url)

    def request(self, method: str, path_or_url: str, **kwargs: object) -> requests.Response:
        """Make a GET/POST/etc call with retries; callers own endpoint selection."""
        if not self._authenticated:
            self.login()
        parsed = urlsplit(path_or_url)
        if parsed.scheme:
            base_host = urlsplit(self.settings.base_url).netloc
            if parsed.netloc != base_host:
                raise ValueError("BRAIN pagination link pointed outside the configured API host.")
            url = path_or_url
        else:
            url = urljoin(f"{self.settings.base_url}/", path_or_url.lstrip("/"))
        safe_read = method.upper() in {"GET", "HEAD", "OPTIONS"}
        for attempt in range(self.settings.max_retries + 1):
            self._pace()
            try:
                response = self.session.request(
                    method,
                    url,
                    timeout=self.settings.timeout_seconds,
                    **kwargs,
                )
            except (requests.ConnectionError, requests.Timeout):
                if safe_read and attempt < self.settings.max_retries:
                    self._sleep(_retry_delay(None, attempt, self._random))
                    continue
                raise
            logger.debug("BRAIN %s %s -> %s", method.upper(), _safe_url(url), response.status_code)
            if response.status_code == 401 and attempt == 0:
                self._authenticated = False
                self.session.cookies.clear()
                self.login()
                continue
            if response.status_code == 429 and attempt < self.settings.max_retries:
                delay = _retry_delay(response.headers.get("Retry-After"), attempt, self._random)
                self._sleep(delay)
                continue
            # Retrying a POST after a server error can create a duplicate simulation.
            # Retry only safe reads for 5xx responses; 429 remains server-directed.
            if response.status_code >= 500 and safe_read and attempt < self.settings.max_retries:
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


def _load_cookies(session: requests.Session, path: Path, *, base_url: str) -> bool:
    """Load locally cached session cookies for the configured host, ignoring corrupt files."""
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(payload, dict) or payload.get("base_url") != base_url:
        return False
    cookies = payload.get("cookies")
    if not isinstance(cookies, list) or not cookies:
        return False
    loaded = False
    for entry in cookies:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        value = entry.get("value")
        if not isinstance(name, str) or not isinstance(value, str):
            continue
        session.cookies.set_cookie(
            requests.cookies.create_cookie(
                name=name,
                value=value,
                domain=entry.get("domain") or "",
                path=entry.get("path") or "/",
                secure=bool(entry.get("secure", False)),
                expires=entry.get("expires"),
            )
        )
        loaded = True
    return loaded


def _save_cookies(session: requests.Session, path: Path, *, base_url: str) -> None:
    """Persist session cookies inside an ignored local file with owner-only permissions."""
    entries = [
        {
            "name": cookie.name,
            "value": cookie.value,
            "domain": cookie.domain,
            "path": cookie.path,
            "secure": cookie.secure,
            "expires": cookie.expires,
        }
        for cookie in session.cookies
    ]
    if not entries:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump({"base_url": base_url, "cookies": entries}, handle)
