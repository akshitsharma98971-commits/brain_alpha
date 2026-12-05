"""Thread-safe requests client with fast polite pacing, retries, and cookie persistence."""

from __future__ import annotations

import base64
import json
import logging
import os
import random
import threading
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
        self._pace_lock = threading.Lock()
        self._auth_lock = threading.Lock()
        if len(self.session.cookies) == 0:
            if settings.session_cookies_b64_or_json is not None:
                if _load_cookies_from_secret(
                    self.session,
                    settings.session_cookies_b64_or_json.get_secret_value(),
                    base_url=self.settings.base_url,
                ):
                    self._authenticated = True
            if not self._authenticated and self.cookie_path is not None:
                if _load_cookies(self.session, self.cookie_path, base_url=self.settings.base_url):
                    self._authenticated = True

    def login(self) -> None:
        with self._auth_lock:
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
        """Make a thread-safe GET/POST/etc call with retries; callers own endpoint selection."""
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
                with self._auth_lock:
                    self._authenticated = False
                    self.session.cookies.clear()
                self.login()
                continue
            if response.status_code == 429 and attempt < self.settings.max_retries:
                delay = _retry_delay(response.headers.get("Retry-After"), attempt, self._random)
                self._sleep(delay)
                continue
            if response.status_code >= 500 and safe_read and attempt < self.settings.max_retries:
                self._sleep(_retry_delay(None, attempt, self._random))
                continue
            response.raise_for_status()
            return response
        raise RuntimeError("BRAIN request retries exhausted.")

    def _pace(self) -> None:
        interval = self.settings.request_interval_seconds
        wait = 0.0
        with self._pace_lock:
            now = time.monotonic()
            if self._last_request and interval > 0:
                target = self._last_request + interval + self._random() * min(0.15, interval * 0.5)
                if target > now:
                    wait = target - now
                    self._last_request = target
                else:
                    self._last_request = now
            else:
                self._last_request = now
        if wait > 0:
            self._sleep(wait)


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


def _apply_cookie_payload(session: requests.Session, payload: object, *, base_url: str) -> bool:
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


def _load_cookies_from_secret(session: requests.Session, raw_value: str, *, base_url: str) -> bool:
    text = raw_value.strip()
    if not text:
        return False
    payload: object = None
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except ValueError:
            return False
    else:
        try:
            decoded = base64.b64decode(text.encode("ascii"), validate=True).decode("utf-8")
            payload = json.loads(decoded)
        except (ValueError, UnicodeDecodeError):
            return False
    return _apply_cookie_payload(session, payload, base_url=base_url)


def _load_cookies(session: requests.Session, path: Path, *, base_url: str) -> bool:
    """Load locally cached session cookies for the configured host, ignoring corrupt files."""
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return _apply_cookie_payload(session, payload, base_url=base_url)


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


def export_cookies_base64(path: Path = DEFAULT_COOKIE_PATH) -> str:
    """Encode cached session cookies as base64 for GitHub Actions secret storage."""
    if not path.is_file():
        raise FileNotFoundError(
            f"No cached session cookies found at {path}. Run 'brainlab auth' first."
        )
    raw = path.read_text(encoding="utf-8")
    payload = json.loads(raw)
    if not isinstance(payload, dict) or not payload.get("cookies"):
        raise ValueError(f"Cookie file {path} contains no session cookies.")
    return base64.b64encode(raw.encode("utf-8")).decode("ascii")
