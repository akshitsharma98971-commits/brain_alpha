"""Thin BRAIN authentication with a manual biometric verification handoff."""

from __future__ import annotations

import time
from collections.abc import Callable
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests

from brainlab.config import Settings


class AuthenticationError(RuntimeError):
    """Authentication could not be completed safely."""


def _verification_url(response: requests.Response) -> str | None:
    """Read a verification URL only when the server explicitly provides one."""
    location = response.headers.get("Location")
    if location:
        return urljoin(response.url, location)
    try:
        body = response.json()
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    for key in ("verificationUrl", "verification_url", "personaUrl", "persona_url"):
        value = body.get(key)
        if isinstance(value, str) and value.startswith(("https://", "http://", "/")):
            return urljoin(response.url, value)
    return None


def authenticate(
    session: requests.Session,
    settings: Settings,
    *,
    input_fn: Callable[[str], str] = input,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_polls: int = 120,
) -> requests.Response:
    """Authenticate; if the API supplies a persona URL, let the user finish it."""
    auth_url = f"{settings.base_url}/authentication"
    credential = (settings.email, settings.password.get_secret_value())
    response = session.post(auth_url, auth=credential, timeout=settings.timeout_seconds)
    if response.status_code in (200, 201, 202):
        return response

    verification_url = _verification_url(response)
    persona_indicated = "persona" in response.text.lower() or "biometric" in response.text.lower()
    if not verification_url or not persona_indicated:
        response.raise_for_status()
        raise AuthenticationError("Authentication response was not successful.")

    print(
        "BRAIN requires a manual identity check. Open this URL and finish it: "
        f"{_redact_url(verification_url)}"
    )
    input_fn("After completing the check in your browser, press Enter here to continue: ")
    for _ in range(max_polls):
        wait_seconds = _retry_after(response.headers.get("Retry-After"), default=2.0)
        sleep_fn(wait_seconds)
        response = session.get(verification_url, timeout=settings.timeout_seconds)
        if response.status_code in (200, 201):
            return response
        if response.status_code not in (202, 204, 429):
            response.raise_for_status()
    raise AuthenticationError("Manual identity check did not finish before the timeout.")


def _retry_after(value: str | None, *, default: float) -> float:
    try:
        return max(0.0, min(float(value), 60.0)) if value else default
    except ValueError:
        return default


def _redact_url(url: str) -> str:
    """Avoid printing challenge query values, which could contain a bearer token."""
    parts = urlsplit(url)
    query = "[redacted]" if parts.query else ""
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, ""))

