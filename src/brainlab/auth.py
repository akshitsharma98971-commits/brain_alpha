"""Thin BRAIN authentication with a manual biometric verification handoff."""

from __future__ import annotations

import random
import time
import webbrowser
from collections.abc import Callable
from urllib.parse import urljoin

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


def _post_auth_with_backoff(
    session: requests.Session,
    auth_url: str,
    credential: tuple[str, str],
    settings: Settings,
    *,
    sleep_fn: Callable[[float], None],
    random_fn: Callable[[], float],
) -> requests.Response:
    for attempt in range(settings.max_retries + 1):
        response = session.post(auth_url, auth=credential, timeout=settings.timeout_seconds)
        if response.status_code != 429:
            return response
        if "biometrics_throttled" in response.text.lower():
            raise AuthenticationError(
                "BRAIN temporarily throttled biometric/Persona login challenges "
                "(HTTP 429: BIOMETRICS_THROTTLED). Wait a few minutes without retrying, "
                "then run 'brainlab auth' once."
            )
        if attempt >= settings.max_retries:
            return response
        base = min(2**attempt, 30)
        delay = _retry_after(
            response.headers.get("Retry-After"),
            default=min(60.0, base + random_fn() * min(base, 5)),
        )
        sleep_fn(delay)
    return response


def authenticate(
    session: requests.Session,
    settings: Settings,
    *,
    input_fn: Callable[[str], str] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    open_browser_fn: Callable[[str], bool] = webbrowser.open,
    random_fn: Callable[[], float] = random.random,
    max_polls: int = 150,
    poll_interval_seconds: float = 4.0,
) -> requests.Response:
    """Authenticate; if the API supplies a persona URL, auto-poll while the user finishes it."""
    _ = input_fn  # Preserved for backwards-compatible call signatures; never blocks on stdin.
    auth_url = f"{settings.base_url}/authentication"
    credential = (settings.email, settings.password.get_secret_value())
    response = _post_auth_with_backoff(
        session,
        auth_url,
        credential,
        settings,
        sleep_fn=sleep_fn,
        random_fn=random_fn,
    )
    if response.status_code in (200, 201, 202):
        return response

    verification_url = _verification_url(response)
    persona_indicated = "persona" in response.text.lower() or "biometric" in response.text.lower()
    if not verification_url or not (persona_indicated or response.status_code == 401):
        if response.status_code == 401:
            raise AuthenticationError(
                "BRAIN returned 401 Unauthorized. Check BRAIN_EMAIL and BRAIN_PASSWORD in the "
                "local .env file. If those are correct, the account may require a verification "
                "flow the client could not identify. Do not share your credentials here."
            )
        raise AuthenticationError(
            f"BRAIN authentication failed with HTTP {response.status_code}; response body omitted."
        )

    if settings.non_interactive:
        raise AuthenticationError(
            "BRAIN requested a Persona biometric verification check, which cannot be completed "
            "in non-interactive/CI mode. Run 'brainlab auth' locally once, then export the "
            "session cookies via 'brainlab auth export-cookies --base64' into your "
            "BRAIN_SESSION_COOKIES GitHub Actions secret."
        )

    opened = open_browser_fn(verification_url)
    if not opened:
        raise AuthenticationError(
            "BRAIN requires a manual identity check, but the verification page could not be "
            "opened in your default browser. Set a default browser and retry; the URL is hidden "
            "because it may contain a temporary token."
        )
    print(
        "BRAIN opened the manual identity check in your default browser. "
        "Complete it there; auto-polling every 4s until verified...",
        flush=True,
    )
    completed = False
    use_post_poll = True
    for _ in range(max_polls):
        wait_seconds = _retry_after(
            response.headers.get("Retry-After"), default=poll_interval_seconds
        )
        sleep_fn(wait_seconds)
        if use_post_poll:
            response = session.post(verification_url, timeout=settings.timeout_seconds)
            if response.status_code == 405:
                use_post_poll = False
                response = session.get(verification_url, timeout=settings.timeout_seconds)
        else:
            response = session.get(verification_url, timeout=settings.timeout_seconds)
        if response.status_code in (200, 201, 204):
            completed = True
            break
        incomplete_persona = (
            response.status_code == 403 and "inquiry_incomplete" in response.text.lower()
        )
        if response.status_code not in (202, 429) and not incomplete_persona:
            raise AuthenticationError(
                f"Manual identity check failed with HTTP {response.status_code}; "
                "response body omitted."
            )
    if not completed:
        raise AuthenticationError("Manual identity check did not finish before the timeout.")

    if response.status_code in (200, 201) and len(session.cookies) > 0:
        return response

    # Fallback when the verification endpoint reports completion without issuing a session cookie.
    sleep_fn(_retry_after(response.headers.get("Retry-After"), default=2.0 + random_fn() * 3.0))
    response = session.post(auth_url, auth=credential, timeout=settings.timeout_seconds)
    if response.status_code not in (200, 201, 202):
        raise AuthenticationError(
            "The verification page reported completion, but BRAIN rejected the fresh "
            f"authentication request with HTTP {response.status_code}; no session was created. "
            "Check that BRAIN_EMAIL and BRAIN_PASSWORD in the local .env match the account's "
            "BRAIN sign-in. If browser sign-in works with those credentials, the account's API "
            "or verification access may need help from BRAIN support. Response body omitted."
        )
    return response


def _retry_after(value: str | None, *, default: float) -> float:
    try:
        return max(0.0, min(float(value), 60.0)) if value else default
    except ValueError:
        return default
