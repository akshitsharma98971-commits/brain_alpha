from collections import deque

import pytest
import requests

from brainlab.auth import AuthenticationError, authenticate
from brainlab.client import BrainClient
from brainlab.config import Settings


def test_persona_handoff_polls_discovered_url_until_complete(capsys):
    settings = Settings(
        email="local@example.test", password="local-secret"  # pragma: allowlist secret
    )
    session = requests.Session()
    first = requests.Response()
    first.status_code = 401
    first.url = f"{settings.base_url}/authentication"
    first.headers["Location"] = "/authentication/persona?token=private-test-token"
    first.headers["Retry-After"] = "0"
    first._content = b'{"message":"persona verification required"}'
    incomplete = requests.Response()
    incomplete.status_code = 403
    incomplete.url = f"{settings.base_url}/authentication/persona"
    incomplete._content = b'{"detail":"INQUIRY_INCOMPLETE"}'
    done = requests.Response()
    done.status_code = 201
    done.url = incomplete.url
    outputs = deque([first, incomplete, done])
    calls = []

    def post(url, **kwargs):
        calls.append(("POST", url, kwargs))
        resp = outputs.popleft()
        if resp is done:
            session.cookies.set("t", "test-session-cookie")
        return resp

    session.post = post
    opened_urls = []
    result = authenticate(
        session,
        settings,
        input_fn=lambda _: "",
        sleep_fn=lambda _: None,
        open_browser_fn=lambda url: opened_urls.append(url) is None,
    )

    assert result.status_code == 201
    assert [call[0] for call in calls] == ["POST", "POST", "POST"]
    assert opened_urls == [f"{settings.base_url}/authentication/persona?token=private-test-token"]
    assert calls[1][1].endswith("/authentication/persona?token=private-test-token")
    assert calls[2][1].endswith("/authentication/persona?token=private-test-token")
    assert calls[0][2]["auth"] == ("local@example.test", "local-secret")
    assert "private-test-token" not in capsys.readouterr().out


def test_401_with_server_verification_url_does_not_require_keyword_in_body():
    settings = Settings(
        email="local@example.test", password="local-secret"  # pragma: allowlist secret
    )
    session = requests.Session()
    response = requests.Response()
    response.status_code = 401
    response.url = f"{settings.base_url}/authentication"
    response.headers["Location"] = "/verification/opaque-id"
    response._content = b'{"message":"verification required"}'
    done_204 = requests.Response()
    done_204.status_code = 204
    post_responses = deque([response, done_204, _successful_response()])
    session.post = lambda *args, **kwargs: post_responses.popleft()

    result = authenticate(
        session,
        settings,
        input_fn=lambda _: "",
        sleep_fn=lambda _: None,
        open_browser_fn=lambda _: True,
    )

    assert result.status_code == 200


def test_401_without_verification_url_has_safe_credential_guidance():
    settings = Settings(
        email="local@example.test", password="local-secret"  # pragma: allowlist secret
    )
    session = requests.Session()
    response = requests.Response()
    response.status_code = 401
    response.url = f"{settings.base_url}/authentication"
    response._content = b"Unauthorized"
    session.post = lambda *args, **kwargs: response

    with pytest.raises(AuthenticationError, match="Check BRAIN_EMAIL and BRAIN_PASSWORD"):
        authenticate(session, settings)


def test_401_after_persona_completion_explains_no_session_was_created():
    settings = Settings(
        email="local@example.test", password="local-secret"  # pragma: allowlist secret
    )
    session = requests.Session()
    challenge = requests.Response()
    challenge.status_code = 401
    challenge.url = f"{settings.base_url}/authentication"
    challenge.headers["Location"] = "/authentication/persona?token=private-token"
    challenge._content = b'{"message":"verification required"}'
    rejected = requests.Response()
    rejected.status_code = 401
    responses = deque([challenge, _successful_response(), rejected])
    session.post = lambda *args, **kwargs: responses.popleft()

    with pytest.raises(AuthenticationError, match="no session was created"):
        authenticate(
            session,
            settings,
            input_fn=lambda _: "",
            sleep_fn=lambda _: None,
            open_browser_fn=lambda _: True,
        )


def test_persona_handoff_falls_back_to_get_when_post_returns_405():
    settings = Settings(
        email="local@example.test", password="local-secret"  # pragma: allowlist secret
    )
    session = requests.Session()
    challenge = requests.Response()
    challenge.status_code = 401
    challenge.url = f"{settings.base_url}/authentication"
    challenge.headers["Location"] = "/verification/get-only"
    challenge._content = b'{"message":"verification required"}'
    method_not_allowed = requests.Response()
    method_not_allowed.status_code = 405
    post_responses = deque([challenge, method_not_allowed, _successful_response()])
    session.post = lambda *args, **kwargs: post_responses.popleft()
    session.get = lambda *args, **kwargs: _successful_response()

    result = authenticate(
        session,
        settings,
        input_fn=lambda _: "",
        sleep_fn=lambda _: None,
        open_browser_fn=lambda _: True,
    )

    assert result.status_code == 200


def _successful_response():
    response = requests.Response()
    response.status_code = 200
    return response


def test_client_reauthenticates_once_after_401():
    settings = Settings(email="local@example.test", password="local-secret", max_retries=1)
    client = BrainClient(settings, cookie_path=None, sleep_fn=lambda _: None)
    client._authenticated = True
    unauthorized = requests.Response()
    unauthorized.status_code = 401
    success = requests.Response()
    success.status_code = 200
    success._content = b"{}"
    sequence = deque([unauthorized, success])
    client.session.request = lambda *args, **kwargs: sequence.popleft()
    client.login = lambda: setattr(client, "_authenticated", True)

    assert client.request("GET", "/data-sets").status_code == 200


def test_authenticate_retries_429_with_retry_after():
    settings = Settings(email="local@example.test", password="local-secret", max_retries=2)
    session = requests.Session()
    rate_limited = requests.Response()
    rate_limited.status_code = 429
    rate_limited.headers["Retry-After"] = "1"
    success = _successful_response()
    responses = deque([rate_limited, success])
    sleeps = []
    session.post = lambda *args, **kwargs: responses.popleft()

    result = authenticate(session, settings, sleep_fn=sleeps.append)

    assert result.status_code == 200
    assert sleeps == [1.0]


def test_authenticate_stops_immediately_on_biometrics_throttled():
    settings = Settings(email="local@example.test", password="local-secret", max_retries=3)
    session = requests.Session()
    throttled = requests.Response()
    throttled.status_code = 429
    throttled._content = b'{"detail":"BIOMETRICS_THROTTLED"}'
    calls = []

    def post(*args, **kwargs):
        calls.append(1)
        return throttled

    session.post = post

    with pytest.raises(AuthenticationError, match="BIOMETRICS_THROTTLED"):
        authenticate(session, settings, sleep_fn=lambda _: pytest.fail("should not retry"))

    assert len(calls) == 1


def test_client_persists_and_reuses_session_cookies(tmp_path):
    cookie_file = tmp_path / ".session" / "cookies.json"
    settings = Settings(
        email="local@example.test", password="local-secret"  # pragma: allowlist secret
    )

    first_client = BrainClient(settings, cookie_path=cookie_file, sleep_fn=lambda _: None)

    def fake_post(url, **kwargs):
        first_client.session.cookies.set("t", "persisted-cookie", domain="api.worldquantbrain.com")
        resp = requests.Response()
        resp.status_code = 201
        return resp

    first_client.session.post = fake_post
    first_client.login()
    assert cookie_file.is_file()

    second_client = BrainClient(settings, cookie_path=cookie_file, sleep_fn=lambda _: None)
    assert second_client._authenticated is True
    assert second_client.session.cookies.get("t") == "persisted-cookie"

    second_client.session.get = lambda *args, **kwargs: _successful_response()
    second_client.session.post = lambda *args, **kwargs: pytest.fail(
        "POST /authentication should not run while cached cookie is valid"
    )
    second_client.login()


def test_client_prefers_cookie_file_over_env_session_cookies(tmp_path):
    cookie_file = tmp_path / ".session" / "cookies.json"
    cookie_file.parent.mkdir(parents=True, exist_ok=True)
    cookie_file.write_text(
        '{"base_url": "https://api.worldquantbrain.com", '
        '"cookies": [{"name": "t", "value": "fresh-file-cookie", '
        '"domain": "api.worldquantbrain.com", "path": "/"}]}',
        encoding="utf-8",
    )
    env_payload = (
        '{"base_url": "https://api.worldquantbrain.com", '
        '"cookies": [{"name": "t", "value": "stale-env-cookie", '
        '"domain": "api.worldquantbrain.com", "path": "/"}]}'
    )
    settings = Settings(
        email="local@example.test",
        password="local-secret",  # pragma: allowlist secret
        session_cookies_b64_or_json=env_payload,
    )
    client = BrainClient(settings, cookie_path=cookie_file, sleep_fn=lambda _: None)
    assert client._authenticated is True
    assert client.session.cookies.get("t") == "fresh-file-cookie"


def test_persona_handoff_auto_polls_without_blocking_on_input():
    settings = Settings(
        email="local@example.test", password="local-secret"  # pragma: allowlist secret
    )
    session = requests.Session()
    first = requests.Response()
    first.status_code = 401
    first.url = f"{settings.base_url}/authentication"
    first.headers["Location"] = "/authentication/persona?token=auto-poll-token"
    first._content = b'{"message":"persona verification required"}'
    incomplete = requests.Response()
    incomplete.status_code = 403
    incomplete.url = f"{settings.base_url}/authentication/persona"
    incomplete._content = b'{"detail":"INQUIRY_INCOMPLETE"}'
    done = requests.Response()
    done.status_code = 201
    done.url = incomplete.url
    outputs = deque([first, incomplete, done])
    sleeps = []

    def post(url, **kwargs):
        resp = outputs.popleft()
        if resp is done:
            session.cookies.set("t", "auto-polled-cookie")
        return resp

    session.post = post
    result = authenticate(
        session,
        settings,
        input_fn=lambda _: pytest.fail("input_fn must not be called during auto-polling"),
        sleep_fn=sleeps.append,
        open_browser_fn=lambda _: True,
    )
    assert result.status_code == 201
    assert sleeps == [4.0, 4.0]


def test_client_retries_get_on_connection_error():
    settings = Settings(email="local@example.test", password="local-secret", max_retries=2)
    client = BrainClient(settings, cookie_path=None, sleep_fn=lambda _: None)
    client._authenticated = True
    success = _successful_response()
    calls = 0

    def flaky_request(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise requests.ConnectionError("RemoteDisconnected")
        return success

    client.session.request = flaky_request

    assert client.request("GET", "/data-sets").status_code == 200
    assert calls == 2
