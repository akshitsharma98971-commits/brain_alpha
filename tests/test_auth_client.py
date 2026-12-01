from collections import deque

import requests

from brainlab.auth import authenticate
from brainlab.client import BrainClient
from brainlab.config import Settings


def test_persona_handoff_polls_discovered_url_until_complete():
    settings = Settings(email="local@example.test", password="local-secret")
    session = requests.Session()
    first = requests.Response()
    first.status_code = 401
    first.url = f"{settings.base_url}/authentication"
    first.headers["Location"] = "/verification/opaque-id"
    first.headers["Retry-After"] = "0"
    first._content = b'{"message":"persona verification required"}'
    waiting = requests.Response()
    waiting.status_code = 202
    waiting.url = f"{settings.base_url}/verification/opaque-id"
    done = requests.Response()
    done.status_code = 200
    done.url = waiting.url
    outputs = deque([first, waiting, done])
    calls = []

    def post(url, **kwargs):
        calls.append(("POST", url, kwargs))
        return outputs.popleft()

    def get(url, **kwargs):
        calls.append(("GET", url, kwargs))
        return outputs.popleft()

    session.post = post
    session.get = get
    result = authenticate(session, settings, input_fn=lambda _: "", sleep_fn=lambda _: None)

    assert result.status_code == 200
    assert [call[0] for call in calls] == ["POST", "GET", "GET"]
    assert calls[1][1].endswith("/verification/opaque-id")
    assert calls[0][2]["auth"] == ("local@example.test", "local-secret")


def test_client_reauthenticates_once_after_401():
    settings = Settings(email="local@example.test", password="local-secret", max_retries=1)
    client = BrainClient(settings, sleep_fn=lambda _: None)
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

