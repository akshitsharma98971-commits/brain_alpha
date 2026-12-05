import json

import pytest
import requests
from pydantic import SecretStr, ValidationError

from brainlab.config import (
    GeminiSettings,
    OpenAISettings,
    load_gemini_settings,
    load_llm_provider,
    load_openai_settings,
)
from brainlab.llm import (
    AlphaIdea,
    GeminiAdapter,
    GeminiAdapterError,
    OpenAIAdapter,
    OpenAIAdapterError,
    SanitizedResearchContext,
)


def _idea(field_id="fund_quality"):
    return {
        "hypothesis": "High-quality firms with improving cash conversion are underpriced.",
        "inefficiency": "Investors may underreact to gradual cash conversion improvement.",
        "counterparty": "Short-horizon investors focused on reported earnings.",
        "horizon": "Several months",
        "expected_sign": "Positive",
        "fields": [field_id],
        "expression": "rank(fund_quality)",
        "category_target": "Regular",
        "settings": {
            "instrumentType": "EQUITY",
            "region": "USA",
            "delay": 1,
            "universe": "TOP3000",
            "language": "FASTEXPR",
            "neutralization": "SECTOR",
            "truncation": 0.02,
            "decay": 3,
            "pasteurization": "ON",
            "unitHandling": "VERIFY",
            "nanHandling": "ON",
        },
        "why_not_a_clone": "It uses a fundamental cash-flow field, not price momentum.",
        "known_risks": ["Coverage may vary by region."],
    }


def _context(**overrides):
    data = {
        "theme": "Cash conversion quality",
        "catalog_fields": [
            {
                "id": "fund_quality",
                "dataset": "fundamentals",
                "category": "fundamental",
                "subcategory": "quality",
                "type": "MATRIX",
                "coverage": 0.91,
                "description": "Sanitized field description",
            }
        ],
        "operator_catalog": [{"name": "rank", "description": "Cross-sectional rank"}],
        "used_field_ids": [],
        "alpha_metrics": [],
        "journal_summaries": [],
    }
    data.update(overrides)
    return SanitizedResearchContext.model_validate(data)


def test_generate_idea_sends_only_validated_context_and_parses_schema():
    settings = OpenAISettings(api_key=SecretStr("test-key"))
    session = requests.Session()
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(
        {
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": json.dumps(_idea())}],
                }
            ]
        }
    ).encode()
    captured = {}

    def post(url, **kwargs):
        captured.update(kwargs)
        return response

    session.post = post
    result = OpenAIAdapter(settings, session=session).generate_idea(_context())

    assert isinstance(result, AlphaIdea)
    assert result.fields == ["fund_quality"]
    assert captured["json"]["store"] is False
    assert captured["json"]["text"]["format"]["strict"] is True
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert "secret" not in captured["json"]["input"]


def test_rejects_unknown_catalog_field_id():
    settings = OpenAISettings(api_key=SecretStr("test-key"))
    session = requests.Session()
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(
        {
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": json.dumps(_idea("not_catalogued"))}
                    ],
                }
            ]
        }
    ).encode()
    session.post = lambda *args, **kwargs: response

    with pytest.raises(OpenAIAdapterError, match="outside the supplied catalog"):
        OpenAIAdapter(settings, session=session).generate_idea(_context())


def test_rejects_field_ids_marked_as_already_used():
    settings = OpenAISettings(api_key=SecretStr("test-key"))
    session = requests.Session()
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(
        {
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": json.dumps(_idea())}],
                }
            ]
        }
    ).encode()
    session.post = lambda *args, **kwargs: response

    with pytest.raises(OpenAIAdapterError, match="already used"):
        OpenAIAdapter(settings, session=session).generate_idea(
            _context(used_field_ids=["fund_quality"])
        )


def test_rejects_operator_names_outside_catalog():
    settings = OpenAISettings(api_key=SecretStr("test-key"))
    session = requests.Session()
    response = requests.Response()
    response.status_code = 200
    idea = _idea()
    idea["expression"] = "invented_operator(fund_quality)"
    response._content = json.dumps(
        {
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": json.dumps(idea)}],
                }
            ]
        }
    ).encode()
    session.post = lambda *args, **kwargs: response

    with pytest.raises(OpenAIAdapterError, match="operator names outside"):
        OpenAIAdapter(settings, session=session).generate_idea(_context())


def test_gemini_adapter_uses_interactions_structured_output_and_parses_idea():
    settings = GeminiSettings(api_key=SecretStr("test-gemini-key"))
    session = requests.Session()
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(
        {
            "id": "interaction-test",
            "status": "completed",
            "steps": [
                {
                    "type": "model_output",
                    "content": [{"type": "text", "text": json.dumps(_idea())}],
                }
            ],
        }
    ).encode()
    captured = {}

    def post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return response

    session.post = post
    idea = GeminiAdapter(settings, session=session).generate_idea(_context())

    assert idea.fields == ["fund_quality"]
    assert captured["url"].endswith("/v1beta/interactions")
    assert captured["headers"]["x-goog-api-key"] == "test-gemini-key"
    assert captured["json"]["response_format"]["mime_type"] == "application/json"
    assert captured["json"]["store"] is False
    assert "test-gemini-key" not in captured["json"]["input"]


def test_gemini_rejects_unknown_catalog_field():
    settings = GeminiSettings(api_key=SecretStr("test-gemini-key"))
    session = requests.Session()
    response = requests.Response()
    response.status_code = 200
    invalid_idea = _idea("not_catalogued")
    response._content = json.dumps(
        {
            "steps": [
                {
                    "type": "model_output",
                    "content": [{"type": "text", "text": json.dumps(invalid_idea)}],
                }
            ]
        }
    ).encode()
    session.post = lambda *args, **kwargs: response

    with pytest.raises(GeminiAdapterError, match="outside the supplied catalog"):
        GeminiAdapter(settings, session=session).generate_idea(_context())


def test_gemini_error_omits_provider_response_text():
    settings = GeminiSettings(api_key=SecretStr("test-gemini-key"))
    session = requests.Session()
    response = requests.Response()
    response.status_code = 401
    response._content = json.dumps(
        {"error": {"status": "PERMISSION_DENIED", "message": "private response"}}
    ).encode()
    session.post = lambda *args, **kwargs: response

    with pytest.raises(GeminiAdapterError) as caught:
        GeminiAdapter(settings, session=session).generate_idea(_context())

    assert "PERMISSION_DENIED" in str(caught.value)
    assert "private response" not in str(caught.value)


def test_gemini_retries_transient_503_before_succeeding():
    settings = GeminiSettings(api_key=SecretStr("test-gemini-key"))
    session = requests.Session()
    overloaded = requests.Response()
    overloaded.status_code = 503
    overloaded._content = b'{"error":{"status":"UNAVAILABLE"}}'
    success = requests.Response()
    success.status_code = 200
    success._content = json.dumps(
        {
            "steps": [
                {
                    "type": "model_output",
                    "content": [{"type": "text", "text": json.dumps(_idea())}],
                }
            ]
        }
    ).encode()
    responses = [overloaded, success]
    sleeps = []
    session.post = lambda *args, **kwargs: responses.pop(0)

    idea = GeminiAdapter(
        settings, session=session, max_retries=2, sleep_fn=sleeps.append
    ).generate_idea(_context())

    assert idea.fields == ["fund_quality"]
    assert sleeps == [1.0]


def test_load_gemini_settings_and_provider_selection(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "LLM_PROVIDER=gemini",
                "GEMINI_API_KEY=test-key",
                "GEMINI_MODEL=gemini-test",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert load_llm_provider(env_file) == "gemini"
    settings = load_gemini_settings(env_file)
    assert settings.api_key.get_secret_value() == "test-key"
    assert settings.model == "gemini-test"


def test_provider_defaults_to_gemini_when_only_gemini_key_exists(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=test-key\n", encoding="utf-8")

    assert load_llm_provider(env_file) == "gemini"


@pytest.mark.parametrize(
    ("error_type", "error_code", "expected"),
    [
        ("insufficient_quota", "insufficient_quota", "billing"),
        ("rate_limit_error", "rate_limit_exceeded", "rate limit"),
    ],
)
def test_429_reports_safe_provider_code_without_echoing_response_text(
    error_type, error_code, expected
):
    settings = OpenAISettings(api_key=SecretStr("test-key"))
    session = requests.Session()
    response = requests.Response()
    response.status_code = 429
    response._content = json.dumps(
        {
            "error": {
                "type": error_type,
                "code": error_code,
                "message": "do not echo this private provider message",
            }
        }
    ).encode()
    session.post = lambda *args, **kwargs: response

    with pytest.raises(OpenAIAdapterError) as caught:
        OpenAIAdapter(settings, session=session).generate_idea(_context())

    assert error_code in str(caught.value)
    assert expected in str(caught.value).lower()
    assert "private provider message" not in str(caught.value)


def test_context_refuses_unapproved_raw_data_keys():
    with pytest.raises(ValidationError):
        _context(raw_prices=[1.0, 2.0])


def test_openai_settings_require_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=\n", encoding="utf-8")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        load_openai_settings(env_file)
