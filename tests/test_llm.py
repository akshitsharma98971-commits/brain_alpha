import json

import pytest
import requests
from pydantic import SecretStr, ValidationError

from brainlab.config import OpenAISettings, load_openai_settings
from brainlab.llm import (
    AlphaIdea,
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


def test_context_refuses_unapproved_raw_data_keys():
    with pytest.raises(ValidationError):
        _context(raw_prices=[1.0, 2.0])


def test_openai_settings_require_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=\n", encoding="utf-8")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        load_openai_settings(env_file)
