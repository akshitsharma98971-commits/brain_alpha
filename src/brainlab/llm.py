"""Single-idea OpenAI adapter with a strict sanitized input/output contract."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Literal

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from brainlab.config import GeminiSettings, OpenAISettings

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
GEMINI_INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "hypothesis": {"type": "string"},
        "inefficiency": {"type": "string"},
        "counterparty": {"type": "string"},
        "horizon": {"type": "string"},
        "expected_sign": {"type": "string"},
        "fields": {"type": "array", "items": {"type": "string"}},
        "expression": {"type": "string"},
        "category_target": {"type": "string", "enum": ["PowerPool", "Atom", "Regular"]},
        "settings": {
            "type": "object",
            "properties": {
                "instrumentType": {"type": "string", "enum": ["EQUITY"]},
                "region": {
                    "type": "string",
                    "enum": [
                        "USA",
                        "GLB",
                        "EUR",
                        "ASI",
                        "CHN",
                        "KOR",
                        "TWN",
                        "AMR",
                        "IND",
                        "DEU",
                        "GBR",
                    ],
                },
                "delay": {"type": "integer", "enum": [1]},
                "universe": {"type": "string", "enum": ["TOP3000", "TOP1000", "TOP500"]},
                "language": {"type": "string", "enum": ["FASTEXPR"]},
                "neutralization": {
                    "type": "string",
                    "enum": ["MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY"],
                },
        "truncation": {"type": "number", "minimum": 0.01, "maximum": 0.02},
        "decay": {"type": "integer", "minimum": 0, "maximum": 3},
                "pasteurization": {"type": "string", "enum": ["ON"]},
                "unitHandling": {"type": "string", "enum": ["VERIFY"]},
                "nanHandling": {"type": "string", "enum": ["ON", "OFF"]},
            },
            "required": [
                "instrumentType",
                "region",
                "delay",
                "universe",
                "language",
                "neutralization",
                "truncation",
                "decay",
                "pasteurization",
                "unitHandling",
                "nanHandling",
            ],
            "additionalProperties": False,
        },
        "why_not_a_clone": {"type": "string"},
        "known_risks": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "hypothesis",
        "inefficiency",
        "counterparty",
        "horizon",
        "expected_sign",
        "fields",
        "expression",
        "category_target",
        "settings",
        "why_not_a_clone",
        "known_risks",
    ],
    "additionalProperties": False,
}

SYSTEM_INSTRUCTIONS = """You are a quantitative research idea assistant. Produce exactly one
candidate idea.
Use only the sanitized catalog field IDs and metadata, operator catalog, prior-alpha metrics, and
journal summaries provided in the input. Never request or infer raw market/fundamental values,
credentials, cookies, session objects, or secrets. Do not invent field IDs, operators, API setting
keys, or platform facts. Use only field IDs and operator names from the supplied catalogs. Keep the
hypothesis to at most two plain
sentences. Start from an economic reason and identify the counterparty. Avoid parameter sweeps,
window-only variants, public-template signals, and ideas that duplicate the listed used field IDs.
Do not simulate or submit anything. Select conservative settings from the supplied schema. The exact
platform test-period and position-cap setting keys are not included here; do not invent them.
"""


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class CatalogField(StrictModel):
    field_id: str = Field(alias="id", min_length=1)
    dataset: str = ""
    category: str = ""
    subcategory: str = ""
    data_type: str = Field(default="", alias="type")
    coverage: float | int | None = None
    description: str = ""


class CatalogOperator(StrictModel):
    name: str = Field(min_length=1)
    category: str = ""
    description: str = ""


class AlphaMetrics(StrictModel):
    alpha_id: str
    category: str = ""
    status: str = ""
    sharpe: float | None = None
    fitness: float | None = None
    turnover: float | None = None
    margin: float | None = None
    self_correlation: float | None = None
    production_correlation: float | None = None


class SanitizedResearchContext(StrictModel):
    theme: str = Field(min_length=1, max_length=200)
    catalog_fields: list[CatalogField] = Field(max_length=100)
    operator_catalog: list[CatalogOperator] = Field(max_length=300)
    used_field_ids: list[str] = Field(default_factory=list, max_length=500)
    alpha_metrics: list[AlphaMetrics] = Field(default_factory=list, max_length=500)
    journal_summaries: list[str] = Field(default_factory=list, max_length=100)


class SimulationSettings(StrictModel):
    instrument_type: Literal["EQUITY"] = Field(alias="instrumentType")
    region: Literal["USA", "GLB", "EUR", "ASI", "CHN", "KOR", "TWN", "AMR", "IND", "DEU", "GBR"]
    delay: Literal[1]
    universe: Literal["TOP3000", "TOP1000", "TOP500"]
    language: Literal["FASTEXPR"]
    neutralization: Literal["MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY"]
    truncation: float = Field(ge=0.01, le=0.02)
    decay: int = Field(ge=0, le=3)
    pasteurization: Literal["ON"]
    unit_handling: Literal["VERIFY"] = Field(alias="unitHandling")
    nan_handling: Literal["ON", "OFF"] = Field(alias="nanHandling")


class AlphaIdea(StrictModel):
    hypothesis: str = Field(min_length=1)
    inefficiency: str = Field(min_length=1)
    counterparty: str = Field(min_length=1)
    horizon: str = Field(min_length=1)
    expected_sign: str = Field(min_length=1)
    fields: list[str] = Field(min_length=1, max_length=4)
    expression: str = Field(min_length=1)
    category_target: Literal["PowerPool", "Atom", "Regular"]
    settings: SimulationSettings
    why_not_a_clone: str = Field(min_length=1)
    known_risks: list[str]

    @model_validator(mode="after")
    def field_ids_must_be_unique(self) -> AlphaIdea:
        if len(self.fields) != len(set(self.fields)):
            raise ValueError("fields must not contain duplicate IDs")
        return self


class OpenAIAdapterError(RuntimeError):
    """Safe, user-facing OpenAI adapter error without response-body secrets."""


class GeminiAdapterError(RuntimeError):
    """Safe, user-facing Gemini adapter error without response-body secrets."""


def _safe_provider_error_code(response: requests.Response) -> tuple[str | None, str | None]:
    """Expose only the documented machine-readable type/code, never provider text."""
    try:
        payload = response.json()
    except ValueError:
        return None, None
    if not isinstance(payload, dict) or not isinstance(payload.get("error"), dict):
        return None, None
    error = payload["error"]

    def safe_label(value: object) -> str | None:
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value):
            return None
        return value

    return safe_label(error.get("type")), safe_label(error.get("code"))


class OpenAIAdapter:
    def __init__(
        self,
        settings: OpenAISettings,
        *,
        session: requests.Session | None = None,
        timeout_seconds: float = 90.0,
    ) -> None:
        self.settings = settings
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds

    def generate_idea(self, context: SanitizedResearchContext) -> AlphaIdea:
        """Send only the validated context and return one schema-checked idea."""
        allowed_ids = {field.field_id for field in context.catalog_fields}
        if not allowed_ids:
            raise OpenAIAdapterError("The sanitized catalog slice contains no field IDs.")
        if not context.operator_catalog:
            raise OpenAIAdapterError("The sanitized operator catalog is empty.")

        request_body = {
            "model": self.settings.model,
            "max_output_tokens": 2000,
            "reasoning": {"effort": self.settings.reasoning_effort},
            "instructions": SYSTEM_INSTRUCTIONS,
            "input": json.dumps(context.model_dump(mode="json", by_alias=True), ensure_ascii=False),
            "store": False,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "brain_alpha_idea",
                    "strict": True,
                    "schema": OUTPUT_SCHEMA,
                }
            },
        }
        try:
            response = self.session.post(
                OPENAI_RESPONSES_URL,
                headers={
                    "Authorization": f"Bearer {self.settings.api_key.get_secret_value()}",
                    "Content-Type": "application/json",
                },
                json=request_body,
                timeout=self.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise OpenAIAdapterError(
                "OpenAI request failed; check network and timeout settings."
            ) from exc

        if not 200 <= response.status_code < 300:
            error_type, error_code = _safe_provider_error_code(response)
            if response.status_code == 429:
                details = ", ".join(
                    f"{label}={value}"
                    for label, value in (("type", error_type), ("code", error_code))
                    if value
                )
                if error_code == "insufficient_quota":
                    guidance = (
                        "OpenAI reports insufficient quota. Check the API project's usage, "
                        "billing, and spending limit."
                    )
                elif error_code == "rate_limit_exceeded" or error_type == "rate_limit_error":
                    guidance = (
                        "OpenAI reports a rate limit. Wait before retrying and check the "
                        "project's rate limits."
                    )
                else:
                    guidance = (
                        "Check the API project's usage, billing, spending limit, and rate limits."
                    )
                suffix = f" ({details})" if details else ""
                raise OpenAIAdapterError(
                    f"OpenAI request failed with HTTP 429{suffix}. {guidance} "
                    "Response text was omitted."
                )
            details = ", ".join(
                f"{label}={value}"
                for label, value in (("type", error_type), ("code", error_code))
                if value
            )
            suffix = f" ({details})" if details else ""
            raise OpenAIAdapterError(
                f"OpenAI request failed with HTTP {response.status_code}{suffix}; "
                "response text was omitted."
            )
        try:
            response_data = response.json()
            output_text = _extract_output_text(response_data)
            idea = AlphaIdea.model_validate_json(output_text)
        except (ValueError, ValidationError, TypeError) as exc:
            raise OpenAIAdapterError(
                "OpenAI returned a response that did not match the idea schema."
            ) from exc

        unknown_ids = set(idea.fields) - allowed_ids
        if unknown_ids:
            raise OpenAIAdapterError(
                "OpenAI returned field IDs outside the supplied catalog slice."
            )
        reused_ids = set(idea.fields) & set(context.used_field_ids)
        if reused_ids:
            raise OpenAIAdapterError("OpenAI reused a field ID marked as already used.")
        allowed_operators = {operator.name for operator in context.operator_catalog}
        called_operators = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", idea.expression))
        unknown_operators = called_operators - allowed_operators
        if unknown_operators:
            raise OpenAIAdapterError("OpenAI returned operator names outside the supplied catalog.")
        return idea


class GeminiAdapter:
    """Single-idea Gemini adapter with the same strict schema and local checks."""

    def __init__(
        self,
        settings: GeminiSettings,
        *,
        session: requests.Session | None = None,
        timeout_seconds: float = 90.0,
        max_retries: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.sleep_fn = sleep_fn

    def generate_idea(self, context: SanitizedResearchContext) -> AlphaIdea:
        _check_context_has_catalog(context, GeminiAdapterError)
        request_body = {
            "model": self.settings.model,
            "input": (
                SYSTEM_INSTRUCTIONS
                + "\n\nSanitized research context:\n"
                + json.dumps(context.model_dump(mode="json", by_alias=True), ensure_ascii=False)
            ),
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": OUTPUT_SCHEMA,
            },
            "store": False,
        }
        headers = {
            "x-goog-api-key": self.settings.api_key.get_secret_value(),
            "Content-Type": "application/json",
        }
        response: requests.Response | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.post(
                    GEMINI_INTERACTIONS_URL,
                    headers=headers,
                    json=request_body,
                    timeout=self.timeout_seconds,
                )
            except requests.RequestException as exc:
                if attempt < self.max_retries:
                    self.sleep_fn(float(2**attempt))
                    continue
                raise GeminiAdapterError(
                    "Gemini request failed; check network and timeout settings."
                ) from exc
            if response.status_code in {500, 502, 503, 504} and attempt < self.max_retries:
                self.sleep_fn(float(2**attempt))
                continue
            break
        assert response is not None

        if not 200 <= response.status_code < 300:
            status = _safe_gemini_error_status(response)
            suffix = f" ({status})" if status else ""
            if response.status_code == 401 or response.status_code == 403:
                guidance = "Check that GEMINI_API_KEY is active and allowed for the Gemini API."
            elif response.status_code == 429:
                guidance = "Check Gemini API quota and rate limits before retrying."
            elif response.status_code == 503:
                guidance = (
                    "Gemini is temporarily unavailable or overloaded; wait briefly and retry."
                )
            elif response.status_code in {500, 502, 504}:
                guidance = "Gemini returned a temporary service error; wait briefly and retry."
            elif response.status_code == 404:
                guidance = "Check that the Gemini model name is available to this API project."
            else:
                guidance = "Check the Gemini model name and API request settings."
            raise GeminiAdapterError(
                f"Gemini request failed with HTTP {response.status_code}{suffix}. {guidance} "
                "Response text was omitted."
            )
        try:
            response_data = response.json()
            output_text = _extract_interaction_output_text(response_data)
            idea = AlphaIdea.model_validate_json(output_text)
        except (ValueError, ValidationError, TypeError) as exc:
            raise GeminiAdapterError(
                "Gemini returned a response that did not match the idea schema."
            ) from exc
        return _validate_candidate_against_context(idea, context, GeminiAdapterError)


def _check_context_has_catalog(
    context: SanitizedResearchContext, error_type: type[RuntimeError]
) -> None:
    if not context.catalog_fields:
        raise error_type("The sanitized catalog slice contains no field IDs.")
    if not context.operator_catalog:
        raise error_type("The sanitized operator catalog is empty.")


def _validate_candidate_against_context(
    idea: AlphaIdea,
    context: SanitizedResearchContext,
    error_type: type[RuntimeError],
) -> AlphaIdea:
    allowed_ids = {field.field_id for field in context.catalog_fields}
    unknown_ids = set(idea.fields) - allowed_ids
    if unknown_ids:
        raise error_type("The model returned field IDs outside the supplied catalog slice.")
    if set(idea.fields) & set(context.used_field_ids):
        raise error_type("The model reused a field ID marked as already used.")
    allowed_operators = {operator.name for operator in context.operator_catalog}
    called_operators = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", idea.expression))
    if called_operators - allowed_operators:
        raise error_type("The model returned operator names outside the supplied catalog.")
    return idea


def _safe_gemini_error_status(response: requests.Response) -> str | None:
    try:
        payload = response.json()
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if not isinstance(error, dict):
        return None
    status = error.get("status")
    if isinstance(status, str) and re.fullmatch(r"[A-Z0-9_]{1,64}", status):
        return status
    return None


def _extract_interaction_output_text(response_data: object) -> str:
    if not isinstance(response_data, dict):
        raise ValueError("Gemini interaction response must be an object")
    steps = response_data.get("steps")
    if not isinstance(steps, list):
        raise ValueError("Gemini interaction response has no steps")
    chunks: list[str] = []
    for step in steps:
        if not isinstance(step, dict) or step.get("type") != "model_output":
            continue
        content = step.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    chunks.append(text)
    if not chunks:
        raise ValueError("Gemini interaction response has no text output")
    return "".join(chunks)


def _extract_output_text(response_data: object) -> str:
    if not isinstance(response_data, dict):
        raise ValueError("response must be an object")
    output = response_data.get("output")
    if not isinstance(output, list):
        raise ValueError("response output is missing")
    chunks: list[str] = []
    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "output_text":
                value = part.get("text")
                if isinstance(value, str):
                    chunks.append(value)
    if not chunks:
        raise ValueError("response has no output text")
    return "".join(chunks)
