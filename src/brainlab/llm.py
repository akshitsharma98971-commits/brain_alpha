"""Sanitized LLM adapters for single-idea, batch-hypothesis, and diagnostic refinement."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any, Literal

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from brainlab.config import DeepSeekSettings, GeminiSettings, GroqSettings, OpenAISettings

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
GEMINI_INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
DEEPSEEK_CHAT_COMPLETIONS_URL = "https://api.deepseek.com/chat/completions"

_IDEA_PROPERTIES: dict[str, Any] = {
    "hypothesis": {"type": "string"},
    "inefficiency": {"type": "string"},
    "counterparty": {"type": "string"},
    "horizon": {"type": "string"},
    "expected_sign": {"type": "string"},
    "failure_conditions": {"type": "string"},
    "falsification_test": {"type": "string"},
    "dataset_category": {"type": "string"},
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
            "universe": {
                "type": "string",
                "enum": [
                    "TOP3000",
                    "TOP2000",
                    "TOP1000",
                    "TOP500",
                    "TOP2500",
                    "TOP1200",
                    "TOP800",
                    "TOP400",
                    "TOPCS1600",
                    "TOP2000U",
                    "TOP600",
                    "TOP700",
                    "TOP200",
                    "TOPSP500",
                    "MINVOL1M",
                    "MINVOL10M",
                    "TOPDIV3000",
                    "LARGE",
                    "MEDIUM",
                    "SMALL",
                ],
            },
            "language": {"type": "string", "enum": ["FASTEXPR"]},
            "neutralization": {
                "type": "string",
                "enum": [
                    "NONE",
                    "MARKET",
                    "SECTOR",
                    "INDUSTRY",
                    "SUBINDUSTRY",
                    "COUNTRY",
                    "CROWDING",
                    "FAST",
                    "SLOW",
                    "SLOW_AND_FAST",
                    "STATISTICAL",
                    "REVERSION_AND_MOMENTUM",
                ],
            },
            "truncation": {"type": "number", "minimum": 0.01, "maximum": 0.05},
            "decay": {"type": "integer", "minimum": 0, "maximum": 5},
            "pasteurization": {"type": "string", "enum": ["ON"]},
            "unitHandling": {"type": "string", "enum": ["VERIFY"]},
            "nanHandling": {"type": "string", "enum": ["ON", "OFF"]},
            "testPeriod": {
                "type": "string",
                "enum": [
                    "P0Y0M0D",
                    "P1Y0M0D",
                    "P2Y0M0D",
                    "P3Y0M0D",
                    "P4Y0M0D",
                    "P5Y0M0D",
                    "P6Y0M0D",
                ],
            },
            "maxPosition": {"type": "string", "enum": ["OFF", "ON"]},
            "maxTrade": {"type": "string", "enum": ["OFF", "ON"]},
            "visualization": {"type": "boolean"},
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
}

_IDEA_REQUIRED = [
    "hypothesis",
    "inefficiency",
    "counterparty",
    "horizon",
    "expected_sign",
    "failure_conditions",
    "falsification_test",
    "dataset_category",
    "fields",
    "expression",
    "category_target",
    "settings",
    "why_not_a_clone",
    "known_risks",
]

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": _IDEA_PROPERTIES,
    "required": _IDEA_REQUIRED,
    "additionalProperties": False,
}

BATCH_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ideas": {
            "type": "array",
            "items": OUTPUT_SCHEMA,
        }
    },
    "required": ["ideas"],
    "additionalProperties": False,
}

SYSTEM_INSTRUCTIONS = """You are a disciplined WorldQuant BRAIN quantitative research assistant.
Use ONLY the sanitized catalog_fields, operator_catalog (including operator definitions and types),
alpha_metrics, and journal_summaries provided in the input.
Never request or infer raw market values, credentials, cookies, or secrets. Do not invent field IDs,
operator names, setting keys, or platform facts.

STRICT FASTEXPR TYPE & UNIT RULES (to avoid simulation errors):
1. Check each field's "type" in catalog_fields:
   - VECTOR fields MUST be reduced first with vec_avg(field) or vec_sum(field) before any matrix,
     time-series, or arithmetic operator.
   - MATRIX fields must NEVER be passed to vec_* operators.
2. UNIT HYGIENE:
   - Raw fundamental, analyst, option, and model fields have incompatible units.
   - Always normalize each operand with rank(...), zscore(...), group_rank(..., industry), or
     ts_zscore(..., 63) BEFORE calling add(), subtract(), +, or - across distinct fields.
   - Guard every division denominator with max(abs(denom), 0.0001) or abs(denom).
3. GROUP OPERATORS:
   - Only pass valid group identifiers (market, sector, industry, subindustry, country, exchange)
     or a GROUP-type catalog field as the group argument of group_* operators.
4. ECONOMIC & SIGNAL QUALITY DISCIPLINE:
   - Keep hypothesis to at most two plain sentences; name the counterparty, horizon, expected_sign,
     failure_conditions, and falsification_test.
   - NEVER emit trivial single-field rank(zscore(X)) or rank(X); build orthogonal spreads,
     peer-relative signals (group_rank / group_neutralize), or multi-horizon changes
     (ts_delta / ts_zscore / ts_mean) with decay 2-5 and SUBINDUSTRY/INDUSTRY neutralization
     so turnover stays < 0.25, margin > 5 bps, and production correlation < 0.65.
   - Category targets: PowerPool (<=8 ops, <=3 fields), Atom (1 subcategory only), Regular.
   - Avoid parameter sweeps, window-only variants, textbook RSI/MACD/Bollinger/raw-close templates,
     and any field IDs listed in used_field_ids.
   - Use standard windows (multiples of 5 or 21, always > 2), <= 4 fields, <= 8 operators.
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
    definition: str = ""
    scope: list[str] = Field(default_factory=list)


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
    universe: Literal[
        "TOP3000",
        "TOP2000",
        "TOP1000",
        "TOP500",
        "TOP2500",
        "TOP1200",
        "TOP800",
        "TOP400",
        "TOPCS1600",
        "TOP2000U",
        "TOP600",
        "TOP700",
        "TOP200",
        "TOPSP500",
        "MINVOL1M",
        "MINVOL10M",
        "TOPDIV3000",
        "LARGE",
        "MEDIUM",
        "SMALL",
    ]
    language: Literal["FASTEXPR"]
    neutralization: Literal[
        "NONE",
        "MARKET",
        "SECTOR",
        "INDUSTRY",
        "SUBINDUSTRY",
        "COUNTRY",
        "CROWDING",
        "FAST",
        "SLOW",
        "SLOW_AND_FAST",
        "STATISTICAL",
        "REVERSION_AND_MOMENTUM",
    ]
    truncation: float = Field(ge=0.01, le=0.05)
    decay: int = Field(ge=0, le=5)
    pasteurization: Literal["ON"]
    unit_handling: Literal["VERIFY"] = Field(alias="unitHandling")
    nan_handling: Literal["ON", "OFF"] = Field(alias="nanHandling")
    test_period: Literal[
        "P0Y0M0D", "P1Y0M0D", "P2Y0M0D", "P3Y0M0D", "P4Y0M0D", "P5Y0M0D", "P6Y0M0D"
    ] = Field(default="P0Y0M0D", alias="testPeriod")
    max_position: Literal["OFF", "ON"] = Field(default="OFF", alias="maxPosition")
    max_trade: Literal["OFF", "ON"] = Field(default="OFF", alias="maxTrade")
    visualization: bool = False


class AlphaIdea(StrictModel):
    hypothesis: str = Field(min_length=1)
    inefficiency: str = Field(min_length=1)
    counterparty: str = Field(min_length=1)
    horizon: str = Field(min_length=1)
    expected_sign: str = Field(min_length=1)
    failure_conditions: str = ""
    falsification_test: str = ""
    dataset_category: str = ""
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


class IdeaBatch(StrictModel):
    ideas: list[AlphaIdea] = Field(min_length=1)


class OpenAIAdapterError(RuntimeError):
    """Safe, user-facing OpenAI adapter error without response-body secrets."""


class GeminiAdapterError(RuntimeError):
    """Safe, user-facing Gemini adapter error without response-body secrets."""


class GroqAdapterError(RuntimeError):
    """Safe, user-facing Groq adapter error without response-body secrets."""


class DeepSeekAdapterError(RuntimeError):
    """Safe, user-facing DeepSeek adapter error without response-body secrets."""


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

    def _post_responses(
        self,
        *,
        instructions: str,
        user_input: str,
        schema_name: str,
        schema: dict[str, Any],
        max_output_tokens: int = 2400,
    ) -> str:
        request_body = {
            "model": self.settings.model,
            "max_output_tokens": max_output_tokens,
            "reasoning": {"effort": self.settings.reasoning_effort},
            "instructions": instructions,
            "input": user_input,
            "store": False,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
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
            details = ", ".join(
                f"{label}={value}"
                for label, value in (("type", error_type), ("code", error_code))
                if value
            )
            suffix = f" ({details})" if details else ""
            if response.status_code == 429:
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
                raise OpenAIAdapterError(
                    f"OpenAI request failed with HTTP 429{suffix}. {guidance} "
                    "Response text was omitted."
                )
            raise OpenAIAdapterError(
                f"OpenAI request failed with HTTP {response.status_code}{suffix}; "
                "response text was omitted."
            )
        try:
            return _extract_output_text(response.json())
        except (ValueError, TypeError) as exc:
            raise OpenAIAdapterError(
                "OpenAI returned a response that did not match the idea schema."
            ) from exc

    def generate_idea(self, context: SanitizedResearchContext) -> AlphaIdea:
        """Send only the validated context and return one schema-checked idea."""
        _check_context_has_catalog(context, OpenAIAdapterError)
        output_text = self._post_responses(
            instructions=SYSTEM_INSTRUCTIONS,
            user_input=json.dumps(
                context.model_dump(mode="json", by_alias=True), ensure_ascii=False
            ),
            schema_name="brain_alpha_idea",
            schema=OUTPUT_SCHEMA,
        )
        try:
            idea = AlphaIdea.model_validate_json(output_text)
        except (ValueError, ValidationError, TypeError) as exc:
            raise OpenAIAdapterError(
                "OpenAI returned a response that did not match the idea schema."
            ) from exc
        return _validate_candidate_against_context(idea, context, OpenAIAdapterError)

    def generate_ideas(self, context: SanitizedResearchContext, count: int = 5) -> list[AlphaIdea]:
        """Generate multiple distinct, non-overlapping alpha hypotheses in one call."""
        _check_context_has_catalog(context, OpenAIAdapterError)
        target = max(1, min(count, 20))
        prompt = (
            f"Generate {target} distinct, orthogonal alpha hypotheses in the 'ideas' array. "
            "Each idea MUST use different primary fields (no shared core field) "
            "and represent a genuinely different economic mechanism."
        )
        output_text = self._post_responses(
            instructions=SYSTEM_INSTRUCTIONS + "\n\n" + prompt,
            user_input=json.dumps(
                context.model_dump(mode="json", by_alias=True), ensure_ascii=False
            ),
            schema_name="brain_alpha_idea_batch",
            schema=BATCH_OUTPUT_SCHEMA,
            max_output_tokens=min(12000, 1400 * target),
        )
        try:
            batch = IdeaBatch.model_validate_json(output_text)
        except (ValueError, ValidationError, TypeError) as exc:
            raise OpenAIAdapterError(
                "OpenAI returned a batch response that did not match the idea schema."
            ) from exc
        validated: list[AlphaIdea] = []
        for idea in batch.ideas:
            try:
                validated.append(
                    _validate_candidate_against_context(idea, context, OpenAIAdapterError)
                )
            except OpenAIAdapterError:
                continue
        if not validated:
            raise OpenAIAdapterError("OpenAI batch returned no valid catalog-grounded ideas.")
        return validated

    def refine_idea(
        self,
        context: SanitizedResearchContext,
        idea: AlphaIdea,
        diagnosis_summary: str,
    ) -> AlphaIdea:
        """Apply at most one justified diagnostic fix or setting change."""
        _check_context_has_catalog(context, OpenAIAdapterError)
        payload = {
            "previous_idea": idea.model_dump(mode="json", by_alias=True),
            "diagnosis": diagnosis_summary,
            "context": context.model_dump(mode="json", by_alias=True),
        }
        instructions = (
            SYSTEM_INSTRUCTIONS
            + "\n\nDIAGNOSTIC REFINEMENT MODE: Apply ONLY the single justified change requested "
            "in diagnosis. Do NOT change unrelated fields or do a parameter sweep."
        )
        output_text = self._post_responses(
            instructions=instructions,
            user_input=json.dumps(payload, ensure_ascii=False),
            schema_name="brain_alpha_idea_refinement",
            schema=OUTPUT_SCHEMA,
        )
        try:
            refined = AlphaIdea.model_validate_json(output_text)
        except (ValueError, ValidationError, TypeError) as exc:
            raise OpenAIAdapterError("OpenAI refinement did not match the idea schema.") from exc
        allowed_ids = {f.field_id for f in context.catalog_fields}
        if set(refined.fields) - allowed_ids:
            raise OpenAIAdapterError(
                "OpenAI returned field IDs outside the supplied catalog slice."
            )
        allowed_operators = {op.name for op in context.operator_catalog}
        called = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", refined.expression))
        if called - allowed_operators:
            raise OpenAIAdapterError("OpenAI returned operator names outside the supplied catalog.")
        return refined


class GeminiAdapter:
    """Gemini adapter supporting single-idea, batch-hypothesis, and diagnostic refinement."""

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

    def _post_interaction(self, prompt_text: str, schema: dict[str, Any]) -> str:
        request_body = {
            "model": self.settings.model,
            "input": prompt_text,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": schema,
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
            if response.status_code in (401, 403):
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
            return _extract_interaction_output_text(response.json())
        except (ValueError, TypeError) as exc:
            raise GeminiAdapterError(
                "Gemini returned a response that did not match the idea schema."
            ) from exc

    def generate_idea(self, context: SanitizedResearchContext) -> AlphaIdea:
        _check_context_has_catalog(context, GeminiAdapterError)
        prompt = (
            SYSTEM_INSTRUCTIONS
            + "\n\nSanitized research context:\n"
            + json.dumps(context.model_dump(mode="json", by_alias=True), ensure_ascii=False)
        )
        output_text = self._post_interaction(prompt, OUTPUT_SCHEMA)
        try:
            idea = AlphaIdea.model_validate_json(output_text)
        except (ValueError, ValidationError, TypeError) as exc:
            raise GeminiAdapterError(
                "Gemini returned a response that did not match the idea schema."
            ) from exc
        return _validate_candidate_against_context(idea, context, GeminiAdapterError)

    def generate_ideas(self, context: SanitizedResearchContext, count: int = 5) -> list[AlphaIdea]:
        _check_context_has_catalog(context, GeminiAdapterError)
        target = max(1, min(count, 20))
        prompt = (
            SYSTEM_INSTRUCTIONS
            + f"\n\nGenerate {target} distinct, orthogonal alpha hypotheses in the 'ideas' array. "
            "Each idea MUST use different primary fields (no shared core field) "
            "and test a genuinely distinct economic mechanism.\n\nSanitized research context:\n"
            + json.dumps(context.model_dump(mode="json", by_alias=True), ensure_ascii=False)
        )
        output_text = self._post_interaction(prompt, BATCH_OUTPUT_SCHEMA)
        try:
            batch = IdeaBatch.model_validate_json(output_text)
        except (ValueError, ValidationError, TypeError) as exc:
            raise GeminiAdapterError(
                "Gemini returned a batch response that did not match the idea schema."
            ) from exc
        validated: list[AlphaIdea] = []
        for idea in batch.ideas:
            try:
                validated.append(
                    _validate_candidate_against_context(idea, context, GeminiAdapterError)
                )
            except GeminiAdapterError:
                continue
        if not validated:
            raise GeminiAdapterError("Gemini batch returned no valid catalog-grounded ideas.")
        return validated

    def refine_idea(
        self,
        context: SanitizedResearchContext,
        idea: AlphaIdea,
        diagnosis_summary: str,
    ) -> AlphaIdea:
        _check_context_has_catalog(context, GeminiAdapterError)
        payload = {
            "previous_idea": idea.model_dump(mode="json", by_alias=True),
            "diagnosis": diagnosis_summary,
            "context": context.model_dump(mode="json", by_alias=True),
        }
        prompt = (
            SYSTEM_INSTRUCTIONS
            + "\n\nDIAGNOSTIC REFINEMENT MODE: Apply ONLY the single justified change requested "
            "in diagnosis. Do NOT change unrelated fields or do a parameter sweep.\n\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        output_text = self._post_interaction(prompt, OUTPUT_SCHEMA)
        try:
            refined = AlphaIdea.model_validate_json(output_text)
        except (ValueError, ValidationError, TypeError) as exc:
            raise GeminiAdapterError("Gemini refinement did not match the idea schema.") from exc
        allowed_ids = {f.field_id for f in context.catalog_fields}
        if set(refined.fields) - allowed_ids:
            raise GeminiAdapterError(
                "The model returned field IDs outside the supplied catalog slice."
            )
        allowed_operators = {op.name for op in context.operator_catalog}
        called = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", refined.expression))
        if called - allowed_operators:
            raise GeminiAdapterError(
                "The model returned operator names outside the supplied catalog."
            )
        return refined


class GroqAdapter:
    """Groq Chat Completions adapter with structured JSON schema & safe fallbacks."""

    def __init__(
        self,
        settings: GroqSettings,
        *,
        session: requests.Session | None = None,
        timeout_seconds: float = 90.0,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.sleep_fn = sleep_fn

    def _post_chat_completions(
        self,
        *,
        instructions: str,
        user_input: str,
        schema_name: str,
        schema: dict[str, Any],
        max_tokens: int = 4096,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.settings.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        response_format: dict[str, Any] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": schema,
            },
        }
        fallback_used = False
        current_max_tokens = max_tokens
        response: requests.Response | None = None

        for attempt in range(self.max_retries + 2):
            sys_content = instructions
            if fallback_used:
                sys_content = (
                    instructions
                    + "\n\nReturn valid JSON matching this JSON schema:\n"
                    + json.dumps(schema, ensure_ascii=False)
                )
            request_body = {
                "model": self.settings.model,
                "messages": [
                    {"role": "system", "content": sys_content},
                    {"role": "user", "content": user_input},
                ],
                "temperature": 0.3,
                "max_completion_tokens": current_max_tokens,
                "response_format": response_format,
            }
            try:
                response = self.session.post(
                    GROQ_CHAT_COMPLETIONS_URL,
                    headers=headers,
                    json=request_body,
                    timeout=self.timeout_seconds,
                )
            except requests.RequestException as exc:
                if attempt < self.max_retries:
                    self.sleep_fn(float(2**attempt))
                    continue
                raise GroqAdapterError(
                    "Groq request failed; check network and timeout settings."
                ) from exc

            if response.status_code == 400 and not fallback_used:
                # Some Groq models only support json_object instead of strict json_schema.
                fallback_used = True
                response_format = {"type": "json_object"}
                continue

            if (
                response.status_code in {413, 429, 500, 502, 503, 504}
                and attempt < self.max_retries
            ):
                if response.status_code == 413:
                    current_max_tokens = max(900, current_max_tokens // 2)
                retry_after = response.headers.get("Retry-After")
                default_wait = (
                    float(min(30, 5 * (attempt + 1)))
                    if response.status_code in {413, 429}
                    else float(2**attempt)
                )
                try:
                    wait = max(1.0, min(float(retry_after), 60.0)) if retry_after else default_wait
                except ValueError:
                    wait = default_wait
                self.sleep_fn(wait)
                continue
            break

        assert response is not None
        if not 200 <= response.status_code < 300:
            error_type, error_code = _safe_provider_error_code(response)
            details = ", ".join(
                f"{label}={value}"
                for label, value in (("type", error_type), ("code", error_code))
                if value
            )
            suffix = f" ({details})" if details else ""
            if response.status_code in (401, 403):
                guidance = "Check that GROQ_API_KEY / GRAQ_API_KEY is active and valid."
            elif response.status_code in (413, 429):
                guidance = (
                    "Groq token/rate limit (TPM) reached; wait 30-60s or set "
                    "GROQ_MODEL=llama-3.3-70b-versatile."
                )
            elif response.status_code == 404:
                guidance = "Check that GROQ_MODEL / GRAQ_MODEL is available on Groq."
            else:
                guidance = "Check the Groq model name and request settings."
            raise GroqAdapterError(
                f"Groq request failed with HTTP {response.status_code}{suffix}. {guidance} "
                "Response text was omitted."
            )
        try:
            return _extract_chat_completion_text(response.json())
        except (ValueError, TypeError) as exc:
            raise GroqAdapterError(
                "Groq returned a response that did not match the idea schema."
            ) from exc

    def generate_idea(self, context: SanitizedResearchContext) -> AlphaIdea:
        _check_context_has_catalog(context, GroqAdapterError)
        compact = _compact_context_dict(context, max_fields=18)
        output_text = self._post_chat_completions(
            instructions=SYSTEM_INSTRUCTIONS,
            user_input=json.dumps(compact, ensure_ascii=False),
            schema_name="brain_alpha_idea",
            schema=OUTPUT_SCHEMA,
            max_tokens=1400,
        )
        try:
            idea = AlphaIdea.model_validate_json(output_text)
        except (ValueError, ValidationError, TypeError) as exc:
            raise GroqAdapterError(
                "Groq returned a response that did not match the idea schema."
            ) from exc
        return _validate_candidate_against_context(idea, context, GroqAdapterError)

    def generate_ideas(self, context: SanitizedResearchContext, count: int = 5) -> list[AlphaIdea]:
        _check_context_has_catalog(context, GroqAdapterError)
        target = max(1, min(count, 10))
        validated: list[AlphaIdea] = []
        used_so_far = set(context.used_field_ids)

        # Sub-batch in small chunks (<=3 ideas/call) to stay well under Groq's free-tier TPM limit.
        while len(validated) < target:
            unused = [f for f in context.catalog_fields if f.field_id not in used_so_far]
            if not unused:
                break
            chunk_n = min(3, target - len(validated), len(unused))
            sub_ctx = context.model_copy(
                update={
                    "catalog_fields": unused,
                    "used_field_ids": sorted(used_so_far)[-50:],
                }
            )
            compact = _compact_context_dict(sub_ctx, max_fields=max(10, chunk_n * 5))
            prompt = (
                f"Generate {chunk_n} distinct, orthogonal alpha hypotheses in the 'ideas' array. "
                "Each idea MUST use different primary fields (no shared core field) "
                "and test a genuinely distinct economic mechanism."
            )
            try:
                output_text = self._post_chat_completions(
                    instructions=SYSTEM_INSTRUCTIONS + "\n\n" + prompt,
                    user_input=json.dumps(compact, ensure_ascii=False),
                    schema_name="brain_alpha_idea_batch",
                    schema=BATCH_OUTPUT_SCHEMA,
                    max_tokens=min(2400, 850 * chunk_n),
                )
            except GroqAdapterError:
                if validated:
                    break
                raise
            try:
                batch = IdeaBatch.model_validate_json(output_text)
            except (ValueError, ValidationError, TypeError) as exc:
                if validated:
                    break
                raise GroqAdapterError(
                    "Groq returned a batch response that did not match the idea schema."
                ) from exc
            added_in_chunk = 0
            for idea in batch.ideas:
                try:
                    checked = _validate_candidate_against_context(idea, sub_ctx, GroqAdapterError)
                    validated.append(checked)
                    used_so_far.update(checked.fields)
                    added_in_chunk += 1
                except GroqAdapterError:
                    continue
            if added_in_chunk == 0:
                break

        if not validated:
            raise GroqAdapterError("Groq batch returned no valid catalog-grounded ideas.")
        return validated[:target]

    def refine_idea(
        self,
        context: SanitizedResearchContext,
        idea: AlphaIdea,
        diagnosis_summary: str,
    ) -> AlphaIdea:
        _check_context_has_catalog(context, GroqAdapterError)
        payload = {
            "previous_idea": idea.model_dump(mode="json", by_alias=True),
            "diagnosis": diagnosis_summary,
            "context": _compact_context_dict(context, max_fields=12),
        }
        instructions = (
            SYSTEM_INSTRUCTIONS
            + "\n\nDIAGNOSTIC REFINEMENT MODE: Apply ONLY the single justified change requested "
            "in diagnosis. Do NOT change unrelated fields or do a parameter sweep."
        )
        output_text = self._post_chat_completions(
            instructions=instructions,
            user_input=json.dumps(payload, ensure_ascii=False),
            schema_name="brain_alpha_idea_refinement",
            schema=OUTPUT_SCHEMA,
            max_tokens=1400,
        )
        try:
            refined = AlphaIdea.model_validate_json(output_text)
        except (ValueError, ValidationError, TypeError) as exc:
            raise GroqAdapterError("Groq refinement did not match the idea schema.") from exc
        allowed_ids = {f.field_id for f in context.catalog_fields}
        if set(refined.fields) - allowed_ids:
            raise GroqAdapterError(
                "The model returned field IDs outside the supplied catalog slice."
            )
        allowed_operators = {op.name for op in context.operator_catalog}
        called = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", refined.expression))
        if called - allowed_operators:
            raise GroqAdapterError(
                "The model returned operator names outside the supplied catalog."
            )
        return refined


class DeepSeekAdapter:
    """DeepSeek Chat/Reasoner adapter with JSON object output & schema guidance."""

    def __init__(
        self,
        settings: DeepSeekSettings,
        *,
        session: requests.Session | None = None,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.sleep_fn = sleep_fn

    def _post_chat_completions(
        self,
        *,
        instructions: str,
        user_input: str,
        schema: dict[str, Any],
        max_tokens: int = 4096,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.settings.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        sys_content = (
            instructions
            + "\n\nRespond ONLY with valid JSON strictly matching this JSON schema:\n"
            + json.dumps(schema, ensure_ascii=False)
        )
        request_body: dict[str, Any] = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": user_input},
            ],
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        if "reasoner" not in self.settings.model.lower():
            request_body["temperature"] = 0.3

        response: requests.Response | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.post(
                    DEEPSEEK_CHAT_COMPLETIONS_URL,
                    headers=headers,
                    json=request_body,
                    timeout=self.timeout_seconds,
                )
            except requests.RequestException as exc:
                if attempt < self.max_retries:
                    self.sleep_fn(float(2**attempt))
                    continue
                raise DeepSeekAdapterError(
                    "DeepSeek request failed; check network and timeout settings."
                ) from exc

            if response.status_code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                retry_after = response.headers.get("Retry-After")
                try:
                    wait = (
                        max(1.0, min(float(retry_after), 60.0))
                        if retry_after
                        else float(2**attempt)
                    )
                except ValueError:
                    wait = float(2**attempt)
                self.sleep_fn(wait)
                continue
            break

        assert response is not None
        if not 200 <= response.status_code < 300:
            error_type, error_code = _safe_provider_error_code(response)
            details = ", ".join(
                f"{label}={value}"
                for label, value in (("type", error_type), ("code", error_code))
                if value
            )
            suffix = f" ({details})" if details else ""
            if response.status_code in (401, 403):
                guidance = "Check that DEEPSEEK_API_KEY is active and valid."
            elif response.status_code == 402:
                guidance = "DeepSeek reports insufficient balance; check account billing."
            elif response.status_code == 429:
                guidance = "DeepSeek rate limit reached; wait briefly and retry."
            elif response.status_code == 404:
                guidance = "Check that DEEPSEEK_MODEL is valid (e.g. deepseek-chat)."
            else:
                guidance = "Check the DeepSeek model name and request settings."
            raise DeepSeekAdapterError(
                f"DeepSeek request failed with HTTP {response.status_code}{suffix}. {guidance} "
                "Response text was omitted."
            )
        try:
            return _extract_chat_completion_text(response.json())
        except (ValueError, TypeError) as exc:
            raise DeepSeekAdapterError(
                "DeepSeek returned a response that did not match the idea schema."
            ) from exc

    def generate_idea(self, context: SanitizedResearchContext) -> AlphaIdea:
        _check_context_has_catalog(context, DeepSeekAdapterError)
        output_text = self._post_chat_completions(
            instructions=SYSTEM_INSTRUCTIONS,
            user_input=json.dumps(
                context.model_dump(mode="json", by_alias=True), ensure_ascii=False
            ),
            schema=OUTPUT_SCHEMA,
            max_tokens=2048,
        )
        try:
            idea = AlphaIdea.model_validate_json(output_text)
        except (ValueError, ValidationError, TypeError) as exc:
            raise DeepSeekAdapterError(
                "DeepSeek returned a response that did not match the idea schema."
            ) from exc
        return _validate_candidate_against_context(idea, context, DeepSeekAdapterError)

    def generate_ideas(self, context: SanitizedResearchContext, count: int = 5) -> list[AlphaIdea]:
        _check_context_has_catalog(context, DeepSeekAdapterError)
        target = max(1, min(count, 10))
        prompt = (
            f"Generate {target} distinct, orthogonal alpha hypotheses in the JSON 'ideas' array. "
            "Each idea MUST use different primary fields (no shared core field) "
            "and test a genuinely distinct economic mechanism."
        )
        output_text = self._post_chat_completions(
            instructions=SYSTEM_INSTRUCTIONS + "\n\n" + prompt,
            user_input=json.dumps(
                context.model_dump(mode="json", by_alias=True), ensure_ascii=False
            ),
            schema=BATCH_OUTPUT_SCHEMA,
            max_tokens=min(8192, 1000 * target),
        )
        try:
            batch = IdeaBatch.model_validate_json(output_text)
        except (ValueError, ValidationError, TypeError) as exc:
            raise DeepSeekAdapterError(
                "DeepSeek returned a batch response that did not match the idea schema."
            ) from exc
        validated: list[AlphaIdea] = []
        for idea in batch.ideas:
            try:
                validated.append(
                    _validate_candidate_against_context(idea, context, DeepSeekAdapterError)
                )
            except DeepSeekAdapterError:
                continue
        if not validated:
            raise DeepSeekAdapterError("DeepSeek batch returned no valid catalog-grounded ideas.")
        return validated

    def refine_idea(
        self,
        context: SanitizedResearchContext,
        idea: AlphaIdea,
        diagnosis_summary: str,
    ) -> AlphaIdea:
        _check_context_has_catalog(context, DeepSeekAdapterError)
        payload = {
            "previous_idea": idea.model_dump(mode="json", by_alias=True),
            "diagnosis": diagnosis_summary,
            "context": context.model_dump(mode="json", by_alias=True),
        }
        instructions = (
            SYSTEM_INSTRUCTIONS
            + "\n\nDIAGNOSTIC REFINEMENT MODE: Apply ONLY the single justified change requested "
            "in diagnosis. Do NOT change unrelated fields or do a parameter sweep."
        )
        output_text = self._post_chat_completions(
            instructions=instructions,
            user_input=json.dumps(payload, ensure_ascii=False),
            schema=OUTPUT_SCHEMA,
            max_tokens=2048,
        )
        try:
            refined = AlphaIdea.model_validate_json(output_text)
        except (ValueError, ValidationError, TypeError) as exc:
            raise DeepSeekAdapterError(
                "DeepSeek refinement did not match the idea schema."
            ) from exc
        allowed_ids = {f.field_id for f in context.catalog_fields}
        if set(refined.fields) - allowed_ids:
            raise DeepSeekAdapterError(
                "The model returned field IDs outside the supplied catalog slice."
            )
        allowed_operators = {op.name for op in context.operator_catalog}
        called = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", refined.expression))
        if called - allowed_operators:
            raise DeepSeekAdapterError(
                "The model returned operator names outside the supplied catalog."
            )
        return refined


def _compact_context_dict(
    context: SanitizedResearchContext, *, max_fields: int = 18
) -> dict[str, Any]:
    """Shrink context descriptions/counts to stay comfortably inside Groq TPM ceilings."""
    fields = [
        {
            "id": f.field_id,
            "cat": f.category,
            "sub": f.subcategory,
            "type": f.data_type,
            "cov": f.coverage,
            "desc": f.description[:70],
        }
        for f in context.catalog_fields[:max_fields]
    ]
    operators = [
        op.definition[:50] if op.definition else op.name for op in context.operator_catalog
    ]
    return {
        "theme": context.theme,
        "catalog_fields": fields,
        "operators": operators,
        "used_field_ids": context.used_field_ids[-30:],
        "journal_summaries": context.journal_summaries[-5:],
    }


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


def _extract_chat_completion_text(response_data: object) -> str:
    if not isinstance(response_data, dict):
        raise ValueError("Groq response must be an object")
    choices = response_data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("Groq response has no choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise ValueError("Groq choice must be an object")
    message = first.get("message")
    if not isinstance(message, dict):
        raise ValueError("Groq choice has no message")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Groq message has no text content")
    return content
