"""Typed decision enums, historical alias normalization, and completeness states."""

from __future__ import annotations

from enum import StrEnum


class Decision(StrEnum):
    """Authoritative trial evaluation decision."""

    PROMOTE = "PROMOTE"
    REFINE = "REFINE"
    STOP_CORR = "STOP_CORR"
    STOP_WEAK = "STOP_WEAK"
    STOP_ERROR = "STOP_ERROR"
    INCOMPLETE_DATA = "INCOMPLETE_DATA"
    REJECT = "REJECT"


class EvaluationCompleteness(StrEnum):
    """Whether an evaluation had all mandatory metrics or failed/timed out."""

    COMPLETE = "COMPLETE"
    INCOMPLETE_DATA = "INCOMPLETE_DATA"
    API_ERROR = "API_ERROR"


class InfrastructureStatus(StrEnum):
    """Operational infrastructure status separated from economic evaluation."""

    OK = "OK"
    API_ERROR = "API_ERROR"
    RATE_LIMIT = "RATE_LIMIT"
    TIMEOUT = "TIMEOUT"
    AUTHENTICATION_FAILURE = "AUTHENTICATION_FAILURE"
    MISSING_RESPONSE = "MISSING_RESPONSE"
    UNKNOWN_INFRA_ERROR = "UNKNOWN_INFRA_ERROR"


class EligibilityStatus(StrEnum):
    """Whether a trial is eligible for manual review/promotion."""

    ELIGIBLE = "ELIGIBLE"
    INELIGIBLE = "INELIGIBLE"


class ManualSubmissionStatus(StrEnum):
    """Manual-only submission tracking (automatic submission is prohibited)."""

    UNSUBMITTED = "UNSUBMITTED"
    MANUAL_REVIEW_READY = "MANUAL_REVIEW_READY"
    MANUALLY_SUBMITTED = "MANUALLY_SUBMITTED"


class CorrelationGateId(StrEnum):
    """Canonical typed correlation gate identifiers."""

    SELF_CORRELATION = "SELF_CORRELATION"
    PRODUCTION_CORRELATION = "PRODUCTION_CORRELATION"
    PRODUCTION_PLATFORM_CAP = "PRODUCTION_PLATFORM_CAP"
    POWER_POOL_CORRELATION = "POWER_POOL_CORRELATION"


class FailureCode(StrEnum):
    """Canonical failure taxonomy across evaluation, diagnostics, and simulation."""

    NONE = "NONE"
    LOW_SHARPE = "LOW_SHARPE"
    LOW_FITNESS = "LOW_FITNESS"
    HIGH_TURNOVER = "HIGH_TURNOVER"
    LOW_TURNOVER = "LOW_TURNOVER"
    LOW_MARGIN = "LOW_MARGIN"
    HIGH_SELF_CORRELATION = "HIGH_SELF_CORRELATION"
    HIGH_PRODUCTION_CORRELATION = "HIGH_PRODUCTION_CORRELATION"
    LOW_SUB_UNIVERSE_PERFORMANCE = "LOW_SUB_UNIVERSE_PERFORMANCE"
    YEARLY_CONCENTRATION = "YEARLY_CONCENTRATION"
    REGIME_INSTABILITY = "REGIME_INSTABILITY"
    DATA_QUALITY_FAILURE = "DATA_QUALITY_FAILURE"
    MISSING_REQUIRED_DATA = "MISSING_REQUIRED_DATA"
    INVALID_EXPRESSION = "INVALID_EXPRESSION"
    TYPE_MISMATCH = "TYPE_MISMATCH"
    UNIT_MISMATCH = "UNIT_MISMATCH"
    UNSUPPORTED_OPERATOR = "UNSUPPORTED_OPERATOR"
    INSUFFICIENT_SAMPLE = "INSUFFICIENT_SAMPLE"
    DUPLICATE_RESEARCH = "DUPLICATE_RESEARCH"
    API_ERROR = "API_ERROR"
    RATE_LIMIT = "RATE_LIMIT"
    TIMEOUT = "TIMEOUT"
    AUTHENTICATION_FAILURE = "AUTHENTICATION_FAILURE"
    UNKNOWN_FAILURE = "UNKNOWN_FAILURE"


_CORRELATION_GATE_ALIASES: dict[str, CorrelationGateId] = {
    "SELF_CORRELATION": CorrelationGateId.SELF_CORRELATION,
    "LIVE:SELF_CORRELATION": CorrelationGateId.SELF_CORRELATION,
    "PROD_CORRELATION": CorrelationGateId.PRODUCTION_CORRELATION,
    "LIVE:PROD_CORRELATION": CorrelationGateId.PRODUCTION_CORRELATION,
    "PRODUCTION_CORRELATION": CorrelationGateId.PRODUCTION_CORRELATION,
    "LIVE:PRODUCTION_CORRELATION": CorrelationGateId.PRODUCTION_CORRELATION,
    "PRODUCTION_PLATFORM_CAP": CorrelationGateId.PRODUCTION_PLATFORM_CAP,
    "POWER_POOL_CORRELATION": CorrelationGateId.POWER_POOL_CORRELATION,
    "LIVE:POWER_POOL_CORRELATION": CorrelationGateId.POWER_POOL_CORRELATION,
}


def normalize_correlation_gate_id(raw: str | None) -> CorrelationGateId | None:
    """Map raw/live correlation gate names to canonical CorrelationGateId."""
    if not raw:
        return None
    return _CORRELATION_GATE_ALIASES.get(raw.strip().upper())


def is_correlation_failure_code(raw: str | None) -> bool:
    """Return True if a gate/failure code represents any correlation gate breach."""
    if not raw:
        return False
    upper = raw.strip().upper()
    if normalize_correlation_gate_id(upper) is not None:
        return True
    return upper in {
        FailureCode.HIGH_SELF_CORRELATION.value,
        FailureCode.HIGH_PRODUCTION_CORRELATION.value,
    }


_GATE_TO_FAILURE_CODE: dict[str, FailureCode] = {
    "SHARPE": FailureCode.LOW_SHARPE,
    "LOW_SHARPE": FailureCode.LOW_SHARPE,
    "FITNESS": FailureCode.LOW_FITNESS,
    "LOW_FITNESS": FailureCode.LOW_FITNESS,
    "TURNOVER_CAP": FailureCode.HIGH_TURNOVER,
    "TURNOVER_FLOOR": FailureCode.LOW_TURNOVER,
    "MARGIN": FailureCode.LOW_MARGIN,
    "SELF_CORRELATION": FailureCode.HIGH_SELF_CORRELATION,
    "POWER_POOL_CORRELATION": FailureCode.HIGH_SELF_CORRELATION,
    "PRODUCTION_CORRELATION": FailureCode.HIGH_PRODUCTION_CORRELATION,
    "PRODUCTION_PLATFORM_CAP": FailureCode.HIGH_PRODUCTION_CORRELATION,
    "PROD_CORRELATION": FailureCode.HIGH_PRODUCTION_CORRELATION,
    "SUB_UNIVERSE_SHARPE": FailureCode.LOW_SUB_UNIVERSE_PERFORMANCE,
    "SUB_UNIVERSE_SHARPE_RATIO": FailureCode.LOW_SUB_UNIVERSE_PERFORMANCE,
    "LOW_SUB_UNIVERSE_SHARPE": FailureCode.LOW_SUB_UNIVERSE_PERFORMANCE,
    "SINGLE_YEAR_PNL_SHARE": FailureCode.YEARLY_CONCENTRATION,
    "RECENT_PERIOD_SHARPE": FailureCode.REGIME_INSTABILITY,
    "CONCENTRATED_WEIGHT": FailureCode.DATA_QUALITY_FAILURE,
    "IS_LADDER": FailureCode.REGIME_INSTABILITY,
}


def gate_code_to_failure_code(gate_code: str) -> str:
    """Map an evaluation gate code (or LIVE: prefixed check) to canonical FailureCode."""
    cleaned = gate_code.strip().upper()
    if cleaned.startswith("LIVE:"):
        cleaned = cleaned[5:]
    mapped = _GATE_TO_FAILURE_CODE.get(cleaned)
    if mapped is not None:
        return mapped.value
    if cleaned in FailureCode._value2member_map_:
        return cleaned
    return gate_code.strip().upper() or FailureCode.UNKNOWN_FAILURE.value


_DECISION_ALIASES: dict[str, Decision] = {
    "PROMOTE": Decision.PROMOTE,
    "PROMOTE_CANDIDATE": Decision.PROMOTE,
    "PASSING_CANDIDATE": Decision.PROMOTE,
    "VALIDATED": Decision.PROMOTE,
    "SUBMITTABLE_EXCELLENT": Decision.PROMOTE,
    "REFINE": Decision.REFINE,
    "REFINE_OR_STOP": Decision.REFINE,
    "NEEDS_REFINEMENT": Decision.REFINE,
    "ITERATE": Decision.REFINE,
    "STOP_CORR": Decision.STOP_CORR,
    "STOP_WEAK": Decision.STOP_WEAK,
    "STOP_ERROR": Decision.STOP_ERROR,
    "INCOMPLETE_DATA": Decision.INCOMPLETE_DATA,
    "INCOMPLETE": Decision.INCOMPLETE_DATA,
    "REJECT": Decision.REJECT,
    "REJECTED_GATES": Decision.REJECT,
    "KILL": Decision.REJECT,
}


def normalize_decision(raw: str | None) -> Decision:
    """Safely map current and historical decision strings to the typed Decision enum."""
    if not raw:
        return Decision.INCOMPLETE_DATA
    key = raw.strip().upper()
    if key in _DECISION_ALIASES:
        return _DECISION_ALIASES[key]
    if "PROMOTE" in key:
        return Decision.PROMOTE
    if "CORR" in key:
        return Decision.STOP_CORR
    if "ERROR" in key:
        return Decision.STOP_ERROR
    if "INCOMPLETE" in key:
        return Decision.INCOMPLETE_DATA
    if "REFINE" in key:
        return Decision.REFINE
    return Decision.REJECT


def is_promoted_decision(raw: str | None) -> bool:
    """Return True if a raw or normalized decision string represents promotion."""
    return normalize_decision(raw) == Decision.PROMOTE
