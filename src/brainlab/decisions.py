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


class ManualSubmissionStatus(StrEnum):
    """Manual-only submission tracking (automatic submission is prohibited)."""

    UNSUBMITTED = "UNSUBMITTED"
    MANUAL_REVIEW_READY = "MANUAL_REVIEW_READY"
    MANUALLY_SUBMITTED = "MANUALLY_SUBMITTED"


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
