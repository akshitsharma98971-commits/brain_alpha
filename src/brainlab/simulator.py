"""High-throughput BRAIN simulation runner (single, multi-sim batch, concurrent, and recovery)."""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from brainlab.decisions import FailureCode, InfrastructureStatus
from brainlab.ledger import DEFAULT_TRIAL_DB, LOCAL_TIMEZONE, BudgetExceeded, TrialLedger
from brainlab.llm import AlphaIdea

__all__ = [
    "BrainSimulator",
    "BudgetExceeded",
    "DEFAULT_TRIAL_DB",
    "LOCAL_TIMEZONE",
    "SimulationError",
    "SimulationTask",
    "StopRequested",
    "TrialLedger",
]


class SimulationError(RuntimeError):
    """A full simulation could not be started or completed."""


class StopRequested(SimulationError):
    """The project STOP file prevents starting another simulation."""


@dataclass(frozen=True)
class SimulationTask:
    idea: AlphaIdea
    hypothesis_id: str
    parent_trial_id: int | None = None
    iteration: int = 1
    dataset_category: str = ""
    family_id: str = ""
    candidate_index: int = 0


def classify_simulation_failure(
    exc: Exception | None = None,
    detail: str = "",
) -> tuple[str, str]:
    """Classify a simulation failure into (failure_category, infrastructure_status)."""
    low = (detail or "").lower()
    status_code: int | None = None
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        status_code = exc.response.status_code

    if status_code == 429 or "429" in low or "rate limit" in low or "too many requests" in low:
        return FailureCode.RATE_LIMIT.value, InfrastructureStatus.RATE_LIMIT.value
    if status_code in {401, 403} or "unauthorized" in low or "forbidden" in low:
        return (
            FailureCode.AUTHENTICATION_FAILURE.value,
            InfrastructureStatus.AUTHENTICATION_FAILURE.value,
        )
    if isinstance(exc, requests.Timeout) or "timed out" in low or "timeout" in low:
        return FailureCode.TIMEOUT.value, InfrastructureStatus.TIMEOUT.value
    if "incompatible unit" in low or "unit mismatch" in low:
        return FailureCode.UNIT_MISMATCH.value, InfrastructureStatus.OK.value
    if "vector" in low or "matrix" in low or "vec_" in low or "type mismatch" in low:
        return FailureCode.TYPE_MISMATCH.value, InfrastructureStatus.OK.value
    if "unsupported operator" in low or "unknown operator" in low:
        return FailureCode.UNSUPPORTED_OPERATOR.value, InfrastructureStatus.OK.value
    if status_code == 400 or "syntax" in low or "invalid expression" in low or "parse" in low:
        return FailureCode.INVALID_EXPRESSION.value, InfrastructureStatus.OK.value
    if isinstance(exc, requests.RequestException) or (
        status_code is not None and status_code >= 500
    ):
        return FailureCode.API_ERROR.value, InfrastructureStatus.API_ERROR.value
    if "missing" in low and "response" in low:
        return FailureCode.API_ERROR.value, InfrastructureStatus.MISSING_RESPONSE.value
    return FailureCode.API_ERROR.value, InfrastructureStatus.API_ERROR.value


def _build_simulation_payload(idea: AlphaIdea) -> dict[str, Any]:
    settings = idea.settings.model_dump(by_alias=True)
    settings.setdefault("visualization", False)
    settings.setdefault("testPeriod", "P0Y0M0D")
    settings.setdefault("maxTrade", "OFF")
    return {
        "type": "REGULAR",
        "regular": idea.expression,
        "settings": settings,
    }


def _safe_error_text(value: object) -> str:
    text = re.sub(r"https?://\S+", "[url]", str(value or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:300]


def _extract_api_error_detail(payload_or_response: object) -> str:
    """Extract safe diagnostic error details (e.g. FastExpr syntax/unit errors) without secrets."""
    payload: object = payload_or_response
    if isinstance(payload_or_response, requests.Response):
        try:
            payload = payload_or_response.json()
        except ValueError:
            return f"HTTP {payload_or_response.status_code}"
    elif (
        isinstance(payload_or_response, requests.HTTPError)
        and payload_or_response.response is not None
    ):
        resp = payload_or_response.response
        try:
            payload = resp.json()
        except ValueError:
            return f"HTTP {resp.status_code}"

    if isinstance(payload, dict):
        parts: list[str] = []
        for key in ("detail", "message", "error", "reason"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(_safe_error_text(val))
            elif isinstance(val, dict):
                nested = _extract_api_error_detail(val)
                if nested:
                    parts.append(nested)
        for key in ("errors", "non_field_errors", "regular", "settings"):
            val = payload.get(key)
            if isinstance(val, list) and val:
                parts.append(_safe_error_text("; ".join(str(x) for x in val[:3])))
            elif isinstance(val, dict) and val:
                parts.append(_safe_error_text(str(val)))
        if parts:
            return " | ".join(dict.fromkeys(parts))[:350]
    if isinstance(payload, list) and payload:
        return _safe_error_text("; ".join(str(x) for x in payload[:3]))
    return ""


class BrainSimulator:
    def __init__(
        self,
        client: Any,
        *,
        ledger: TrialLedger | None = None,
        stop_file: Path = Path("STOP"),
        sleep_fn=time.sleep,
        max_polls: int = 420,
        default_poll_interval: float = 1.5,
    ) -> None:
        self.client = client
        self.ledger = ledger or TrialLedger()
        self.stop_file = stop_file
        self.sleep = sleep_fn
        self.max_polls = max_polls
        self.default_poll_interval = default_poll_interval

    def _check_stop(self) -> None:
        if self.stop_file.exists():
            raise StopRequested("STOP file exists; no new simulation was started.")

    def simulate(
        self,
        idea: AlphaIdea,
        *,
        hypothesis_id: str,
        session_id: str,
        session_budget: int,
        daily_cap: int,
        hypothesis_cap: int = 3,
        parent_trial_id: int | None = None,
        iteration: int = 1,
        dataset_category: str = "",
        family_id: str = "",
        existing_trial_id: int | None = None,
    ) -> dict[str, Any]:
        """Run one full simulation; this method never calls any submit endpoint."""
        self._check_stop()
        request_body = _build_simulation_payload(idea)
        if existing_trial_id is not None:
            trial_id = existing_trial_id
            self.ledger.reuse_trial_for_fallback(
                trial_id,
                expression=idea.expression,
                settings=request_body["settings"],
            )
        else:
            trial_id = self.ledger.start_trial(
                session_id=session_id,
                hypothesis_id=hypothesis_id,
                session_budget=session_budget,
                daily_cap=daily_cap,
                hypothesis_cap=hypothesis_cap,
                parent_trial_id=parent_trial_id,
                iteration=iteration,
                expression=idea.expression,
                settings=request_body["settings"],
                region=idea.settings.region,
                delay=idea.settings.delay,
                universe=idea.settings.universe,
                dataset_category=dataset_category,
                family_id=family_id,
            )
        post_recorded = False
        try:
            response = self.client.request("POST", "/simulations", json=request_body)
            location = response.headers.get("Location")
            sim_id = _sim_id_from_location(location)
            body = response.json() if response.content else {}
            accepted = bool(location or _is_complete(body))
            self.ledger.record_http_attempt(trial_id, accepted=accepted, simulation_id=sim_id)
            post_recorded = True
            if sim_id:
                self.ledger.record_simulation_id(trial_id, sim_id)
            if _is_complete(body):
                result = body
            else:
                if not location:
                    raise SimulationError(
                        "BRAIN accepted the simulation without a completion link; "
                        "no simulation ID was guessed."
                    )
                result = self._poll(location, response.headers.get("Retry-After"))
            alpha_id = _find_alpha_id(result)
            status = "COMPLETED" if alpha_id else "COMPLETED_NO_ALPHA_ID"
            self.ledger.finish_trial(
                trial_id,
                status=status,
                alpha_id=alpha_id,
                result=result,
                simulation_id=sim_id,
            )
            return {
                "trial_id": trial_id,
                "simulation_id": sim_id,
                "alpha_id": alpha_id,
                "status": status,
                "result": result,
            }
        except Exception as exc:
            if not post_recorded:
                self.ledger.record_http_attempt(trial_id, accepted=False)
            detail = _extract_api_error_detail(exc) or _safe_error(exc)
            fail_cat, infra_st = classify_simulation_failure(exc, detail)
            self.ledger.finish_trial(
                trial_id,
                status="FAILED",
                alpha_id=None,
                result={"error_type": type(exc).__name__, "message": detail},
                error_detail=detail,
                failure_category=fail_cat,
                infrastructure_status=infra_st,
            )
            raise

    def simulate_batch(
        self,
        tasks: list[SimulationTask],
        *,
        session_id: str,
        session_budget: int,
        daily_cap: int,
        hypothesis_cap: int = 3,
        batch_size: int = 10,
        concurrency: int = 4,
        use_multi_sim: bool = True,
    ) -> list[dict[str, Any]]:
        """Run up to 400 simulations using multi-sim batching and concurrent workers."""
        if not tasks:
            return []
        effective_batch = max(1, min(batch_size, 10))
        effective_workers = max(1, min(concurrency, 10))
        chunks = [tasks[i : i + effective_batch] for i in range(0, len(tasks), effective_batch)]

        results_by_idx: dict[int, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
            future_map = {}
            for chunk in chunks:
                if use_multi_sim and len(chunk) > 1:
                    fut = pool.submit(
                        self._run_multi_sim_chunk,
                        chunk,
                        session_id=session_id,
                        session_budget=session_budget,
                        daily_cap=daily_cap,
                        hypothesis_cap=hypothesis_cap,
                    )
                    future_map[fut] = chunk
                else:
                    for task in chunk:
                        fut = pool.submit(
                            self._run_single_task_safe,
                            task,
                            session_id=session_id,
                            session_budget=session_budget,
                            daily_cap=daily_cap,
                            hypothesis_cap=hypothesis_cap,
                        )
                        future_map[fut] = [task]

            for fut in as_completed(future_map):
                outcome = fut.result()
                if isinstance(outcome, list):
                    for item in outcome:
                        results_by_idx[item["candidate_index"]] = item
                else:
                    results_by_idx[outcome["candidate_index"]] = outcome

        return [
            results_by_idx[task.candidate_index]
            for task in tasks
            if task.candidate_index in results_by_idx
        ]

    def _run_single_task_safe(
        self,
        task: SimulationTask,
        *,
        session_id: str,
        session_budget: int,
        daily_cap: int,
        hypothesis_cap: int,
        existing_trial_id: int | None = None,
    ) -> dict[str, Any]:
        try:
            sim = self.simulate(
                task.idea,
                hypothesis_id=task.hypothesis_id,
                session_id=session_id,
                session_budget=session_budget,
                daily_cap=daily_cap,
                hypothesis_cap=hypothesis_cap,
                parent_trial_id=task.parent_trial_id,
                iteration=task.iteration,
                dataset_category=task.dataset_category,
                family_id=task.family_id,
                existing_trial_id=existing_trial_id,
            )
            return {"candidate_index": task.candidate_index, "ok": True, **sim}
        except (StopRequested, BudgetExceeded) as exc:
            return {
                "candidate_index": task.candidate_index,
                "ok": False,
                "fatal_stop": type(exc).__name__,
                "error": str(exc),
                "status": "STOP_REQUESTED" if isinstance(exc, StopRequested) else "BUDGET_STOP",
            }
        except Exception as exc:
            detail = _extract_api_error_detail(exc) or _safe_error(exc)
            return {
                "candidate_index": task.candidate_index,
                "ok": False,
                "error": f"{type(exc).__name__}: {detail}",
                "error_detail": detail,
                "status": "SIMULATION_ERROR",
            }

    def _run_multi_sim_chunk(
        self,
        chunk: list[SimulationTask],
        *,
        session_id: str,
        session_budget: int,
        daily_cap: int,
        hypothesis_cap: int,
    ) -> list[dict[str, Any]]:
        try:
            self._check_stop()
        except StopRequested as exc:
            return [
                {
                    "candidate_index": t.candidate_index,
                    "ok": False,
                    "fatal_stop": "StopRequested",
                    "error": str(exc),
                    "status": "STOP_REQUESTED",
                }
                for t in chunk
            ]

        trial_ids: list[int] = []
        payloads: list[dict[str, Any]] = []
        accepted_tasks: list[SimulationTask] = []
        early_failures: list[dict[str, Any]] = []

        for task in chunk:
            payload = _build_simulation_payload(task.idea)
            try:
                tid = self.ledger.start_trial(
                    session_id=session_id,
                    hypothesis_id=task.hypothesis_id,
                    session_budget=session_budget,
                    daily_cap=daily_cap,
                    hypothesis_cap=hypothesis_cap,
                    parent_trial_id=task.parent_trial_id,
                    iteration=task.iteration,
                    expression=task.idea.expression,
                    settings=payload["settings"],
                    region=task.idea.settings.region,
                    delay=task.idea.settings.delay,
                    universe=task.idea.settings.universe,
                    dataset_category=task.dataset_category,
                    family_id=task.family_id,
                )
                trial_ids.append(tid)
                payloads.append(payload)
                accepted_tasks.append(task)
            except BudgetExceeded as exc:
                early_failures.append(
                    {
                        "candidate_index": task.candidate_index,
                        "ok": False,
                        "fatal_stop": "BudgetExceeded",
                        "error": str(exc),
                        "status": "BUDGET_STOP",
                    }
                )

        if not accepted_tasks:
            return early_failures

        try:
            response = self.client.request("POST", "/simulations", json=payloads)
        except requests.HTTPError as exc:
            # If the batch POST itself fails (e.g. 400 on one item or single-sim-only server),
            # reuse the existing logical trials on 400 without double-counting budget.
            batch_err = _extract_api_error_detail(exc) or _safe_error(exc)
            for tid in trial_ids:
                self.ledger.record_http_attempt(tid, accepted=False)
            if exc.response is not None and exc.response.status_code == 400:
                fallback_results = [
                    self._run_single_task_safe(
                        task,
                        session_id=session_id,
                        session_budget=session_budget,
                        daily_cap=daily_cap,
                        hypothesis_cap=hypothesis_cap,
                        existing_trial_id=tid,
                    )
                    for task, tid in zip(accepted_tasks, trial_ids, strict=True)
                ]
                return early_failures + fallback_results
            fail_cat, infra_st = classify_simulation_failure(exc, batch_err)
            for tid in trial_ids:
                self.ledger.finish_trial(
                    tid,
                    status="FAILED",
                    alpha_id=None,
                    result={"message": batch_err},
                    error_detail=batch_err,
                    failure_category=fail_cat,
                    infrastructure_status=infra_st,
                )
            return early_failures + [
                {
                    "candidate_index": task.candidate_index,
                    "ok": False,
                    "trial_id": tid,
                    "error": f"HTTPError: {batch_err}",
                    "error_detail": batch_err,
                    "status": "SIMULATION_ERROR",
                }
                for task, tid in zip(accepted_tasks, trial_ids, strict=True)
            ]
        except Exception as exc:
            detail = _safe_error(exc)
            fail_cat, infra_st = classify_simulation_failure(exc, detail)
            for tid in trial_ids:
                self.ledger.record_http_attempt(tid, accepted=False)
                self.ledger.finish_trial(
                    tid,
                    status="FAILED",
                    alpha_id=None,
                    result={"error_type": type(exc).__name__, "message": detail},
                    error_detail=detail,
                    failure_category=fail_cat,
                    infrastructure_status=infra_st,
                )
            return early_failures + [
                {
                    "candidate_index": task.candidate_index,
                    "ok": False,
                    "trial_id": tid,
                    "error": f"{type(exc).__name__}: {detail}",
                    "error_detail": detail,
                    "status": "SIMULATION_ERROR",
                }
                for task, tid in zip(accepted_tasks, trial_ids, strict=True)
            ]

        location = response.headers.get("Location")
        parent_sim_id = _sim_id_from_location(location)
        for tid in trial_ids:
            self.ledger.record_http_attempt(
                tid,
                accepted=bool(location or response.content),
                simulation_id=parent_sim_id,
            )
        if parent_sim_id:
            for tid in trial_ids:
                self.ledger.record_simulation_id(tid, parent_sim_id)
        body = response.json() if response.content else {}
        try:
            if _is_complete(body):
                parent_result = body
            else:
                if not location:
                    raise SimulationError("Multi-simulation accepted without a completion link.")
                parent_result = self._poll(location, response.headers.get("Retry-After"))
        except Exception as exc:
            detail = _extract_api_error_detail(exc) or _safe_error(exc)
            fail_cat, infra_st = classify_simulation_failure(exc, detail)
            for tid in trial_ids:
                self.ledger.finish_trial(
                    tid,
                    status="FAILED",
                    alpha_id=None,
                    result={"error_type": type(exc).__name__, "message": detail},
                    simulation_id=parent_sim_id,
                    error_detail=detail,
                    failure_category=fail_cat,
                    infrastructure_status=infra_st,
                )
            return early_failures + [
                {
                    "candidate_index": task.candidate_index,
                    "ok": False,
                    "trial_id": tid,
                    "error": f"{type(exc).__name__}: {detail}",
                    "error_detail": detail,
                    "status": "SIMULATION_ERROR",
                }
                for task, tid in zip(accepted_tasks, trial_ids, strict=True)
            ]

        children = parent_result.get("children") if isinstance(parent_result, dict) else None
        if not isinstance(children, list) or len(children) != len(accepted_tasks):
            # Unexpected multi-sim response shape: resolve available refs or record error.
            detail = (
                _extract_api_error_detail(parent_result)
                or "Unexpected multi-simulation children list"
            )
            outcomes: list[dict[str, Any]] = []
            for idx, (task, tid) in enumerate(zip(accepted_tasks, trial_ids, strict=True)):
                child_ref = (
                    children[idx] if isinstance(children, list) and idx < len(children) else None
                )
                outcomes.append(
                    self._resolve_child_result(task, tid, child_ref, fallback_detail=detail)
                )
            return early_failures + outcomes

        outcomes = []
        for task, tid, child_ref in zip(accepted_tasks, trial_ids, children, strict=True):
            outcomes.append(self._resolve_child_result(task, tid, child_ref))
        return early_failures + outcomes

    def _resolve_child_result(
        self,
        task: SimulationTask,
        trial_id: int,
        child_ref: object,
        *,
        fallback_detail: str = "",
    ) -> dict[str, Any]:
        if child_ref is None:
            detail = fallback_detail or "Missing child simulation reference"
            self.ledger.finish_trial(
                trial_id,
                status="FAILED",
                alpha_id=None,
                result={"message": detail},
                error_detail=detail,
            )
            return {
                "candidate_index": task.candidate_index,
                "ok": False,
                "trial_id": trial_id,
                "status": "SIMULATION_ERROR",
                "error": detail,
                "error_detail": detail,
            }
        try:
            if isinstance(child_ref, dict):
                child_id = str(child_ref.get("id") or "")
                child_body = child_ref
                if not _is_complete(child_body) and child_id:
                    child_body = self._poll(f"/simulations/{child_id}", None)
            else:
                child_str = str(child_ref)
                child_path = (
                    child_str
                    if child_str.startswith("/") or child_str.startswith("http")
                    else f"/simulations/{child_str}"
                )
                child_id = _sim_id_from_location(child_path)
                resp = self.client.request("GET", child_path)
                child_body = resp.json() if resp.content else {}
                if not _is_complete(child_body):
                    status_str = (
                        str(child_body.get("status", "")).lower()
                        if isinstance(child_body, dict)
                        else ""
                    )
                    if status_str in {"error", "failed", "failure"}:
                        err = (
                            _extract_api_error_detail(child_body)
                            or "BRAIN reported a simulation error."
                        )
                        raise SimulationError(err)
                    child_body = self._poll(child_path, resp.headers.get("Retry-After"))

            if isinstance(child_body, dict) and str(child_body.get("status", "")).lower() in {
                "error",
                "failed",
                "failure",
            }:
                err = _extract_api_error_detail(child_body) or "BRAIN reported a simulation error."
                raise SimulationError(err)

            alpha_id = _find_alpha_id(child_body)
            status = "COMPLETED" if alpha_id else "COMPLETED_NO_ALPHA_ID"
            self.ledger.finish_trial(
                trial_id,
                status=status,
                alpha_id=alpha_id,
                result=child_body if isinstance(child_body, dict) else {"raw": child_body},
                simulation_id=child_id or None,
            )
            return {
                "candidate_index": task.candidate_index,
                "ok": True,
                "trial_id": trial_id,
                "simulation_id": child_id or None,
                "alpha_id": alpha_id,
                "status": status,
                "result": child_body,
            }
        except Exception as exc:
            detail = _extract_api_error_detail(exc) or _safe_error(exc)
            self.ledger.finish_trial(
                trial_id,
                status="FAILED",
                alpha_id=None,
                result={"error_type": type(exc).__name__, "message": detail},
                error_detail=detail,
            )
            return {
                "candidate_index": task.candidate_index,
                "ok": False,
                "trial_id": trial_id,
                "error": f"{type(exc).__name__}: {detail}",
                "error_detail": detail,
                "status": "SIMULATION_ERROR",
            }

    def simulate_region_agnostic(
        self,
        idea: AlphaIdea,
        *,
        universe: str = "LARGE",
    ) -> dict[str, Any]:
        """Run a BRAIN REGION_AGNOSTIC multi-simulation across all supported regions."""
        self._check_stop()
        settings = idea.settings.model_dump(by_alias=True)
        settings["region"] = "ALL"
        settings["universe"] = universe
        settings.setdefault("visualization", False)
        settings.setdefault("testPeriod", "P0Y0M0D")
        settings.setdefault("maxTrade", "OFF")
        request_body = {
            "type": "REGION_AGNOSTIC",
            "region": "ALL",
            "universe": universe,
            "regular": idea.expression,
            "settings": settings,
        }
        response = self.client.request("POST", "/simulations", json=request_body)
        location = response.headers.get("Location")
        body = response.json() if response.content else {}
        if _is_complete(body):
            result = body
        else:
            if not location:
                raise SimulationError("REGION_AGNOSTIC simulation accepted without Location link.")
            result = self._poll(location, response.headers.get("Retry-After"))
        children = (
            result.get("ra_children", result.get("children", []))
            if isinstance(result, dict)
            else []
        )
        return {
            "simulation_id": _sim_id_from_location(location),
            "status": "COMPLETED",
            "children": children if isinstance(children, list) else [],
            "result": result,
        }

    def simulate_super_alpha(
        self,
        *,
        selection: str,
        combo: str = "1",
        region: str = "USA",
        universe: str = "TOP3000",
        neutralization: str = "SUBINDUSTRY",
        truncation: float = 0.02,
        decay: int = 3,
        session_id: str = "",
        session_budget: int = 400,
        daily_cap: int = 400,
    ) -> dict[str, Any]:
        """Simulate a BRAIN SUPER multi-alpha combination (no submit endpoint)."""
        self._check_stop()
        sid = session_id or self.ledger.new_session_id()
        settings = {
            "instrumentType": "EQUITY",
            "region": region,
            "delay": 1,
            "universe": universe,
            "language": "FASTEXPR",
            "neutralization": neutralization,
            "truncation": truncation,
            "decay": decay,
            "pasteurization": "ON",
            "unitHandling": "VERIFY",
            "nanHandling": "ON",
            "visualization": False,
            "testPeriod": "P0Y0M0D",
            "maxTrade": "OFF",
        }
        trial_id = self.ledger.start_trial(
            session_id=sid,
            hypothesis_id=f"super:{sid[:8]}",
            session_budget=session_budget,
            daily_cap=daily_cap,
            hypothesis_cap=10,
            expression=f"SUPER({selection} | {combo})",
            settings=settings,
            region=region,
            delay=1,
            universe=universe,
            dataset_category="SuperAlpha",
        )
        request_body = {
            "type": "SUPER",
            "selection": selection,
            "combo": combo,
            "settings": settings,
        }
        try:
            response = self.client.request("POST", "/simulations", json=request_body)
            location = response.headers.get("Location")
            sim_id = _sim_id_from_location(location)
            if sim_id:
                self.ledger.record_simulation_id(trial_id, sim_id)
            body = response.json() if response.content else {}
            if _is_complete(body):
                result = body
            else:
                if not location:
                    raise SimulationError("SUPER simulation accepted without Location link.")
                result = self._poll(location, response.headers.get("Retry-After"))
            alpha_id = _find_alpha_id(result)
            status = "COMPLETED" if alpha_id else "COMPLETED_NO_ALPHA_ID"
            self.ledger.finish_trial(
                trial_id,
                status=status,
                alpha_id=alpha_id,
                result=result,
                simulation_id=sim_id,
            )
            return {
                "trial_id": trial_id,
                "simulation_id": sim_id,
                "alpha_id": alpha_id,
                "status": status,
                "result": result,
            }
        except Exception as exc:
            detail = _extract_api_error_detail(exc) or _safe_error(exc)
            self.ledger.finish_trial(
                trial_id,
                status="FAILED",
                alpha_id=None,
                result={"error_type": type(exc).__name__, "message": detail},
                error_detail=detail,
            )
            raise

    def recover_pending(self) -> list[dict[str, Any]]:
        """Poll any previously interrupted IN_PROGRESS trials that recorded a simulation_id."""
        recovered: list[dict[str, Any]] = []
        for row in self.ledger.pending_trials():
            sim_id = row["simulation_id"]
            trial_id = int(row["trial_id"])
            try:
                result = self._poll(f"/simulations/{sim_id}", "0")
                alpha_id = _find_alpha_id(result)
                status = "COMPLETED" if alpha_id else "COMPLETED_NO_ALPHA_ID"
                self.ledger.finish_trial(
                    trial_id,
                    status=status,
                    alpha_id=alpha_id,
                    result=result,
                    simulation_id=sim_id,
                )
                recovered.append({"trial_id": trial_id, "alpha_id": alpha_id, "status": status})
            except Exception as exc:
                detail = _extract_api_error_detail(exc) or _safe_error(exc)
                self.ledger.finish_trial(
                    trial_id,
                    status="FAILED",
                    alpha_id=None,
                    result={"error_type": type(exc).__name__, "message": detail},
                    error_detail=detail,
                )
                recovered.append(
                    {"trial_id": trial_id, "alpha_id": None, "status": "FAILED", "error": detail}
                )
        return recovered

    def _poll(self, location: str, retry_after: str | None) -> dict[str, Any]:
        for _ in range(self.max_polls):
            self.sleep(_retry_after(retry_after, default=self.default_poll_interval))
            response = self.client.request("GET", location)
            body = response.json() if response.content else {}
            if response.status_code in (200, 201, 204) and _is_complete(body):
                return body
            status = str(body.get("status", "")).lower() if isinstance(body, dict) else ""
            if status in {"error", "failed", "failure"}:
                detail = _extract_api_error_detail(body)
                msg = (
                    f"BRAIN reported a simulation error: {detail}"
                    if detail
                    else "BRAIN reported a simulation error; response body omitted."
                )
                raise SimulationError(msg)
            if response.status_code not in (200, 201, 202, 204, 429):
                raise SimulationError(
                    f"Simulation polling failed with HTTP {response.status_code}; "
                    "response body omitted."
                )
            retry_after = response.headers.get("Retry-After")
        raise SimulationError("Simulation polling timed out; the in-flight job was not cancelled.")


def _sim_id_from_location(location: str | None) -> str | None:
    if not location:
        return None
    parts = [part for part in location.rstrip("/").split("/") if part]
    return parts[-1] if parts else None


def _retry_after(value: str | None, *, default: float) -> float:
    try:
        return max(0.0, min(float(value), 60.0)) if value else default
    except ValueError:
        return default


def _is_complete(payload: object) -> bool:
    if not isinstance(payload, dict):
        return False
    status = str(payload.get("status", "")).lower()
    if status in {"complete", "completed", "done", "success", "succeeded"}:
        return True
    return _find_alpha_id(payload) is not None


def _find_alpha_id(payload: object) -> str | None:
    if isinstance(payload, dict):
        for key in ("alpha", "alpha_id", "alphaId"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value
            if isinstance(value, dict):
                alpha_id = value.get("id")
                if alpha_id is not None:
                    return str(alpha_id)
        for key, value in payload.items():
            if key in {"id", "simulation_id", "simulationId"}:
                continue
            found = _find_alpha_id(value)
            if found:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _find_alpha_id(value)
            if found:
                return found
    return None


def _safe_error(error: Exception) -> str:
    if isinstance(error, requests.HTTPError) and error.response is not None:
        detail = _extract_api_error_detail(error.response)
        return (
            f"HTTP {error.response.status_code}: {detail}"
            if detail
            else f"HTTP {error.response.status_code}; response body omitted"
        )
    return str(error)[:500]
