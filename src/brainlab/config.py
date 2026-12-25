"""Local configuration loading; credentials are read only from environment/.env."""

import hashlib
import json
from os import environ
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr


class Settings(BaseModel):
    email: str = Field(min_length=1)
    password: SecretStr
    base_url: str = "https://api.worldquantbrain.com"
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=5, ge=0, le=10)
    request_interval_seconds: float = Field(default=0.25, ge=0.0, le=10.0)
    non_interactive: bool = False
    session_cookies_b64_or_json: SecretStr | None = None


class OpenAISettings(BaseModel):
    api_key: SecretStr
    model: str = Field(default="gpt-6.2-sol", min_length=1)
    reasoning_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"


class GeminiSettings(BaseModel):
    api_key: SecretStr
    model: str = Field(default="gemini-3.5-flash", min_length=1)


class GroqSettings(BaseModel):
    api_key: SecretStr
    model: str = Field(default="openai/gpt-oss-120b", min_length=1)


class DeepSeekSettings(BaseModel):
    api_key: SecretStr
    model: str = Field(default="deepseek-chat", min_length=1)


def _truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _read_env(env_file: Path | None) -> dict[str, str]:
    """Merge .env values with process environ without mutating os.environ."""
    path = env_file or Path.cwd() / ".env"
    file_vals = {k: str(v) for k, v in dotenv_values(path).items() if v is not None}
    return {**file_vals, **environ}


def load_settings(env_file: Path | None = None) -> Settings:
    """Load BRAIN credentials from process env or a local .env file."""
    env = _read_env(env_file)
    email = env.get("BRAIN_EMAIL", "")
    password = env.get("BRAIN_PASSWORD", "")
    cookie_env = env.get("BRAIN_SESSION_COOKIES", "").strip()
    if not (email and password) and not cookie_env:
        raise ValueError(
            "BRAIN_EMAIL and BRAIN_PASSWORD (or BRAIN_SESSION_COOKIES) must be set "
            "in the local .env file or environment."
        )
    return Settings(
        email=email or "cookie-session",
        password=SecretStr(password or "cookie-session"),
        base_url=env.get("BRAIN_BASE_URL", "https://api.worldquantbrain.com").rstrip("/"),
        timeout_seconds=float(env.get("REQUEST_TIMEOUT_SECONDS", "30")),
        max_retries=int(env.get("MAX_RETRIES", "5")),
        request_interval_seconds=float(env.get("REQUEST_INTERVAL_SECONDS", "0.25")),
        non_interactive=_truthy(env.get("BRAIN_NON_INTERACTIVE", "")) or _truthy(env.get("CI", "")),
        session_cookies_b64_or_json=SecretStr(cookie_env) if cookie_env else None,
    )


def load_openai_settings(env_file: Path | None = None) -> OpenAISettings:
    """Load an OpenAI API key from the process environment or local .env file."""
    env = _read_env(env_file)
    api_key = env.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY must be set in the local .env file or environment.")
    return OpenAISettings(
        api_key=SecretStr(api_key),
        model=env.get("OPENAI_MODEL", "gpt-6.2-sol").strip(),
        reasoning_effort=env.get("OPENAI_REASONING_EFFORT", "medium"),
    )


def load_gemini_settings(env_file: Path | None = None) -> GeminiSettings:
    """Load a Gemini API key from process env or a local .env file."""
    env = _read_env(env_file)
    api_key = env.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY must be set in the local .env file or environment.")
    return GeminiSettings(
        api_key=SecretStr(api_key),
        model=env.get("GEMINI_MODEL", "gemini-3.5-flash").strip(),
    )


def load_groq_settings(env_file: Path | None = None) -> GroqSettings:
    """Load a Groq API key (GROQ_API_KEY or GRAQ_API_KEY) from env or .env."""
    env = _read_env(env_file)
    api_key = (env.get("GROQ_API_KEY") or env.get("GRAQ_API_KEY") or "").strip()
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY (or GRAQ_API_KEY) must be set in the local .env file or environment."
        )
    model = (env.get("GROQ_MODEL") or env.get("GRAQ_MODEL") or "openai/gpt-oss-120b").strip()
    return GroqSettings(
        api_key=SecretStr(api_key),
        model=model,
    )


def load_deepseek_settings(env_file: Path | None = None) -> DeepSeekSettings:
    """Load a DeepSeek API key from env or .env."""
    env = _read_env(env_file)
    api_key = env.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY must be set in the local .env file or environment.")
    return DeepSeekSettings(
        api_key=SecretStr(api_key),
        model=env.get("DEEPSEEK_MODEL", "deepseek-chat").strip(),
    )


ProviderName = Literal["openai", "gemini", "groq", "deepseek"]


def load_llm_provider(env_file: Path | None = None) -> ProviderName:
    """Select a provider explicitly or infer from configured API keys."""
    env = _read_env(env_file)
    configured = env.get("LLM_PROVIDER", "").strip().lower()
    if configured == "graq":
        configured = "groq"
    if configured in {"openai", "gemini", "groq", "deepseek"}:
        return configured  # type: ignore[return-value]
    if configured:
        raise ValueError("LLM_PROVIDER must be 'deepseek', 'groq', 'gemini', or 'openai'.")
    if env.get("DEEPSEEK_API_KEY", "").strip():
        return "deepseek"
    if (env.get("GROQ_API_KEY") or env.get("GRAQ_API_KEY") or "").strip():
        return "groq"
    if env.get("GEMINI_API_KEY", "").strip():
        return "gemini"
    return "openai"


def load_checker_provider(env_file: Path | None = None) -> ProviderName:
    """Select the independent Checker AI provider (prefers a second configured API)."""
    env = _read_env(env_file)
    configured = env.get("CHECKER_LLM_PROVIDER", "").strip().lower()
    if configured == "graq":
        configured = "groq"
    if configured in {"openai", "gemini", "groq", "deepseek"}:
        return configured  # type: ignore[return-value]
    if configured:
        raise ValueError("CHECKER_LLM_PROVIDER must be 'deepseek', 'groq', 'gemini', or 'openai'.")

    primary = load_llm_provider(env_file)
    has_deepseek = bool(env.get("DEEPSEEK_API_KEY", "").strip())
    has_groq = bool((env.get("GROQ_API_KEY") or env.get("GRAQ_API_KEY") or "").strip())
    has_gemini = bool(env.get("GEMINI_API_KEY", "").strip())
    has_openai = bool(env.get("OPENAI_API_KEY", "").strip())

    if primary != "deepseek" and has_deepseek:
        return "deepseek"
    if primary != "gemini" and has_gemini:
        return "gemini"
    if primary != "openai" and has_openai:
        return "openai"
    if primary != "groq" and has_groq:
        return "groq"
    return primary


def load_checker_model(provider: ProviderName, env_file: Path | None = None) -> str | None:
    """Return an explicit CHECKER_MODEL or an independent second model when sharing a provider."""
    env = _read_env(env_file)
    explicit = env.get("CHECKER_MODEL", "").strip()
    if explicit:
        return explicit
    primary = load_llm_provider(env_file)
    if provider == primary:
        if provider == "deepseek":
            gen_model = load_deepseek_settings(env_file).model
            return "deepseek-chat" if gen_model != "deepseek-chat" else "deepseek-reasoner"
        if provider == "groq":
            gen_model = load_groq_settings(env_file).model
            return (
                "openai/gpt-oss-120b"
                if gen_model != "openai/gpt-oss-120b"
                else "llama-3.3-70b-versatile"
            )
    return None


def load_checker_api_key(env_file: Path | None = None) -> SecretStr | None:
    """Optional dedicated CHECKER_API_KEY override for the Checker AI."""
    env = _read_env(env_file)
    raw = env.get("CHECKER_API_KEY", "").strip()
    return SecretStr(raw) if raw else None


class CatalogConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    min_field_coverage: float = Field(default=0.70, ge=0.0, le=1.0)


class AuditConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    production_correlation_limit: float = Field(default=0.65, gt=0.0, le=1.0)


class PowerPoolConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    max_operators: int = Field(default=8, ge=1)
    max_fields: int = Field(default=3, ge=1)
    sharpe_min: float = Field(default=1.0, gt=0.0)
    self_correlation_max: float = Field(default=0.50, gt=0.0, le=1.0)
    quota_weeks_1_2_per_day: int = Field(default=4, ge=1)
    quota_weeks_3_4_per_day: int = Field(default=2, ge=1)
    quota_weeks_5_6_per_day: int = Field(default=1, ge=1)
    quota_after_week_6_per_day: int = Field(default=1, ge=1)
    quota_after_week_6_per_month: int = Field(default=10, ge=1)


class CategoryGatesConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    sharpe_min: float = Field(default=1.58, gt=0.0)
    fitness_min: float = Field(default=1.0, gt=0.0)
    self_correlation_max: float = Field(default=0.60, gt=0.0, le=1.0)
    production_correlation_max: float = Field(default=0.60, gt=0.0, le=1.0)
    platform_production_correlation_cap: float = Field(default=0.60, gt=0.0, le=1.0)


class GlobalGatesConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    turnover_target_max: float = Field(default=0.25, gt=0.0, le=1.0)
    turnover_hard_cap: float = Field(default=0.30, gt=0.0, le=1.0)
    turnover_min: float = Field(default=0.01, ge=0.0, le=1.0)
    decay_max: int = Field(default=5, ge=0)
    themed_decay_max: int = Field(default=10, ge=0)
    margin_min_bps: float = Field(default=5.0, ge=0.0)
    margin_green_bps: float = Field(default=8.0, ge=0.0)
    sub_universe_sharpe_ratio_min: float = Field(default=0.70, ge=0.0, le=1.0)
    max_operators: int = Field(default=8, ge=1)
    max_fields: int = Field(default=4, ge=1)
    preferred_fields: int = Field(default=3, ge=1)
    max_nesting: int = Field(default=5, ge=1)
    max_single_year_pnl_share: float = Field(default=0.40, gt=0.0, le=1.0)
    truncation_min: float = Field(default=0.01, ge=0.0, le=1.0)
    truncation_default: float = Field(default=0.02, ge=0.0, le=1.0)
    truncation_max: float = Field(default=0.05, ge=0.0, le=1.0)
    max_test_period_years: int = Field(default=6, ge=1)


class RobustnessConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    transfer_sharpe_min: float = Field(default=1.0, ge=0.0)
    plateau_deviation_max: float = Field(default=0.15, ge=0.0, le=1.0)
    is_half_sharpe_min: float = Field(default=1.2, ge=0.0)
    recent_period_months: int = Field(default=24, ge=1)
    max_side_pnl_share: float = Field(default=0.70, gt=0.0, le=1.0)
    adv20_lowest_decile: float = Field(default=0.10, gt=0.0, le=1.0)
    max_lowest_decile_book_share: float = Field(default=0.40, gt=0.0, le=1.0)
    multiple_testing_trial_count: int = Field(default=10, ge=1)
    multiple_testing_sharpe_premium: float = Field(default=0.15, ge=0.0)


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    sims_per_alpha_benchmark: int = Field(default=60, ge=1)
    session_budget: int = Field(default=60, ge=1)
    daily_simulation_cap: int = Field(default=400, ge=1)
    max_simulations_per_hypothesis: int = Field(default=6, ge=1)
    max_concurrent_simulations: int = Field(default=8, ge=1)
    max_batch_size: int = Field(default=10, ge=1, le=10)
    max_ideas_per_theme: int = Field(default=3, ge=1)
    max_finalists: int = Field(default=3, ge=1)
    consecutive_kills_before_theme_switch: int = Field(default=4, ge=1)
    powerpool: PowerPoolConfig = Field(default_factory=PowerPoolConfig)
    atom: CategoryGatesConfig = Field(default_factory=CategoryGatesConfig)
    regular: CategoryGatesConfig = Field(default_factory=CategoryGatesConfig)
    global_gates: GlobalGatesConfig = Field(default_factory=GlobalGatesConfig, alias="global")
    robustness: RobustnessConfig = Field(default_factory=RobustnessConfig)


class ThresholdsConfig(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)
    catalog: CatalogConfig = Field(default_factory=CatalogConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)

    def to_thresholds_dict(self) -> dict[str, Any]:
        """Export validated config in the dict shape expected by validation.py."""
        return self.model_dump(by_alias=True)

    def config_hash(self) -> str:
        """Return deterministic SHA-256 hash of the effective configuration."""
        canonical = json.dumps(self.to_thresholds_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def load_validated_thresholds(
    path: Path = Path("config/thresholds.yaml"),
    *,
    prod_corr_max: float | None = None,
    daily_cap: int | None = None,
    session_budget: int | None = None,
    hypothesis_cap: int | None = None,
    turnover_cap: float | None = None,
    allow_budget_override: bool = False,
) -> tuple[ThresholdsConfig, str]:
    """Load config/thresholds.yaml into a validated Pydantic model.

    Explicitly documented stricter research preferences (e.g. lower prod_corr_max or lower
    turnover_cap) are permitted. Hard budgets cannot be silently increased unless
    allow_budget_override=True is explicitly requested.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = ThresholdsConfig.model_validate(raw)
    data = base.to_thresholds_dict()

    if prod_corr_max is not None:
        max_prod = base.search.regular.production_correlation_max
        if prod_corr_max > max_prod and not allow_budget_override:
            raise ValueError(
                f"prod_corr_max ({prod_corr_max}) cannot relax configured limit "
                f"({base.search.regular.production_correlation_max})"
            )
        data["search"]["regular"]["production_correlation_max"] = float(prod_corr_max)
        data["search"]["atom"]["production_correlation_max"] = float(prod_corr_max)

    if turnover_cap is not None:
        if turnover_cap > base.search.global_gates.turnover_hard_cap and not allow_budget_override:
            raise ValueError(
                f"turnover_cap ({turnover_cap}) cannot relax configured hard cap "
                f"({base.search.global_gates.turnover_hard_cap})"
            )
        data["search"]["global"]["turnover_hard_cap"] = float(turnover_cap)

    if daily_cap is not None:
        if daily_cap > base.search.daily_simulation_cap and not allow_budget_override:
            raise ValueError(
                f"daily_cap ({daily_cap}) cannot exceed configured daily_simulation_cap "
                f"({base.search.daily_simulation_cap}) without allow_budget_override=True"
            )
        data["search"]["daily_simulation_cap"] = int(daily_cap)

    if session_budget is not None:
        if session_budget > base.search.daily_simulation_cap and not allow_budget_override:
            raise ValueError(
                f"session_budget ({session_budget}) cannot exceed daily_simulation_cap "
                f"({base.search.daily_simulation_cap}) without allow_budget_override=True"
            )
        data["search"]["session_budget"] = int(session_budget)

    if hypothesis_cap is not None:
        if (
            hypothesis_cap > base.search.max_simulations_per_hypothesis
            and not allow_budget_override
        ):
            raise ValueError(
                f"hypothesis_cap ({hypothesis_cap}) cannot exceed configured "
                f"max_simulations_per_hypothesis ({base.search.max_simulations_per_hypothesis})"
            )
        data["search"]["max_simulations_per_hypothesis"] = int(hypothesis_cap)

    effective = ThresholdsConfig.model_validate(data)
    return effective, effective.config_hash()
