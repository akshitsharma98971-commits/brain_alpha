"""Local configuration loading; credentials are read only from environment/.env."""

from os import environ
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, Field, SecretStr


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
