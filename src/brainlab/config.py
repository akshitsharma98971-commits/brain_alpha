"""Local configuration loading; credentials are read only from environment/.env."""

from os import environ
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr


class Settings(BaseModel):
    email: str = Field(min_length=1)
    password: SecretStr
    base_url: str = "https://api.worldquantbrain.com"
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=5, ge=0, le=10)


class OpenAISettings(BaseModel):
    api_key: SecretStr
    model: str = Field(default="gpt-6.2-sol", min_length=1)
    reasoning_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"


def load_settings(env_file: Path | None = None) -> Settings:
    """Load BRAIN credentials from process env or a local .env file."""
    path = env_file or Path.cwd() / ".env"
    load_dotenv(path, override=False)
    email = environ.get("BRAIN_EMAIL", "")
    password = environ.get("BRAIN_PASSWORD", "")
    if not email or not password:
        raise ValueError(
            "BRAIN_EMAIL and BRAIN_PASSWORD must be set in the local .env file or environment."
        )
    return Settings(
        email=email,
        password=SecretStr(password),
        base_url=environ.get("BRAIN_BASE_URL", "https://api.worldquantbrain.com").rstrip("/"),
        timeout_seconds=float(environ.get("REQUEST_TIMEOUT_SECONDS", "30")),
        max_retries=int(environ.get("MAX_RETRIES", "5")),
    )


def load_openai_settings(env_file: Path | None = None) -> OpenAISettings:
    """Load an OpenAI API key from the process environment or local .env file."""
    path = env_file or Path.cwd() / ".env"
    load_dotenv(path, override=False)
    api_key = environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY must be set in the local .env file or environment.")
    return OpenAISettings(
        api_key=SecretStr(api_key),
        model=environ.get("OPENAI_MODEL", "gpt-6.2-sol").strip(),
        reasoning_effort=environ.get("OPENAI_REASONING_EFFORT", "medium"),
    )
