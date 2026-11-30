"""Typed application settings loaded from `.env` and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# Resolve project root as the parent of `src/`
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Load `.env` from the repo root if present (never overrides already-set env vars)
load_dotenv(PROJECT_ROOT / ".env")

LLMProvider = Literal["gemini", "anthropic", "openai", "ollama", "huggingface"]
SUPPORTED_PROVIDERS: tuple[str, ...] = (
    "gemini",
    "anthropic",
    "openai",
    "ollama",
    "huggingface",
)

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "anthropic": "claude-sonnet-4-20250514",
    "openai": "gpt-4o-mini",
    "ollama": "llama3.1",
    "huggingface": "Qwen/Qwen2.5-72B-Instruct",
}


@dataclass(frozen=True)
class Settings:
    """Immutable configuration object for the Cricket Stats Agent."""

    llm_provider: LLMProvider
    llm_model: str
    google_api_key: str | None
    anthropic_api_key: str | None
    openai_api_key: str | None
    huggingfacehub_api_token: str | None
    ollama_base_url: str
    database_path: Path
    cricsheet_ipl_url: str
    cricsheet_people_url: str
    raw_data_dir: Path


def get_settings() -> Settings:
    """Read environment variables into a validated `Settings` instance."""
    provider_raw = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider_raw not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM_PROVIDER={provider_raw!r}. "
            f"Choose one of: {', '.join(SUPPORTED_PROVIDERS)}"
        )

    db_env = os.getenv("DATABASE_PATH", "data/cricket.db").strip()
    db_path = Path(db_env)
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path

    model_env = os.getenv("LLM_MODEL", "").strip()
    llm_model = model_env or DEFAULT_MODELS[provider_raw]

    return Settings(
        llm_provider=provider_raw,  # type: ignore[arg-type]
        llm_model=llm_model,
        google_api_key=os.getenv("GOOGLE_API_KEY") or None,
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN") or None,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
        database_path=db_path,
        cricsheet_ipl_url=os.getenv(
            "CRICSHEET_IPL_URL", "https://cricsheet.org/downloads/ipl_json.zip"
        ).strip(),
        cricsheet_people_url=os.getenv(
            "CRICSHEET_PEOPLE_URL", "https://cricsheet.org/register/people.csv"
        ).strip(),
        raw_data_dir=PROJECT_ROOT / "data" / "raw",
    )
