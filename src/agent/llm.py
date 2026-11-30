"""Configurable LLM provider factory (Gemini, Hugging Face, Anthropic, OpenAI, Ollama)."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage

from src.config import Settings, get_settings


def get_llm(settings: Settings | None = None, temperature: float = 0.0) -> BaseChatModel:
    """Instantiate the configured LangChain chat model from `.env` settings.

    Uses lazy imports per provider so unused provider SDKs do not add startup cost.
    Raises ValueError if the active provider's required API key is missing.
    """
    cfg = settings or get_settings()
    provider = cfg.llm_provider

    if provider == "gemini":
        if not cfg.google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY is missing in .env (required when LLM_PROVIDER=gemini)."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=cfg.llm_model,
            google_api_key=cfg.google_api_key,
            temperature=temperature,
        )

    if provider == "huggingface":
        if not cfg.huggingfacehub_api_token:
            raise ValueError(
                "HUGGINGFACEHUB_API_TOKEN is missing in .env "
                "(required when LLM_PROVIDER=huggingface)."
            )
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

        endpoint = HuggingFaceEndpoint(
            repo_id=cfg.llm_model,
            task="text-generation",
            huggingfacehub_api_token=cfg.huggingfacehub_api_token,
            max_new_tokens=1024,
            temperature=max(temperature, 0.01),  # HF TGI rejects exact 0.0 on some models
        )
        return ChatHuggingFace(llm=endpoint)

    if provider == "anthropic":
        if not cfg.anthropic_api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is missing in .env "
                "(required when LLM_PROVIDER=anthropic)."
            )
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=cfg.llm_model,
            anthropic_api_key=cfg.anthropic_api_key,
            temperature=temperature,
        )

    if provider == "openai":
        if not cfg.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing in .env (required when LLM_PROVIDER=openai)."
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model_name=cfg.llm_model,
            openai_api_key=cfg.openai_api_key,
            temperature=temperature,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=cfg.llm_model,
            base_url=cfg.ollama_base_url,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM provider: {provider!r}")


def extract_text(message: BaseMessage | Any) -> str:
    """Normalize `AIMessage.content` (string or list of content blocks) to plain text."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()
