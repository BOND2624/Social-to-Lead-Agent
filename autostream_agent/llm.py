from __future__ import annotations

import os
from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel


def get_provider() -> str:
    return (os.getenv("PROVIDER") or "gemini").strip().lower()


def build_openrouter_llm() -> BaseChatModel:
    """
    OpenRouter is OpenAI-compatible. We use ChatOpenAI with a custom base_url.
    """
    from langchain_openai import ChatOpenAI

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is required for OpenRouter.")

    model = os.getenv("OPENROUTER_MODEL") or "anthropic/claude-3-haiku"
    base_url = os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1"

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0.2,
    )


def build_llm() -> BaseChatModel:
    provider = get_provider()
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        # Default to the common public model name.
        model = os.getenv("GEMINI_MODEL") or "gemini-1.5-flash"
        return ChatGoogleGenerativeAI(model=model, temperature=0.2)

    if provider == "openrouter":
        return build_openrouter_llm()

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        model = os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        return ChatOpenAI(model=model, temperature=0.2)

    raise ValueError(
        f"Unsupported PROVIDER={provider!r}. Use 'gemini', 'openrouter', or 'openai'."
    )


def build_embeddings():
    provider = get_provider()
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        # Use the public embedding model name (no "models/" prefix).
        return GoogleGenerativeAIEmbeddings(model="text-embedding-004")

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings()

    raise ValueError(f"Unsupported PROVIDER={provider!r}. Use 'gemini' or 'openai'.")

