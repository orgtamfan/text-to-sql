"""
Thin, shared wrapper around LLM providers (Ollama, Gemini, OpenAI) so
generator.py and retriever.py don't duplicate client setup / error handling.

Provider selection and model validation live in config.py (`CONFIG.llm_provider`,
`validate_config`).
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
from dataclasses import dataclass
from functools import lru_cache

from config import CONFIG, ConfigValidationError, validate_config

logger = logging.getLogger(__name__)
_LOCAL_EMBED_FALLBACKS: set[tuple[str, str]] = set()


class LLMNotConfiguredError(ConfigValidationError):
    pass


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@lru_cache(maxsize=4)
def _gemini_client(api_key: str):
    try:
        from google import genai
    except ImportError as e:
        raise LLMNotConfiguredError(
            "The 'google-genai' package is not installed. Run: pip install google-genai"
        ) from e
    return genai.Client(api_key=api_key)


@lru_cache(maxsize=4)
def _openai_client(base_url: str | None, api_key: str):
    try:
        from openai import OpenAI
    except ImportError as e:
        raise LLMNotConfiguredError(
            "The 'openai' package is not installed. Run: pip install openai"
        ) from e
    return OpenAI(base_url=base_url, api_key=api_key) if base_url else OpenAI(api_key=api_key)


def _active_provider() -> str:
    validate_config(CONFIG, require_credentials=True)
    return CONFIG.llm_provider.lower()


def chat_complete_detailed(
    system: str,
    user: str,
    model: str | None = None,
    temperature: float | None = None,
) -> LLMResponse:
    provider = _active_provider()
    target_model = model or CONFIG.generation_model
    temp = CONFIG.temperature if temperature is None else temperature

    if provider == "gemini":
        from google.genai import types

        api_key = os.getenv("GEMINI_API_KEY", "")
        try:
            resp = _gemini_client(api_key).models.generate_content(
                model=target_model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=temp,
                ),
            )
        except Exception as e:
            raise RuntimeError(
                f"Gemini generation failed for model '{target_model}': {e}"
            ) from e
        usage = getattr(resp, "usage_metadata", None)
        return LLMResponse(
            text=resp.text or "",
            provider=provider,
            model=target_model,
            prompt_tokens=getattr(usage, "prompt_token_count", None) if usage else None,
            completion_tokens=getattr(usage, "candidates_token_count", None) if usage else None,
            total_tokens=getattr(usage, "total_token_count", None) if usage else None,
        )

    if provider == "ollama":
        client = _openai_client(CONFIG.ollama_base_url, "ollama")
    else:
        client = _openai_client(None, os.getenv("OPENAI_API_KEY", ""))

    try:
        resp = client.chat.completions.create(
            model=target_model,
            temperature=temp,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
    except Exception as e:
        hint = (
            f" Ensure Ollama is running at {CONFIG.ollama_base_url} and '{target_model}' is pulled."
            if provider == "ollama"
            else f" Check your {provider.upper()} API key and model name '{target_model}'."
        )
        raise RuntimeError(f"{provider.capitalize()} generation failed: {e}.{hint}") from e

    usage = getattr(resp, "usage", None)
    return LLMResponse(
        text=resp.choices[0].message.content or "",
        provider=provider,
        model=target_model,
        prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
        completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
        total_tokens=getattr(usage, "total_tokens", None) if usage else None,
    )


def chat_complete(
    system: str,
    user: str,
    model: str | None = None,
    temperature: float | None = None,
) -> str:
    return chat_complete_detailed(system, user, model=model, temperature=temperature).text


def _local_embed(texts: list[str], dim: int = 256) -> list[list[float]]:
    """Deterministic local character-trigram hash embedding (no API needed)."""
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        s = f" {text.lower()} "
        for i in range(max(1, len(s) - 2)):
            ngram = s[i : i + 3]
            idx = int.from_bytes(hashlib.md5(ngram.encode("utf-8")).digest()[:4], "little") % dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def embed(texts: list[str], model: str | None = None) -> list[list[float]]:
    if not texts:
        return []
    target_model = model or CONFIG.embedding_model
    if target_model == "local":
        return _local_embed(texts)

    provider = _active_provider()
    fallback_key = (provider, target_model)
    if fallback_key in _LOCAL_EMBED_FALLBACKS:
        return _local_embed(texts)

    if provider == "gemini":
        try:
            api_key = os.getenv("GEMINI_API_KEY", "")
            vectors = []
            for start in range(0, len(texts), 100):
                resp = _gemini_client(api_key).models.embed_content(
                    model=target_model,
                    contents=texts[start : start + 100],
                )
                vectors.extend(e.values for e in resp.embeddings)
            return vectors
        except Exception as exc:
            _LOCAL_EMBED_FALLBACKS.add(fallback_key)
            logger.warning("Gemini embedding failed for model '%s'; falling back to local trigram embeddings: %s", target_model, exc)
            return _local_embed(texts)

    if provider == "ollama":
        try:
            vectors = []
            client = _openai_client(CONFIG.ollama_base_url, "ollama")
            for start in range(0, len(texts), 100):
                resp = client.embeddings.create(model=target_model, input=texts[start : start + 100])
                vectors.extend(d.embedding for d in resp.data)
            return vectors
        except Exception as exc:
            _LOCAL_EMBED_FALLBACKS.add(fallback_key)
            logger.warning("Ollama embedding failed for model '%s'; falling back to local trigram embeddings: %s", target_model, exc)
            return _local_embed(texts)

    try:
        vectors = []
        client = _openai_client(None, os.getenv("OPENAI_API_KEY", ""))
        for start in range(0, len(texts), 100):
            resp = client.embeddings.create(model=target_model, input=texts[start : start + 100])
            vectors.extend(d.embedding for d in resp.data)
        return vectors
    except Exception as exc:
        _LOCAL_EMBED_FALLBACKS.add(fallback_key)
        logger.warning("OpenAI embedding failed for model '%s'; falling back to local trigram embeddings: %s", target_model, exc)
        return _local_embed(texts)
