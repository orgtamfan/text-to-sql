"""
Thin, shared wrapper around the OpenAI client so generator.py and
retriever.py don't duplicate client setup / error handling.

Swappable by design (PRD open question: OpenAI vs. local Ollama) — every
other module only talks to the two functions below, never to `openai`
directly, so swapping in an Ollama-backed implementation later is a one-file
change.
"""
from __future__ import annotations

import os
from functools import lru_cache

from config import CONFIG


class LLMNotConfiguredError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _use_ollama() -> bool:
    return bool(os.getenv("OLLAMA_BASE_URL"))


@lru_cache(maxsize=1)
def _use_gemini() -> bool:
    return bool(os.getenv("GEMINI_API_KEY")) and not _use_ollama()


@lru_cache(maxsize=1)
def _gemini_client():
    try:
        from google import genai
    except ImportError as e:
        raise LLMNotConfiguredError(
            "The 'google-genai' package is not installed. Run: pip install google-genai"
        ) from e

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise LLMNotConfiguredError("GEMINI_API_KEY is not set.")
    return genai.Client(api_key=api_key)


@lru_cache(maxsize=1)
def _client():
    try:
        from openai import OpenAI
    except ImportError as e:
        raise LLMNotConfiguredError(
            "The 'openai' package is not installed. Run: pip install openai"
        ) from e

    if _use_ollama():
        return OpenAI(
            base_url=os.getenv("OLLAMA_BASE_URL"),
            api_key="ollama",
        )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise LLMNotConfiguredError(
            "OLLAMA_BASE_URL, OPENAI_API_KEY, or GEMINI_API_KEY is not set. Copy .env.example to .env and configure one."
        )
    return OpenAI(api_key=api_key)


def chat_complete(system: str, user: str, model: str | None = None, temperature: float | None = None) -> str:
    temp = CONFIG.temperature if temperature is None else temperature
    target_model = model or CONFIG.generation_model
    if _use_gemini():
        from google.genai import types
        resp = _gemini_client().models.generate_content(
            model=target_model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=temp,
            ),
        )
        return resp.text or ""

    if _use_ollama() and target_model.startswith(("gemini-", "gpt-")):
        target_model = "qwen2.5-coder:7b"

    resp = _client().chat.completions.create(
        model=target_model,
        temperature=temp,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content or ""


def _local_embed(texts: list[str], dim: int = 256) -> list[list[float]]:
    """Deterministic local character-trigram hash embedding (no API needed)."""
    import hashlib
    import math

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
    target_model = model or CONFIG.embedding_model
    if target_model == "local":
        return _local_embed(texts)

    if _use_gemini():
        resp = _gemini_client().models.embed_content(
            model=target_model,
            contents=texts,
        )
        return [e.values for e in resp.embeddings]

    if _use_ollama():
        return _local_embed(texts)

    resp = _client().embeddings.create(model=target_model, input=texts)
    return [d.embedding for d in resp.data]
