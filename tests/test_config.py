import pytest

from config import Config, ConfigValidationError, resolve_provider, validate_config


def test_resolve_provider_auto_ignores_default_ollama_url(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    assert resolve_provider() == "openai"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert resolve_provider() == "openai"

    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
    assert resolve_provider() == "gemini"

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://gpu-box:11434/v1")
    assert resolve_provider() == "ollama"


def test_resolve_provider_auto_prefers_gemini_then_openai(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert resolve_provider() == "openai"
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
    assert resolve_provider() == "gemini"


def test_validate_config_rejects_mismatched_models(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    bad = Config(
        llm_provider="openai",
        generation_model="gemini-3.8-flash",
        embedding_model="text-embedding-3-small",
    )
    with pytest.raises(ConfigValidationError, match="Gemini model"):
        validate_config(bad)

    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
    bad2 = Config(
        llm_provider="gemini",
        generation_model="gpt-4o-mini",
        embedding_model="gemini-embedding-001",
    )
    with pytest.raises(ConfigValidationError, match="OpenAI model"):
        validate_config(bad2)


def test_validate_config_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = Config(
        llm_provider="openai",
        generation_model="gpt-4o-mini",
        embedding_model="text-embedding-3-small",
    )
    with pytest.raises(ConfigValidationError, match="OPENAI_API_KEY"):
        validate_config(cfg, require_credentials=True)


def test_validate_config_ollama_passes_without_cloud_keys():
    cfg = Config(
        llm_provider="ollama",
        generation_model="qwen2.5-coder:7b",
        embedding_model="local",
        ollama_base_url="http://localhost:11434/v1",
    )
    assert validate_config(cfg, require_credentials=True) == cfg


def test_validate_config_rejects_invalid_provider():
    cfg = Config(
        llm_provider="unknown",
        generation_model="m",
        embedding_model="e",
    )
    with pytest.raises(ConfigValidationError, match="Unsupported LLM_PROVIDER"):
        validate_config(cfg, require_credentials=False)
