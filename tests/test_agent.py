import sqlite3

import pytest

import agent as agent_module
from llm_client import LLMResponse
from logger import RunLogger
from retriever import FewShotExample, FewShotStore


@pytest.fixture
def sample_db(tmp_path) -> str:
    db_file = tmp_path / "mini.sqlite"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE Artist (ArtistId INTEGER PRIMARY KEY, Name TEXT);")
    conn.execute("INSERT INTO Artist (ArtistId, Name) VALUES (1, 'AC/DC'), (2, 'Accept');")
    conn.commit()
    conn.close()
    return str(db_file)


def test_agent_self_correction_recovers_from_validation_error(tmp_path, sample_db, monkeypatch):
    monkeypatch.setattr(agent_module, "validate_config", lambda cfg, require_credentials=True: cfg)

    calls = {"n": 0}

    def fake_gen(question, schema_prompt, few_shot_block=""):
        calls["n"] += 1
        return "SELECT BadCol FROM Artist", LLMResponse(
            text="SELECT BadCol FROM Artist", provider="ollama", model="mock", total_tokens=10
        )

    def fake_regen(question, schema_prompt, previous_sql, error_message, few_shot_block=""):
        calls["n"] += 1
        assert "BadCol" in error_message
        return "SELECT COUNT(*) AS Total FROM Artist", LLMResponse(
            text="SELECT COUNT(*) AS Total FROM Artist", provider="ollama", model="mock", total_tokens=12
        )

    monkeypatch.setattr(agent_module, "generate_sql_detailed", fake_gen)
    monkeypatch.setattr(agent_module, "regenerate_sql_with_error_detailed", fake_regen)

    log_file = tmp_path / "run.jsonl"
    logger = RunLogger(str(log_file))
    store = FewShotStore([FewShotExample("Count artists", "SELECT COUNT(*) FROM Artist;")])

    ag = agent_module.TextToSQLAgent(
        db_path=sample_db,
        few_shot_store=store,
        use_pruning=False,
        use_few_shot=False,
        max_retries=2,
        logger=logger,
    )
    res = ag.answer("How many artists?")
    assert res.success
    assert res.rows == [(2,)]
    assert len(res.attempts) == 2
    assert calls["n"] == 2

    events = logger.read_run(res.run_id)
    event_types = [e["event_type"] for e in events]
    assert event_types == ["setup", "generation", "validation", "generation", "validation", "execution", "final"]
    assert "api_key" not in log_file.read_text(encoding="utf-8").lower()


def test_agent_exhausts_retries_on_persistent_error(tmp_path, sample_db, monkeypatch):
    monkeypatch.setattr(agent_module, "validate_config", lambda cfg, require_credentials=True: cfg)
    monkeypatch.setattr(
        agent_module,
        "generate_sql_detailed",
        lambda q, s, f="": ("DROP TABLE Artist", LLMResponse(text="DROP TABLE Artist", provider="ollama", model="mock")),
    )
    monkeypatch.setattr(
        agent_module,
        "regenerate_sql_with_error_detailed",
        lambda q, s, p, e, f="": ("DROP TABLE Artist", LLMResponse(text="DROP TABLE Artist", provider="ollama", model="mock")),
    )

    logger = RunLogger(str(tmp_path / "run.jsonl"))
    ag = agent_module.TextToSQLAgent(
        db_path=sample_db,
        use_pruning=False,
        use_few_shot=False,
        max_retries=1,
        logger=logger,
    )
    res = ag.answer("Delete everything")
    assert not res.success
    assert len(res.attempts) == 2
    assert res.error is not None
