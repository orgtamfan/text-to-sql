import sqlite3

import pytest

from executor import execute_sql


@pytest.fixture
def temp_db(tmp_path) -> str:
    db_file = tmp_path / "test.sqlite"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE Items (Id INTEGER PRIMARY KEY, Name TEXT);")
    conn.execute("INSERT INTO Items (Id, Name) VALUES (1, 'alpha'), (2, 'beta');")
    conn.commit()
    conn.close()
    return str(db_file)


def test_execute_valid_select(temp_db):
    res = execute_sql("SELECT Name FROM Items ORDER BY Id", temp_db, timeout_seconds=5)
    assert res.success
    assert res.columns == ["Name"]
    assert res.rows == [("alpha",), ("beta",)]


def test_execute_read_only_blocks_writes(temp_db):
    res = execute_sql("DELETE FROM Items WHERE Id = 1", temp_db, timeout_seconds=5)
    assert not res.success
    assert res.error is not None
    assert "readonly" in res.error.lower()


def test_execute_surfaces_sqlite_error(temp_db):
    res = execute_sql("SELECT Nope FROM Items", temp_db, timeout_seconds=5)
    assert not res.success
    assert res.error is not None
    assert "no such column" in res.error.lower()


def test_execute_decodes_invalid_utf8_text_with_replacement(temp_db):
    conn = sqlite3.connect(temp_db)
    conn.execute("INSERT INTO Items (Id, Name) VALUES (3, CAST(? AS TEXT))", (b"bad\xfftext",))
    conn.commit()
    conn.close()

    res = execute_sql("SELECT Name FROM Items WHERE Id = 3", temp_db, timeout_seconds=5)
    assert res.success
    assert res.rows == [("bad\ufffdtext",)]


def test_execute_timeout_aborts_long_query(temp_db):
    heavy = (
        "WITH RECURSIVE cnt(x) AS ("
        "SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 100000000"
        ") SELECT COUNT(*) FROM cnt"
    )
    res = execute_sql(heavy, temp_db, timeout_seconds=0.05)
    assert not res.success
    assert res.error is not None
    assert "timeout" in res.error.lower()
    assert res.elapsed_seconds < 2.0
