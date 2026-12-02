import pytest

from schema import ColumnInfo, DatabaseSchema, TableInfo
from validator import validate_sql


@pytest.fixture
def sample_schema() -> DatabaseSchema:
    return DatabaseSchema(
        tables={
            "Artist": TableInfo(
                name="Artist",
                columns=[
                    ColumnInfo("ArtistId", "INTEGER", is_primary_key=True),
                    ColumnInfo("Name", "NVARCHAR(120)"),
                ],
            ),
            "Album": TableInfo(
                name="Album",
                columns=[
                    ColumnInfo("AlbumId", "INTEGER", is_primary_key=True),
                    ColumnInfo("Title", "NVARCHAR(160)"),
                    ColumnInfo("ArtistId", "INTEGER", is_foreign_key=True, references="Artist.ArtistId"),
                ],
            ),
        }
    )


def test_valid_select_appends_limit(sample_schema):
    res = validate_sql("SELECT Name FROM Artist", sample_schema, row_limit=50)
    assert res.is_valid
    assert "LIMIT 50" in res.sql
    assert res.warnings


def test_semicolon_inside_string_literal_allowed(sample_schema):
    res = validate_sql("SELECT ';' AS example;", sample_schema)
    assert res.is_valid
    assert "LIMIT 100" in res.sql


def test_forbidden_keywords_inside_string_literal_allowed(sample_schema):
    res = validate_sql(
        "SELECT 'delete drop insert update' AS note FROM Artist;",
        sample_schema,
    )
    assert res.is_valid


def test_sql_comments_allowed_on_select(sample_schema):
    res = validate_sql("-- count artists\nSELECT COUNT(*) AS cnt FROM Artist;", sample_schema)
    assert res.is_valid


def test_select_aliases_and_ctes_allowed(sample_schema):
    sql = (
        "WITH TopArtists AS (SELECT ArtistId, Name FROM Artist) "
        "SELECT Name, COUNT(*) AS AlbumCount FROM TopArtists "
        "GROUP BY Name ORDER BY AlbumCount DESC LIMIT 5"
    )
    res = validate_sql(sql, sample_schema)
    assert res.is_valid


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "   ",
        "DROP TABLE Artist",
        "DELETE FROM Artist WHERE ArtistId = 1",
        "UPDATE Artist SET Name = 'x'",
        "INSERT INTO Artist (Name) VALUES ('x')",
        "ALTER TABLE Artist ADD COLUMN foo TEXT",
        "CREATE TABLE evil (id INT)",
        "PRAGMA table_info(Artist)",
        "ATTACH DATABASE ':memory:' AS mem",
        "VACUUM",
        "SELECT * FROM Artist; DROP TABLE Artist;",
        "SELECT 1; SELECT 2;",
    ],
)
def test_unsafe_or_multi_statement_rejected(sample_schema, bad_sql):
    res = validate_sql(bad_sql, sample_schema)
    assert not res.is_valid
    assert res.errors


def test_missing_table_and_column_rejected(sample_schema):
    res_tbl = validate_sql("SELECT * FROM MissingTable", sample_schema)
    assert not res_tbl.is_valid
    assert any("MissingTable" in e for e in res_tbl.errors)

    res_col = validate_sql("SELECT MissingCol FROM Artist", sample_schema)
    assert not res_col.is_valid
    assert any("MissingCol" in e for e in res_col.errors)


def test_rejects_column_that_exists_only_on_another_table(sample_schema):
    result = validate_sql("SELECT a.Name FROM Album AS a", sample_schema)
    assert not result.is_valid
    assert any("could not be resolved" in error.lower() for error in result.errors)


def test_alias_and_cte_column_references_are_valid(sample_schema):
    result = validate_sql(
        "WITH artist_names AS (SELECT a.Name AS artist_name FROM Artist a) "
        "SELECT n.artist_name FROM artist_names n",
        sample_schema,
    )
    assert result.is_valid, result.errors


def test_ambiguous_bare_column_on_join_is_rejected(sample_schema):
    # Both tables have ArtistId, so an unqualified reference is ambiguous.
    result = validate_sql("SELECT ArtistId FROM Artist JOIN Album ON Artist.ArtistId = Album.ArtistId", sample_schema)
    assert not result.is_valid
    assert any("ambiguous" in error.lower() for error in result.errors)
