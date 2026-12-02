import retriever
from retriever import FewShotExample, FewShotStore, prune_schema_detailed
from schema import ColumnInfo, DatabaseSchema, TableInfo


def _music_schema() -> DatabaseSchema:
    return DatabaseSchema(
        tables={
            "Artist": TableInfo(
                name="Artist",
                columns=[
                    ColumnInfo("ArtistId", "INTEGER", is_primary_key=True),
                    ColumnInfo("Name", "TEXT"),
                ],
            ),
            "Album": TableInfo(
                name="Album",
                columns=[
                    ColumnInfo("AlbumId", "INTEGER", is_primary_key=True),
                    ColumnInfo("Title", "TEXT"),
                    ColumnInfo("ArtistId", "INTEGER", is_foreign_key=True, references="Artist.ArtistId"),
                ],
            ),
            "Track": TableInfo(
                name="Track",
                columns=[
                    ColumnInfo("TrackId", "INTEGER", is_primary_key=True),
                    ColumnInfo("Name", "TEXT"),
                    ColumnInfo("AlbumId", "INTEGER", is_foreign_key=True, references="Album.AlbumId"),
                ],
            ),
            "Playlist": TableInfo(
                name="Playlist",
                columns=[
                    ColumnInfo("PlaylistId", "INTEGER", is_primary_key=True),
                    ColumnInfo("Name", "TEXT"),
                ],
            ),
            "PlaylistTrack": TableInfo(
                name="PlaylistTrack",
                columns=[
                    ColumnInfo("PlaylistId", "INTEGER", is_foreign_key=True, references="Playlist.PlaylistId"),
                    ColumnInfo("TrackId", "INTEGER", is_foreign_key=True, references="Track.TrackId"),
                ],
            ),
            "Employee": TableInfo(
                name="Employee",
                columns=[
                    ColumnInfo("EmployeeId", "INTEGER", is_primary_key=True),
                    ColumnInfo("LastName", "TEXT"),
                ],
            ),
        }
    )


def test_prune_schema_adds_intermediate_bridge_table(monkeypatch):
    # LLM picks Artist and Track, omitting the Album bridge table.
    monkeypatch.setattr(retriever, "chat_complete", lambda sys, usr: "Artist, Track")
    res = prune_schema_detailed("List all tracks by AC/DC", _music_schema(), min_tables=2)
    assert not res.fallback_used
    assert set(res.schema.table_names()) == {"Artist", "Album", "Track"}
    assert res.added_bridge_tables == ["Album"]


def test_prune_schema_adds_junction_table(monkeypatch):
    # LLM picks Playlist and Track, omitting PlaylistTrack junction table.
    monkeypatch.setattr(retriever, "chat_complete", lambda sys, usr: "Playlist, Track")
    res = prune_schema_detailed("How many tracks in Grunge playlist?", _music_schema(), min_tables=2)
    assert not res.fallback_used
    assert set(res.schema.table_names()) == {"Playlist", "PlaylistTrack", "Track"}
    assert res.added_bridge_tables == ["PlaylistTrack"]


def test_prune_schema_falls_back_when_disconnected(monkeypatch):
    # Employee has no FK path to Artist -> falls back to full schema.
    monkeypatch.setattr(retriever, "chat_complete", lambda sys, usr: "Artist, Employee")
    schema = _music_schema()
    res = prune_schema_detailed("Unrelated tables", schema, min_tables=2)
    assert res.fallback_used
    assert set(res.schema.table_names()) == set(schema.table_names())


def test_prune_schema_falls_back_on_too_few_tables(monkeypatch):
    monkeypatch.setattr(retriever, "chat_complete", lambda sys, usr: "Artist")
    schema = _music_schema()
    res = prune_schema_detailed("How many artists?", schema, min_tables=2)
    assert res.fallback_used
    assert set(res.schema.table_names()) == set(schema.table_names())


def test_few_shot_store_top_k_with_local_embeddings(monkeypatch):
    monkeypatch.setattr(retriever, "embed", lambda texts: [[1.0, 0.0] if "artist" in t.lower() else [0.0, 1.0] for t in texts])
    store = FewShotStore(
        [
            FewShotExample("How many artists exist?", "SELECT COUNT(*) FROM Artist;"),
            FewShotExample("Total invoice revenue?", "SELECT SUM(Total) FROM Invoice;"),
        ]
    )
    top = store.top_k("Count all artists", k=1)
    assert len(top) == 1
    assert "Artist" in top[0].sql


def test_few_shot_retrieval_with_character_trigram_embeddings(monkeypatch):
    from llm_client import _local_embed

    monkeypatch.setattr(retriever, "embed", _local_embed)
    store = FewShotStore([
        FewShotExample("How many artists are there?", "SELECT COUNT(*) FROM Artist"),
        FewShotExample("What is the invoice revenue?", "SELECT SUM(Total) FROM Invoice"),
    ])
    assert store.top_k("How many artists are there?", k=1)[0].sql.endswith("Artist")


def test_embedding_failure_is_logged_and_fallback_stays_dimensionally_consistent(monkeypatch, caplog):
    import llm_client

    monkeypatch.setattr(llm_client, "_active_provider", lambda: "openai")
    monkeypatch.setattr(llm_client, "_openai_client", lambda *args: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(llm_client, "_LOCAL_EMBED_FALLBACKS", set())

    first = llm_client.embed(["artist name"], model="test-model")
    second = llm_client.embed(["album title"], model="test-model")

    assert len(first[0]) == len(second[0]) == 256
    assert "falling back to local trigram embeddings" in caplog.text
