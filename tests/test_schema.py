import sqlite3

from schema import extract_schema


def test_extract_schema_with_foreign_keys_and_special_names(tmp_path):
    db_file = tmp_path / "special.sqlite"
    conn = sqlite3.connect(db_file)
    conn.execute('CREATE TABLE "Parent Users" (id INTEGER PRIMARY KEY, name TEXT);')
    conn.execute(
        'CREATE TABLE "Order""Items" ('
        "item_id INTEGER PRIMARY KEY, "
        'parent_id INTEGER REFERENCES "Parent Users"(id), '
        "qty INTEGER);"
    )
    conn.commit()
    conn.close()

    schema = extract_schema(str(db_file))
    assert set(schema.table_names()) == {"Parent Users", 'Order"Items'}

    child = schema.tables['Order"Items']
    fk_cols = [c for c in child.columns if c.is_foreign_key]
    assert len(fk_cols) == 1
    assert fk_cols[0].name == "parent_id"
    assert fk_cols[0].references == "Parent Users.id"

    prompt = schema.to_prompt_string()
    assert "REFERENCES Parent Users.id" in prompt

    pruned = schema.prune(["parent users"])
    assert pruned.table_names() == ["Parent Users"]
