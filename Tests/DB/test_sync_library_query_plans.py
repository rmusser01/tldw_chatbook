"""Check the indexes in Studio, its source owners and the optional restored catalogs."""

from contextlib import closing
import sqlite3

from tldw_chatbook.DB import recovery_core_schema as catalogs
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB


def _plan(conn, sql, *params):
    assert (
        conn.execute("SELECT 1 FROM sqlite_master WHERE name='sqlite_stat1'").fetchone()
        is None
    )
    steps = conn.execute("EXPLAIN QUERY PLAN " + sql, params)
    return " ".join(step[3] for step in steps)


def test_studio_pages_and_source_append_use_workspace_indexes(tmp_path):
    with (
        closing(WorkspaceDB(tmp_path / "workspace.sqlite")) as db,
        db.connection() as conn,
    ):
        page = _plan(
            conn,
            """SELECT * FROM research_studio_artifacts
                           WHERE workspace_id=? AND artifact_json IS NOT NULL
                           ORDER BY updated_at DESC,id LIMIT ? OFFSET ?""",
            "research",
            25,
            0,
        )
        assert "idx_research_studio_workspace" in page
        assert "TEMP B-TREE" not in page
        removed = _plan(
            conn,
            "SELECT * FROM research_studio_artifacts WHERE workspace_id=?",
            "research",
        )
        assert "idx_research_studio_workspace" not in removed
        append = _plan(
            conn,
            """SELECT COALESCE(MAX(position),-1)+1 FROM research_source_positions
                               WHERE workspace_id=?""",
            "research",
        )
        assert "idx_research_source_positions" in append


def test_original_change_watermark_uses_media_identity():
    with closing(MediaDatabase(":memory:", client_id="reader")) as media:
        latest = _plan(
            media.get_connection(),
            "SELECT COALESCE(MAX(seq),0) FROM media_original_changes WHERE media_uuid=?",
            "a",
        )
        assert "media_original_changes_owner" in latest


def test_restored_optional_catalogs_support_directional_edges_and_prompt_filtering():
    # These optional tables first appear in DB/ as frozen recovery declarations.
    # Pin individual endpoint probes. A combined OR may pick either index for its client prefix.
    with closing(sqlite3.connect(":memory:")) as conn:
        for sql in sorted(catalogs._NOTE_GRAPH_SQL, reverse=True):
            conn.execute(sql)
        for sql in catalogs._PROMPT_COLLECTION_SCHEMA:
            conn.execute(sql)
        edges = "SELECT * FROM LocalNoteGraphLinks WHERE client_id=? AND deleted=0 AND "
        outgoing = _plan(conn, edges + "from_note_id=?", "a", "n")
        incoming = _plan(conn, edges + "to_note_id=?", "a", "n")
        assert "idx_local_note_graph_links_from" in outgoing
        assert "idx_local_note_graph_links_to" in incoming
        conn.create_function("PY_CASEFOLD", 1, str.casefold)
        filtered = _plan(
            conn,
            """SELECT COUNT(*) FROM LocalPromptCollections
                                   WHERE deleted=0 AND instr(PY_CASEFOLD(name),?)>0""",
            "a",
        )
        assert "idx_local_prompt_collections_deleted_name" in filtered


def test_studio_file_version_reads_use_the_ordered_primary_key(tmp_path):
    with (
        closing(WorkspaceDB(tmp_path / "workspace.sqlite")) as db,
        db.connection() as conn,
    ):
        plan = _plan(
            conn,
            "SELECT position,body FROM research_studio_file_bytes WHERE uid=? AND sha256=? ORDER BY position",
            "a",
            "b",
        )
        assert "TEMP B-TREE" not in plan
        assert "SEARCH research_studio_file_bytes" in plan
        assert "uid=? AND sha256=?" in plan
        identity = _plan(
            conn, "SELECT 1 FROM research_studio_file_ids WHERE uid=?", "a"
        )
        assert "SEARCH research_studio_file_ids" in identity and "uid=?" in identity
