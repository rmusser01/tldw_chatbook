"""Focused database-contract tests for Library Media pagination."""

from __future__ import annotations

from contextlib import contextmanager
import sqlite3
import threading

import pytest

from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase

#: The exact columns ``library_summary=True`` projects (task-28008 added
#: ``has_analysis``; ``reviewed`` is not a media-DB fact and is decorated by
#: the screen, so it is deliberately absent here).
_SUMMARY_COLUMNS = {"id", "title", "type", "last_modified", "has_analysis"}


@pytest.fixture
def media_db(tmp_path):
    database_path = tmp_path / "media.db"
    database = MediaDatabase(db_path=database_path, client_id="pagination-test")
    yield database, database_path
    database.close_connection()


def _seed_media(database: MediaDatabase, count: int = 45) -> list[int]:
    media_ids = []
    for index in range(count):
        media_id, _uuid, _message = database.add_media_with_keywords(
            title="Same title",
            media_type=("article", "audio", "video")[index % 3],
            content=f"same searchable needle unique-{index:03}",
            ingestion_date="2026-08-16T12:00:00+00:00",
            keywords=[],
        )
        assert media_id is not None
        media_ids.append(media_id)

    connection = database.get_connection()
    connection.execute(
        "UPDATE Media SET last_modified = ?, version = version + 1",
        ("2026-08-16T12:00:00+00:00",),
    )
    connection.commit()
    return media_ids


def test_exact_offsets_return_20_20_5_summary_rows_and_stable_ids(media_db):
    database, _path = media_db
    media_ids = _seed_media(database)

    pages = [
        database.search_media_db(
            None,
            results_per_page=20,
            offset=offset,
            library_summary=True,
        )
        for offset in (0, 20, 40)
    ]

    assert [len(rows) for rows, _total in pages] == [20, 20, 5]
    assert [total for _rows, total in pages] == [45, 45, 45]
    rows = [row for page, _total in pages for row in page]
    assert [row["id"] for row in rows] == list(reversed(media_ids))
    assert all(set(row) == _SUMMARY_COLUMNS for row in rows)
    assert all(type(row["id"]) is int and row["id"] > 0 for row in rows)
    assert len({row["id"] for row in rows}) == 45


def test_summary_rows_carry_the_newest_versions_analysis_presence(media_db):
    """has_analysis follows the newest LIVE version, the rule the Reader uses."""
    database, _path = media_db
    analysed_id, _uuid, _message = database.add_media_with_keywords(
        title="Analysed", media_type="article", content="v1 body", keywords=[]
    )
    plain_id, _uuid, _message = database.add_media_with_keywords(
        title="Plain", media_type="article", content="only body", keywords=[]
    )
    cleared_id, _uuid, _message = database.add_media_with_keywords(
        title="Cleared", media_type="article", content="cleared body", keywords=[]
    )
    trashed_version_id, _uuid, _message = database.add_media_with_keywords(
        title="Trashed version", media_type="article", content="tv body", keywords=[]
    )
    versionless_id, _uuid, _message = database.add_media_with_keywords(
        title="Versionless", media_type="article", content="vl body", keywords=[]
    )
    assert None not in (
        analysed_id,
        plain_id,
        cleared_id,
        trashed_version_id,
        versionless_id,
    )
    # Newest version carries the analysis; the older one (created by the
    # ingest itself) does not.
    database.create_document_version(
        media_id=analysed_id, content="v2 body", analysis_content="Key findings."
    )
    # The reverse: an older version was analysed and the newest cleared it.
    database.create_document_version(
        media_id=cleared_id,
        content="cleared body v2",
        analysis_content="Stale findings.",
    )
    database.create_document_version(
        media_id=cleared_id, content="cleared body v3", analysis_content="   "
    )
    # The newest version is analysed but soft-deleted, so the Reader shows the
    # older LIVE version -- which has no analysis. The list must agree.
    soft_deleted = database.create_document_version(
        media_id=trashed_version_id,
        content="tv body v2",
        analysis_content="Retracted findings.",
    )
    assert database.soft_delete_document_version(soft_deleted["uuid"]) is True
    # No DocumentVersions rows at all (the ingest's own version removed).
    connection = database.get_connection()
    connection.execute(
        "DELETE FROM DocumentVersions WHERE media_id = ?", (versionless_id,)
    )
    connection.commit()
    assert (
        connection.execute(
            "SELECT COUNT(*) FROM DocumentVersions WHERE media_id = ?",
            (versionless_id,),
        ).fetchone()[0]
        == 0
    )

    rows, _total = database.search_media_db(
        None, results_per_page=20, offset=0, library_summary=True
    )

    presence = {row["id"]: row["has_analysis"] for row in rows}
    assert presence == {
        analysed_id: 1,
        plain_id: 0,
        cleared_id: 0,
        trashed_version_id: 0,
        versionless_id: 0,
    }


def test_summary_analysis_presence_uses_the_existing_document_versions_index(media_db):
    """No new index: the plan must ride (media_id, version_number).

    No DB module here runs ANALYZE, so ``sqlite_stat1`` is absent for every
    real user -- the plan is captured in that same state (CLAUDE.md gotcha 1).
    """
    database, _path = media_db
    media_id, _uuid, _message = database.add_media_with_keywords(
        title="Planned", media_type="article", content="body", keywords=[]
    )
    assert media_id is not None
    database.create_document_version(
        media_id=media_id, content="body", analysis_content="Findings."
    )
    statements: list[str] = []
    connection = database.get_connection()
    connection.set_trace_callback(statements.append)
    try:
        database.search_media_db(
            None, results_per_page=20, offset=0, library_summary=True
        )
    finally:
        connection.set_trace_callback(None)

    stat1_tables = connection.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE name = 'sqlite_stat1'"
    ).fetchone()[0]
    assert stat1_tables == 0
    page_selects = [sql for sql in statements if " LIMIT 20 OFFSET 0" in sql]
    assert len(page_selects) == 1
    plan = [
        str(row[3])
        for row in connection.execute("EXPLAIN QUERY PLAN " + page_selects[0])
    ]
    existing_indexes = {
        str(row[1])
        for row in connection.execute("PRAGMA index_list('DocumentVersions')")
    }
    document_version_steps = [step for step in plan if "DocumentVersions" in step]
    assert len(document_version_steps) == 2, plan  # the EXISTS and its MAX leg
    for step in document_version_steps:
        assert step.startswith("SEARCH"), plan
        assert "USING INDEX" in step or "USING COVERING INDEX" in step, plan
        assert "media_id=?" in step, plan
        assert any(name in step for name in existing_indexes), plan
    assert not any("SCAN DocumentVersions" in step for step in plan), plan
    assert not any("TEMP B-TREE" in step.upper() for step in plan), plan


def test_omitted_offset_keeps_legacy_page_coordinates_and_broad_rows(media_db):
    database, _path = media_db
    media_ids = _seed_media(database)

    rows, total = database.search_media_db(None, page=3, results_per_page=20)

    assert total == 45
    assert [row["id"] for row in rows] == list(reversed(media_ids))[40:]
    assert "uuid" in rows[0]


def test_filters_apply_before_count_and_offset(media_db):
    database, _path = media_db
    media_ids = _seed_media(database)
    expected = [media_id for index, media_id in enumerate(media_ids) if index % 3 == 0]

    rows, total = database.search_media_db(
        None,
        media_types=["article"],
        results_per_page=10,
        offset=10,
        library_summary=True,
    )

    assert total == 15
    assert [row["id"] for row in rows] == list(reversed(expected))[10:]


@pytest.mark.parametrize(
    ("sort_by", "expected_ids"),
    [
        ("date_desc", "descending"),
        ("date_asc", "ascending"),
        ("title_asc", "ascending"),
        ("title_desc", "descending"),
        ("last_modified_asc", "ascending"),
        ("last_modified_desc", "descending"),
        ("relevance", "descending"),
    ],
)
def test_supported_sorts_end_with_stable_id_tie_breaker(
    media_db, sort_by, expected_ids
):
    database, _path = media_db
    media_ids = _seed_media(database, 6)

    rows, total = database.search_media_db(
        "needle" if sort_by == "relevance" else None,
        sort_by=sort_by,
        results_per_page=20,
        offset=0,
        library_summary=True,
    )

    assert total == 6
    expected = media_ids if expected_ids == "ascending" else list(reversed(media_ids))
    assert [row["id"] for row in rows] == expected
    assert all(set(row) == _SUMMARY_COLUMNS for row in rows)


def test_offset_is_bound_directly_without_prefix_fetch(media_db):
    database, _path = media_db
    _seed_media(database)
    statements: list[str] = []
    connection = database.get_connection()
    connection.set_trace_callback(statements.append)
    try:
        rows, total = database.search_media_db(
            None,
            results_per_page=20,
            offset=40,
            library_summary=True,
        )
    finally:
        connection.set_trace_callback(None)

    assert total == 45
    assert len(rows) == 5
    page_selects = [sql for sql in statements if " LIMIT 20 OFFSET 40" in sql]
    assert len(page_selects) == 1
    for private_column in (
        "m.content",
        "m.url",
        "m.author",
        "m.transcription_model",
        "m.transcription_provenance_json",
        "m.content_hash",
        "m.client_id",
    ):
        assert private_column not in page_selects[0]
    assert not any("LIMIT 60 OFFSET 0" in sql for sql in statements)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"results_per_page": True},
        {"results_per_page": 0},
        {"results_per_page": 2**63},
        {"page": True},
        {"page": 0},
        {"page": 2**63, "results_per_page": 2},
        {"offset": True},
        {"offset": -1},
        {"offset": 2**63},
    ],
)
def test_invalid_pagination_values_fail_before_sql(media_db, kwargs):
    database, _path = media_db
    statements: list[str] = []
    connection = database.get_connection()
    connection.set_trace_callback(statements.append)
    try:
        with pytest.raises(ValueError):
            database.search_media_db(None, **kwargs)
    finally:
        connection.set_trace_callback(None)

    assert statements == []


def test_count_and_page_share_one_read_snapshot_during_wal_write(media_db):
    database, database_path = media_db
    media_ids = _seed_media(database)
    writer_started = threading.Event()
    writer_done = threading.Event()
    writer_errors: list[Exception] = []

    def writer() -> None:
        try:
            with sqlite3.connect(database_path, timeout=5) as connection:
                assert writer_started.wait(5)
                connection.execute(
                    "UPDATE Media SET deleted = 1, version = version + 1 WHERE id = ?",
                    (media_ids[-1],),
                )
        except Exception as error:  # surfaced in the test thread below
            writer_errors.append(error)
        finally:
            writer_done.set()

    worker = threading.Thread(target=writer)
    worker.start()
    connection = database.get_connection()
    count_started = False
    progress_calls = 0
    write_completed_during_count = False

    def trace(sql: str) -> None:
        nonlocal count_started
        if sql.lstrip().startswith("SELECT COUNT(m.id)"):
            count_started = True

    def coordinate_write() -> int:
        nonlocal progress_calls, write_completed_during_count
        if count_started and not writer_started.is_set():
            progress_calls += 1
            if progress_calls >= 20:
                writer_started.set()
                assert writer_done.wait(5)
                write_completed_during_count = True
        return 0

    connection.set_trace_callback(trace)
    connection.set_progress_handler(coordinate_write, 1)
    try:
        rows, total = database.search_media_db(
            None,
            results_per_page=20,
            offset=40,
            library_summary=True,
        )
    finally:
        connection.set_progress_handler(None, 0)
        connection.set_trace_callback(None)
        writer_started.set()
        worker.join(5)

    assert not worker.is_alive()
    assert writer_errors == []
    assert write_completed_during_count
    assert total == 45
    assert len(rows) == 5


def test_distinct_types_are_complete_for_active_media_only(media_db):
    database, _path = media_db
    _seed_media(database, 6)
    trashed_id, _uuid, _message = database.add_media_with_keywords(
        title="Trashed", media_type="private-trashed-type", content="trashed"
    )
    deleted_id, _uuid, _message = database.add_media_with_keywords(
        title="Deleted", media_type="private-deleted-type", content="deleted"
    )
    assert trashed_id is not None and deleted_id is not None
    connection = database.get_connection()
    connection.execute(
        "UPDATE Media SET is_trash = 1, version = version + 1 WHERE id = ?",
        (trashed_id,),
    )
    connection.execute(
        "UPDATE Media SET deleted = 1, version = version + 1 WHERE id = ?",
        (deleted_id,),
    )
    connection.commit()

    assert database.get_distinct_media_types() == ["article", "audio", "video"]


def test_library_media_page_and_facets_use_shared_transaction(media_db, monkeypatch):
    database, _path = media_db
    _seed_media(database, 3)
    transaction_calls = []
    original_transaction = database.transaction

    @contextmanager
    def recording_transaction():
        transaction_calls.append(True)
        with original_transaction() as connection:
            yield connection

    monkeypatch.setattr(database, "transaction", recording_transaction)

    database.search_media_db(None, library_summary=True)
    database.get_distinct_media_types()

    assert transaction_calls == [True, True]


def test_distinct_types_exclude_whitespace_only_and_preserve_nonblank_verbatim(
    media_db,
):
    database, _path = media_db
    for index, media_type in enumerate(
        ("   ", "\t", "\n", "\N{NO-BREAK SPACE}", " pdf ")
    ):
        media_id, _uuid, _message = database.add_media_with_keywords(
            title=f"Type edge {index}",
            media_type=media_type,
            content=f"type-edge-{index}",
            keywords=[],
        )
        assert media_id is not None

    assert database.get_distinct_media_types() == [" pdf "]


def test_count_read_it_later_matches_list_and_filters():
    """The scalar COUNT seam must agree with the list seam and honor the
    same deleted/trash filters (Home's read-it-later suggestion)."""
    db = MediaDatabase(":memory:", client_id="uat-count")
    try:
        for media_id, title in ((1, "live"), (2, "deleted"), (3, "trash")):
            db.execute_query(
                "INSERT INTO Media "
                "(id,title,type,content_hash,uuid,client_id,last_modified,version) "
                "VALUES (?,?,?,?,?,?,?,1)",
                (
                    media_id,
                    title,
                    "article",
                    f"h{media_id}",
                    f"u{media_id}",
                    "c",
                    "2026-01-01",
                ),
            )
        db.execute_query(
            "UPDATE Media SET deleted = 1, version = version + 1 WHERE id = 2", ()
        )
        db.execute_query(
            "UPDATE Media SET is_trash = 1, version = version + 1 WHERE id = 3", ()
        )
        for media_id in (1, 2, 3):
            db.execute_query(
                "INSERT INTO MediaReadItLaterState "
                "(media_id,is_read_it_later,saved_at,updated_at) "
                "VALUES (?,1,'2026-01-02','2026-01-02')",
                (media_id,),
            )
        assert db.count_read_it_later_media() == 1
        assert db.count_read_it_later_media() == len(db.list_read_it_later_media_ids())
        assert (
            db.count_read_it_later_media(include_deleted=True, include_trash=True) == 3
        )
    finally:
        db.close()


@pytest.mark.bootstrap_profile
def test_full_search_pages_return_only_requested_rows_with_saved_flags(
    media_db, monkeypatch
):
    from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService

    database, _path = media_db
    ids = []
    for index in range(330):
        media_id, _, _ = database.add_media_with_keywords(
            title=f"Article {index:03}", media_type="article", content=f"Body {index}"
        )
        ids.append(media_id)
    database.add_media_with_keywords(title="Other", media_type="audio", content="Audio")
    database.save_media_to_read_it_later(ids[250])
    service = LocalMediaReadingService(database)
    search = database.search_media_db
    returned = []

    def observe(**kwargs):
        rows, total = search(**kwargs)
        returned.append(len(rows))
        return rows, total

    monkeypatch.setattr(database, "search_media_db", observe)
    for offset in (0, 250, 325):
        page = service.search_media(
            limit=25, offset=offset, sort_by="title_asc", media_types=["article"]
        )
        assert [row["id"] for row in page["items"]] == ids[offset : offset + 25]
        assert page["total"] == 330
        assert [row["id"] for row in page["items"] if row.get("is_read_it_later")] == (
            [ids[250]] if offset == 250 else []
        )
    assert returned == [25, 25, 5]


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("summary", [False, True])
def test_relevance_pages_put_the_strongest_fts_hit_first(media_db, summary):
    database, _path = media_db
    weak, _, _ = database.add_media_with_keywords(
        title="Weak", media_type="article", content="needle " + "unrelated " * 60
    )
    strong, _, _ = database.add_media_with_keywords(
        title="Strong", media_type="article", content="needle " * 30
    )
    for index in range(5):
        database.add_media_with_keywords(
            title=f"Filler {index}", media_type="article", content=f"Ordinary {index}"
        )
    for offset, expected in enumerate((strong, weak)):
        rows, total = database.search_media_db(
            "needle", sort_by="relevance", results_per_page=1,
            offset=offset, library_summary=summary,
        )
        assert total == 2
        assert [row["id"] for row in rows] == [expected]
