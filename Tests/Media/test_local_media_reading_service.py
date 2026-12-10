import asyncio
from contextlib import closing, contextmanager
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
import sqlite3
import threading
import zipfile

import pytest

pytestmark = pytest.mark.bootstrap_profile
from loguru import logger

from tldw_chatbook.DB.Client_Media_DB_v2 import DatabaseError as MediaDatabaseError
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase as Database
from tldw_chatbook.Media.media_reading_scope_service import MediaReadingScopeService
from tldw_chatbook.Utils.egress import UrlProvenance


_MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "tldw_chatbook"
    / "Media"
    / "local_media_reading_service.py"
)
_SPEC = spec_from_file_location("local_media_reading_service_test_module", _MODULE_PATH)
_MODULE = module_from_spec(_SPEC)
assert _SPEC is not None and _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
LocalMediaReadingService = _MODULE.LocalMediaReadingService


def _transcription_provenance() -> dict[str, object]:
    return {
        "schema_version": 1,
        "attempt_id": "attempt-1",
        "batch_id": None,
        "job_id": None,
        "retry_of_attempt_id": None,
        "retry_of_job_id": None,
        "provider_id": "parakeet-onnx",
        "model_id": "parakeet-v2",
        "artifact_root": None,
        "artifact_dependencies": [],
        "precision": "int8",
        "requested_device": "auto",
        "effective_device": "cpu",
        "requested_language": "en",
        "effective_language": "en",
        "detected_language": None,
        "task": "transcribe",
        "produced_capabilities": {
            "timestamps": "none",
            "punctuation": True,
            "capitalization": True,
            "vad": False,
            "diarization": False,
        },
        "warnings": [],
        "failed_attempt": None,
    }


@pytest.fixture
def memory_db_factory():
    created_dbs = []

    def _create_db(client_id="test_client"):
        db = Database(db_path=":memory:", client_id=client_id)
        created_dbs.append(db)
        return db

    yield _create_db

    for db in created_dbs:
        try:
            db.close_connection()
        except Exception:
            pass


class RecordingNotificationDispatcher:
    def __init__(self):
        self.calls = []

    def dispatch(self, **kwargs):
        self.calls.append(kwargs)
        return {"persisted": True, **kwargs}


class SpyReadItLaterDb:
    def __init__(self):
        self.saved_filters = []
        self.search_calls = []

    def list_read_it_later_media_ids(
        self, *, include_deleted=False, include_trash=False
    ):
        self.saved_filters.append(
            {
                "include_deleted": include_deleted,
                "include_trash": include_trash,
            }
        )
        return [2, 3]

    def get_media_read_it_later_state(self, media_id):
        return {
            "media_id": media_id,
            "is_read_it_later": True,
            "saved_at": "2026-04-21T10:00:00Z",
        }

    def search_media_db(
        self,
        *,
        search_query=None,
        search_fields=None,
        media_types=None,
        date_range=None,
        must_have_keywords=None,
        must_not_have_keywords=None,
        sort_by="last_modified_desc",
        media_ids_filter=None,
        page=1,
        results_per_page=20,
        include_trash=False,
        include_deleted=False,
    ):
        self.search_calls.append(
            {
                "search_query": search_query,
                "media_ids_filter": media_ids_filter,
                "include_trash": include_trash,
                "include_deleted": include_deleted,
            }
        )
        return (
            [{"id": media_id} for media_id in (media_ids_filter or [])],
            len(media_ids_filter or []),
        )


class OverrideRecordingDb:
    def __init__(self):
        self.search_calls = []

    def search_media_db(self, **kwargs):
        self.search_calls.append(kwargs)
        return [], 0


class LibrarySummaryRecordingDb:
    def __init__(self):
        self.search_calls = []
        self.type_calls = 0

    def search_media_db(self, **kwargs):
        self.search_calls.append(kwargs)
        return [
            {
                "id": 41,
                "title": "Summary title",
                "type": "article",
                "last_modified": "2026-08-16T12:00:00Z",
                # Projected by the real DB as SQLite's 1/0, passed straight
                # through by this service (task-28008).
                "has_analysis": 1,
            }
        ], 45

    def get_distinct_media_types(self):
        self.type_calls += 1
        return [f"private-type-{index:02}" for index in range(61)]


class LibraryTrashRecordingDb:
    def __init__(self):
        self.calls = []

    def list_library_media_trash_page(
        self, *, query="", media_type=None, limit=20, offset=0
    ):
        self.calls.append(
            {
                "query": query,
                "media_type": media_type,
                "limit": limit,
                "offset": offset,
            }
        )
        return {
            "items": [
                {
                    "id": 41,
                    "title": "",
                    "type": "",
                    "trash_date": "2026-08-30T12:00:00Z",
                }
            ],
            "total": 45,
            "limit": limit,
            "offset": offset,
            "types": ["pdf", "article"],
        }


def test_local_service_forwards_library_media_trash_page_without_repair():
    db = LibraryTrashRecordingDb()

    payload = LocalMediaReadingService(db).list_library_media_trash(
        query="doc", media_type="pdf", limit=20, offset=40
    )

    assert db.calls == [
        {"query": "doc", "media_type": "pdf", "limit": 20, "offset": 40}
    ]
    assert payload == {
        "items": [
            {
                "id": 41,
                "title": "",
                "type": "",
                "trash_date": "2026-08-30T12:00:00Z",
            }
        ],
        "total": 45,
        "limit": 20,
        "offset": 40,
        "types": ["pdf", "article"],
    }


def test_local_service_library_media_summary_uses_exact_db_offset_and_projection():
    db = LibrarySummaryRecordingDb()

    payload = LocalMediaReadingService(db).search_media(
        query="summary query",
        limit=20,
        offset=40,
        library_summary=True,
        media_types=["article"],
    )

    assert db.search_calls[0]["results_per_page"] == 20
    assert db.search_calls[0]["offset"] == 40
    assert db.search_calls[0]["library_summary"] is True
    assert payload == {
        "items": [
            {
                "id": 41,
                "title": "Summary title",
                "type": "article",
                "last_modified": "2026-08-16T12:00:00Z",
                "has_analysis": 1,
            }
        ],
        "total": 45,
        "offset": 40,
        "limit": 20,
    }


@pytest.mark.parametrize(
    ("limit", "offset"),
    [
        (True, 0),
        (0, 0),
        (2**63, 0),
        (20, True),
        (20, -1),
        (20, 2**63),
    ],
)
def test_local_service_library_media_summary_rejects_invalid_coordinates(limit, offset):
    db = LibrarySummaryRecordingDb()

    with pytest.raises(ValueError):
        LocalMediaReadingService(db).search_media(
            limit=limit,
            offset=offset,
            library_summary=True,
        )

    assert db.search_calls == []


def test_local_service_lists_complete_media_types_without_logging_values(caplog):
    db = LibrarySummaryRecordingDb()
    caplog.set_level("DEBUG")
    loguru_output = io.StringIO()
    sink_id = logger.add(loguru_output, level="DEBUG")
    try:
        media_types = LocalMediaReadingService(db).list_library_media_types()
    finally:
        logger.remove(sink_id)

    assert len(media_types) == 61
    assert media_types[-1] == "private-type-60"
    assert db.type_calls == 1
    assert "private-type" not in loguru_output.getvalue()
    assert "private-type" not in caplog.text


def test_local_service_search_media_uses_db_backed_saved_filter_spy():
    db = SpyReadItLaterDb()
    service = LocalMediaReadingService(db)

    payload = service.search_media(
        read_it_later_only=True, media_ids_filter=["1", 2, "4"]
    )

    assert db.saved_filters == [{"include_deleted": False, "include_trash": False}]
    assert db.search_calls[0]["media_ids_filter"] == [2]
    assert [item["id"] for item in payload["items"]] == [2]
    assert payload["items"][0]["is_read_it_later"] is True
    assert payload["items"][0]["saved_at"] == "2026-04-21T10:00:00Z"


def test_local_service_forwards_distinct_fts_match_query():
    db = OverrideRecordingDb()
    service = LocalMediaReadingService(db)

    service.search_media(
        query="what caused the outage?",
        fts_match_query='"what" "caused" "the" "outage?"',
    )

    assert db.search_calls[0]["search_query"] == "what caused the outage?"
    assert db.search_calls[0]["fts_match_query"] == '"what" "caused" "the" "outage?"'


def test_local_service_omits_absent_match_override_for_legacy_db_adapter():
    db = SpyReadItLaterDb()

    payload = LocalMediaReadingService(db).search_media(query="legacy query")

    assert payload["items"] == []
    assert db.search_calls[0]["search_query"] == "legacy query"


def test_local_service_search_media_uses_db_backed_saved_filter(memory_db_factory):
    db = memory_db_factory()
    kept_id, _, _ = db.add_media_with_keywords(
        title="Keep", content="A", media_type="article", keywords=[]
    )
    other_id, _, _ = db.add_media_with_keywords(
        title="Drop", content="B", media_type="article", keywords=[]
    )
    db.save_media_to_read_it_later(kept_id)

    service = LocalMediaReadingService(db)
    payload = service.search_media(read_it_later_only=True)

    assert [item["id"] for item in payload["items"]] == [kept_id]
    assert all(item["id"] != other_id for item in payload["items"])


def test_local_service_search_media_read_it_later_only_enriches_saved_state(
    memory_db_factory,
):
    db = memory_db_factory()
    kept_id, _, _ = db.add_media_with_keywords(
        title="Keep", content="A", media_type="article", keywords=[]
    )
    db.save_media_to_read_it_later(kept_id)

    service = LocalMediaReadingService(db)
    payload = service.search_media(read_it_later_only=True)

    assert payload["items"][0]["id"] == kept_id
    assert payload["items"][0]["is_read_it_later"] is True
    assert payload["items"][0]["saved_at"] is not None


def test_local_service_search_media_enriches_saved_state_on_normal_browse(
    memory_db_factory,
):
    db = memory_db_factory()
    kept_id, _, _ = db.add_media_with_keywords(
        title="Keep", content="A", media_type="article", keywords=[]
    )
    db.save_media_to_read_it_later(kept_id)

    service = LocalMediaReadingService(db)
    payload = service.search_media()

    assert payload["items"][0]["id"] == kept_id
    assert payload["items"][0]["is_read_it_later"] is True
    assert payload["items"][0]["saved_at"] is not None


def test_local_service_get_media_detail_enriches_saved_state(memory_db_factory):
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Keep", content="A", media_type="article", keywords=[]
    )
    db.save_media_to_read_it_later(media_id)

    service = LocalMediaReadingService(db)
    detail = service.get_media_detail(media_id)

    assert detail["id"] == media_id
    assert detail["is_read_it_later"] is True
    assert detail["saved_at"] is not None


def test_local_service_decodes_provenance_for_detail_and_search(memory_db_factory):
    db = memory_db_factory()
    document = _transcription_provenance()
    media_id, _, _ = db.add_media_with_keywords(
        title="Transcribed",
        content="hello",
        media_type="audio",
        keywords=[],
        transcription_model="parakeet-v2",
        transcription_provenance=document,
    )
    service = LocalMediaReadingService(db)

    detail = service.get_media_detail(media_id)
    search_item = service.search_media(media_ids_filter=[media_id])["items"][0]

    assert detail["transcription_provenance"] == document
    assert search_item["transcription_provenance"] == document
    assert "transcription_provenance_json" not in detail
    assert "transcription_provenance_json" not in search_item


def test_local_service_direct_media_management_round_trips(memory_db_factory):
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        url="https://example.com/report.md",
        title="Report",
        content="Body text with DOI 10.1234/example",
        media_type="document",
        keywords=["draft", "research"],
        author="Ada",
    )
    other_id, _, _ = db.add_media_with_keywords(
        title="Other",
        content="Other body",
        media_type="article",
        keywords=["misc"],
    )
    service = LocalMediaReadingService(db)

    listed = service.list_media_items(
        page=1, results_per_page=10, include_keywords=True
    )
    detail = service.get_media_item(media_id, include_content=False)
    updated = service.update_media_item(
        media_id, title="Renamed", keywords=["reviewed"]
    )
    keyword_suggestions = service.list_media_keywords(query="view", limit=5)
    metadata_matches = service.search_media_metadata(
        field="title", value="Renamed", per_page=5
    )
    identifier_matches = service.get_media_by_identifier(
        url="https://example.com/report.md"
    )
    deleted = service.delete_media_item(media_id)
    trash = service.list_media_trash(page=1, results_per_page=10, include_keywords=True)
    restored = service.restore_media_item(media_id, include_content=False)
    deleted_again = service.delete_media_item(media_id)
    permanent = service.permanently_delete_media_item(media_id)
    after_permanent = service.get_media_by_identifier(
        url="https://example.com/report.md"
    )

    assert listed["pagination"]["total_items"] == 2
    assert any(
        item["id"] == media_id and item["keywords"] == ["draft", "research"]
        for item in listed["items"]
    )
    assert any(item["id"] == other_id for item in listed["items"])
    assert "content" not in detail
    assert detail["keywords"] == ["draft", "research"]
    assert updated["title"] == "Renamed"
    assert updated["keywords"] == ["reviewed"]
    assert keyword_suggestions == {"keywords": ["reviewed"]}
    assert [item["id"] for item in metadata_matches["items"]] == [media_id]
    assert identifier_matches["items"][0]["id"] == media_id
    assert deleted == {"ok": True, "media_id": media_id}
    assert trash["items"][0]["id"] == media_id
    assert trash["items"][0]["keywords"] == ["reviewed"]
    assert restored["id"] == media_id
    assert restored["is_trash"] in {0, False}
    assert deleted_again == {"ok": True, "media_id": media_id}
    assert permanent == {"ok": True, "media_id": media_id}
    assert after_permanent["items"] == []


def test_media_trash_permanent_delete_cascades_fts_without_sync_log(
    memory_db_factory,
):
    """The one-item Trash seam preserves the existing irreversible DB contract."""
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Cascade target",
        content="unique permanent deletion sentinel",
        media_type="document",
        keywords=["cascade-keyword"],
        chunks=[
            {"text": "first child chunk", "chunk_type": "text"},
            {"text": "second child chunk", "chunk_type": "text"},
        ],
    )
    db.save_media_to_read_it_later(media_id)
    assert db.mark_as_trash(media_id) is True
    connection = db.get_connection()
    child_tables = (
        "MediaKeywords",
        "UnvectorizedMediaChunks",
        "MediaReadItLaterState",
    )
    assert all(
        connection.execute(
            f"SELECT COUNT(*) FROM {table} WHERE media_id = ?", (media_id,)
        ).fetchone()[0]
        > 0
        for table in child_tables
    )
    assert (
        connection.execute(
            "SELECT COUNT(*) FROM media_fts WHERE rowid = ?", (media_id,)
        ).fetchone()[0]
        == 1
    )
    sync_count_before = connection.execute("SELECT COUNT(*) FROM sync_log").fetchone()[
        0
    ]

    result = LocalMediaReadingService(db).permanently_delete_media_item(media_id)

    assert result == {"ok": True, "media_id": media_id}
    assert (
        connection.execute(
            "SELECT COUNT(*) FROM Media WHERE id = ?", (media_id,)
        ).fetchone()[0]
        == 0
    )
    assert all(
        connection.execute(
            f"SELECT COUNT(*) FROM {table} WHERE media_id = ?", (media_id,)
        ).fetchone()[0]
        == 0
        for table in child_tables
    )
    assert (
        connection.execute(
            "SELECT COUNT(*) FROM media_fts WHERE rowid = ?", (media_id,)
        ).fetchone()[0]
        == 0
    )
    assert (
        connection.execute("SELECT COUNT(*) FROM sync_log").fetchone()[0]
        == sync_count_before
    )


def test_media_trash_permanent_delete_rechecks_trash_in_delete_transaction(
    tmp_path, monkeypatch
):
    """A concurrent restore must win before the irreversible delete begins."""
    from tldw_chatbook.DB import Client_Media_DB_v2 as media_db_module

    db_path = tmp_path / "trash-delete-race.sqlite"
    deleting_db = Database(db_path=db_path, client_id="delete-race")
    restoring_db = Database(db_path=db_path, client_id="restore-race")
    entered_delete = threading.Event()
    resume_delete = threading.Event()
    outcome: dict[str, object] = {}
    worker: threading.Thread | None = None
    try:
        media_id, _, _ = deleting_db.add_media_with_keywords(
            title="Concurrent restore target",
            content="private race content",
            media_type="document",
            keywords=[],
        )
        assert deleting_db.mark_as_trash(media_id)
        original_delete = media_db_module.permanently_delete_item

        def coordinated_delete(db_instance, target_id):
            entered_delete.set()
            assert resume_delete.wait(5)
            return original_delete(db_instance, target_id)

        monkeypatch.setattr(
            media_db_module, "permanently_delete_item", coordinated_delete
        )

        def delete_in_worker() -> None:
            try:
                outcome["result"] = LocalMediaReadingService(
                    deleting_db
                ).permanently_delete_media_item(media_id)
            except Exception as exc:  # surfaced in the test thread below
                outcome["error"] = exc

        worker = threading.Thread(target=delete_in_worker)
        worker.start()
        assert entered_delete.wait(5)

        assert restoring_db.restore_from_trash(media_id)
        restored = restoring_db.get_media_by_id(media_id)
        assert restored is not None
        assert restored["is_trash"] in {0, False}

        resume_delete.set()
        worker.join(5)

        assert not worker.is_alive()
        assert "result" not in outcome
        assert isinstance(outcome.get("error"), ValueError)
        still_active = restoring_db.get_media_by_id(media_id)
        assert still_active is not None
        assert still_active["is_trash"] in {0, False}
    finally:
        resume_delete.set()
        if worker is not None:
            worker.join(5)
        restoring_db.close_connection()
        deleting_db.close_connection()


def test_local_service_list_media_items_carries_last_modified_for_list_card_age(
    memory_db_factory,
):
    """Regression test for the Library browse-list "Updated: unknown" bug (UX wave M3).

    Root cause: ``get_paginated_files`` only selected ``id, title, type``
    (no timestamp column), so ``_build_local_media_list_response`` had
    nothing to carry into the item dict feeding the Library Browse -> Media
    list -- even though the full-detail viewer path (``get_media_by_id`` /
    ``SELECT *``) has always exposed ``last_modified`` for the very same
    record. This pins the fetch/mapping fix: ``list_media_items`` output now
    carries ``last_modified``, and feeding that record straight into
    ``build_library_media_state`` (the same pure state builder the Library
    screen uses) yields a real age instead of a bare type/"unknown".
    """
    from tldw_chatbook.Library.library_media_state import build_library_media_state

    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Roadmap Notes",
        content="Body text",
        media_type="document",
        keywords=[],
    )
    detail = db.get_media_by_id(media_id)
    service = LocalMediaReadingService(db)

    listed = service.list_media_items(page=1, results_per_page=10)

    item = next(entry for entry in listed["items"] if entry["id"] == media_id)
    # ``get_media_by_id`` (SELECT *) returns a parsed ``datetime`` for the
    # DATETIME column; the paginated-list path stringifies it (matching
    # what a JSON-safe API response needs) -- compare on the string form.
    assert item["last_modified"] == str(detail["last_modified"])

    state = build_library_media_state([item])
    row = next(row for row in state.rows if row.media_id == str(media_id))
    assert row.secondary != "document"
    assert row.secondary.startswith("document · ")


def test_local_service_list_media_trash_carries_trash_date_for_trashed_age(
    memory_db_factory,
):
    """task-4025: the Library media Trash view shows "trashed <age>" per row.

    ``list_media_trash`` already ORDERs BY ``trash_date`` but did not SELECT
    it, so the Trash view would have had no timestamp to render. Pins the
    seam extension end-to-end into the pure state builder the screen uses.
    """
    from tldw_chatbook.Library.library_media_state import (
        build_library_media_trash_state,
    )

    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Trashed Doc",
        content="Body text",
        media_type="document",
        keywords=[],
    )
    service = LocalMediaReadingService(db)
    service.delete_media_item(media_id)

    trash = service.list_media_trash(page=1, results_per_page=10)

    item = next(entry for entry in trash["items"] if entry["id"] == media_id)
    assert item["trash_date"]

    state = build_library_media_trash_state(
        trash["items"], total=trash["pagination"]["total_items"]
    )
    row = next(row for row in state.rows if row.media_id == str(media_id))
    assert row.secondary.startswith("document · trashed ")


def test_local_service_update_media_item_persists_library_edit_fields_without_version(
    memory_db_factory,
):
    """Regression test for the Library edit-save bug.

    ``LibraryScreen._save_library_media_edit`` sends exactly these four
    fields (title, author, url, keywords) to
    ``update_media_item``/``update_media_metadata`` -- it must NOT send
    ``version``, which is outside ``_SUPPORTED_METADATA_FIELDS`` and would
    make every real save raise ``ValueError``. Drive the real local backend
    (an in-memory ``MediaDatabase``, not a test fake) with that exact
    payload and confirm the edit actually persists.
    """
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        url="https://example.com/original.md",
        title="Original Title",
        content="Body text",
        media_type="document",
        keywords=["draft"],
        author="Original Author",
    )
    service = LocalMediaReadingService(db)

    updated = service.update_media_item(
        media_id,
        title="Revised Title",
        author="Revised Author",
        url="https://example.com/revised.md",
        keywords=["reviewed", "final"],
    )

    assert updated["title"] == "Revised Title"
    assert updated["author"] == "Revised Author"
    assert updated["url"] == "https://example.com/revised.md"
    # The DB layer does not guarantee keyword ordering; compare as sets.
    assert set(updated["keywords"]) == {"reviewed", "final"}

    # Re-fetch independently of the update's own return value to prove the
    # write actually landed in the database rather than merely echoing back
    # the caller's input.
    refetched = service.get_media_item(media_id, include_content=False)
    assert refetched["title"] == "Revised Title"
    assert refetched["author"] == "Revised Author"
    assert refetched["url"] == "https://example.com/revised.md"
    assert set(refetched["keywords"]) == {"reviewed", "final"}


def test_local_service_update_media_item_rejects_version_field(memory_db_factory):
    """Pin the root cause: ``version`` is not a supported local metadata field.

    This is the exact failure the Library edit-save handler used to trigger
    in production by sending ``version=<current>`` alongside the edit
    fields; the local backend's allowlist raises ``ValueError`` for it. If
    a future change reintroduces sending ``version`` (or any other
    unsupported field) from the Library screen, this documents why it
    would break saves against a real database.
    """
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Original Title",
        content="Body text",
        media_type="document",
        keywords=[],
    )
    service = LocalMediaReadingService(db)

    with pytest.raises(ValueError, match="Unsupported local media metadata fields"):
        service.update_media_item(media_id, title="Revised Title", version=1)


def test_local_service_delete_media_item_removes_it_from_the_normal_list(
    memory_db_factory,
):
    """Regression test for the Library viewer's Delete action.

    ``LibraryScreen`` calls
    ``media_reading_scope_service.delete_media_item(mode="local", media_id=...)``,
    which the scope service forwards straight to
    ``LocalMediaReadingService.delete_media_item``. Drive the real (in-memory)
    ``MediaDatabase`` backend -- not a test fake -- and confirm the item is
    actually moved to trash: it disappears from the normal paginated list
    (``list_media_items`` / ``get_paginated_files``) and ``is_trash`` is set
    on the underlying row, while an unrelated item is left untouched.
    """
    db = memory_db_factory()
    kept_id, _, _ = db.add_media_with_keywords(
        title="Keep", content="A", media_type="article", keywords=[]
    )
    target_id, _, _ = db.add_media_with_keywords(
        title="Delete me", content="B", media_type="article", keywords=[]
    )
    service = LocalMediaReadingService(db)

    before = service.list_media_items(page=1, results_per_page=10)
    assert any(item["id"] == target_id for item in before["items"])

    result = service.delete_media_item(target_id)

    assert result == {"ok": True, "media_id": target_id}

    after = service.list_media_items(page=1, results_per_page=10)
    assert all(item["id"] != target_id for item in after["items"])
    assert any(item["id"] == kept_id for item in after["items"])

    trashed_row = db.get_media_by_id(target_id, include_trash=True)
    assert trashed_row["is_trash"] in {1, True}


def test_local_service_downloads_local_media_files_and_stored_content(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()
    source_file = tmp_path / "source.md"
    source_file.write_text("# Stored file\n\nBody", encoding="utf-8")
    file_media_id, _, _ = db.add_media_with_keywords(
        url=source_file.as_uri(),
        title="Stored File",
        content="indexed copy",
        media_type="document",
        keywords=[],
    )
    content_media_id, _, _ = db.add_media_with_keywords(
        title="Stored Content",
        content="Only in database",
        media_type="document",
        keywords=[],
    )
    service = LocalMediaReadingService(db)

    file_check = service.check_media_file(file_media_id)
    file_download = service.download_media_file(file_media_id)
    content_check = service.check_media_file(content_media_id)
    content_download = service.download_media_file(content_media_id)

    assert file_check["available"] is True
    assert file_check["source"] == "file_path"
    assert file_download["content"] == b"# Stored file\n\nBody"
    assert file_download["filename"] == "source.md"
    assert content_check["available"] is True
    assert content_check["source"] == "stored_content"
    assert content_download["content"] == b"Only in database"
    assert content_download["content_type"] == "text/plain; charset=utf-8"


def test_local_service_add_media_persists_url_content_and_files(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()
    source_file = tmp_path / "source.md"
    source_file.write_text("# File body\n\nStored locally", encoding="utf-8")
    service = LocalMediaReadingService(db)

    result = service.add_media(
        media_type="document",
        urls=["https://example.com/report.md"],
        file_paths=[str(source_file)],
        title="Research Report",
        author="Ada",
        keywords="AI, Research",
        content="URL supplied body",
        overwrite_existing=True,
    )

    assert result["status"] == "success"
    assert result["backend"] == "local"
    assert result["processed_count"] == 2
    assert result["failed_count"] == 0
    assert [item["source"] for item in result["items"]] == ["url", "file_path"]
    url_detail = service.get_media_item(
        result["items"][0]["media_id"], include_content=True
    )
    file_detail = service.get_media_detail(result["items"][1]["media_id"])
    assert url_detail["url"] == "https://example.com/report.md"
    assert url_detail["content"] == "URL supplied body"
    assert url_detail["keywords"] == ["ai", "research"]
    assert file_detail["url"] == source_file.as_uri()
    assert file_detail["content"] == "# File body\n\nStored locally"
    assert (
        service.check_media_file(result["items"][1]["media_id"])["source"]
        == "managed_original"
    )


def test_local_service_save_and_remove_read_it_later_round_trips(memory_db_factory):
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Keep", content="A", media_type="article", keywords=[]
    )
    service = LocalMediaReadingService(db)

    saved = service.save_to_read_it_later(media_id)
    removed = service.remove_from_read_it_later(media_id)

    assert saved["is_read_it_later"] is True
    assert saved["saved_at"] is not None
    assert removed["is_read_it_later"] is False
    assert removed["saved_at"] is None
    assert db.get_media_read_it_later_state(media_id) is None


def test_local_service_get_media_detail_reflects_read_it_later_toggle_used_by_viewer(
    memory_db_factory,
):
    """Regression test for the Library viewer's read-it-later button.

    The viewer decides its saved state and re-fetches via
    ``get_media_detail``/``get_media_item`` (not the raw
    ``save_to_read_it_later`` return value) -- this proves that fetch path
    reflects the toggle, including the real backend's asymmetric shape:
    after removal, ``is_read_it_later`` is absent entirely (the
    ``MediaReadItLaterState`` row is deleted), not merely False.
    """
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Keep", content="A", media_type="article", keywords=[]
    )
    service = LocalMediaReadingService(db)

    before = service.get_media_detail(media_id)
    assert "is_read_it_later" not in before

    service.save_to_read_it_later(media_id)
    after_save = service.get_media_detail(media_id)
    assert after_save["is_read_it_later"] is True
    assert after_save["saved_at"] is not None

    # get_media_item (the exact call the viewer's detail fetch uses) must
    # also reflect the saved state.
    item_after_save = service.get_media_item(
        media_id, include_content=True, include_versions=True
    )
    assert item_after_save["is_read_it_later"] is True

    service.remove_from_read_it_later(media_id)
    after_remove = service.get_media_detail(media_id)
    assert "is_read_it_later" not in after_remove
    assert "saved_at" not in after_remove


def test_local_service_get_media_item_surfaces_latest_document_version_analysis(
    memory_db_factory,
):
    """Regression test for the Library viewer's analysis section.

    ``analysis_content`` lives on ``DocumentVersions``, not the top-level
    Media row -- this proves ``save_analysis_version`` + a re-fetched
    ``get_media_item(..., include_versions=True)`` round-trips the analysis
    text via the newest version, ordered ``versions[0]`` first (matching
    ``get_all_document_versions``'s ``ORDER BY version_number DESC``).
    """
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Report", content="Body text", media_type="article", keywords=[]
    )
    service = LocalMediaReadingService(db)

    before = service.get_media_item(
        media_id, include_versions=True, include_version_content=True
    )
    assert before.get("analysis_content") is None

    first_save = service.save_analysis_version(
        media_id, content="Body text", analysis_content="First analysis"
    )
    assert first_save["media_id"] == media_id

    after_first_save = service.get_media_item(
        media_id,
        include_content=True,
        include_versions=True,
        include_version_content=True,
    )
    versions = after_first_save["versions"]
    # add_media_with_keywords already created version 1 (analysis_content
    # None); save_analysis_version created a second version rather than
    # mutating it.
    assert len(versions) == 2
    assert versions[0]["analysis_content"] == "First analysis"
    assert versions[0]["version_number"] == max(v["version_number"] for v in versions)

    # Editing again creates a new version rather than mutating the old one,
    # and the newest version's analysis is what the viewer must show.
    service.save_analysis_version(
        media_id, content="Body text", analysis_content="Revised analysis"
    )
    after_second_save = service.get_media_item(
        media_id, include_content=True, include_versions=True
    )
    versions_after_revision = after_second_save["versions"]
    assert versions_after_revision[0]["analysis_content"] == "Revised analysis"
    assert len(versions_after_revision) == len(versions) + 1
    # Older version's analysis is preserved, not overwritten.
    assert any(
        v["analysis_content"] == "First analysis" for v in versions_after_revision[1:]
    )


@pytest.fixture
def file_db_factory(tmp_path):
    """File-backed MediaDatabase plus a raw second connection to the same file.

    A commit bug is invisible to the app's own connection (it reads its own
    uncommitted writes), so every pin here checks persistence through a
    separate ``sqlite3.connect``.
    """
    created = []

    def _create(name="analysis-commit.sqlite", client_id="commit_client"):
        db_path = tmp_path / name
        db = Database(db_path=db_path, client_id=client_id)
        created.append(db)
        return db, db_path

    yield _create

    for db in created:
        try:
            db.close_connection()
        except Exception:
            pass


def _versions_from_second_connection(db_path):
    connection = sqlite3.connect(str(db_path))
    try:
        connection.row_factory = sqlite3.Row
        return [
            dict(row)
            for row in connection.execute(
                "SELECT uuid, version_number, analysis_content, deleted "
                "FROM DocumentVersions ORDER BY version_number"
            )
        ]
    finally:
        connection.close()


def test_local_service_save_analysis_version_commits_for_other_connections(
    file_db_factory,
):
    """TASK-31942: a saved analysis must survive the process that wrote it.

    ``create_document_version`` documents that it assumes an open
    transaction and never commits; the service called it bare, so the row
    sat on the app's thread-local connection and was lost on exit.
    """
    db, db_path = file_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Report", content="Body text", media_type="article", keywords=[]
    )
    service = LocalMediaReadingService(db)

    saved = service.save_analysis_version(
        media_id, content="Body text", analysis_content="Committed analysis"
    )
    assert saved["media_id"] == media_id

    assert db.get_connection().in_transaction is False
    rows = _versions_from_second_connection(db_path)
    assert [row["analysis_content"] for row in rows] == [None, "Committed analysis"]


def test_local_service_overwrite_analysis_version_commits_for_other_connections(
    file_db_factory,
):
    """TASK-31942: the overwrite path (same seam) must commit too."""
    db, db_path = file_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Report", content="Body text", media_type="article", keywords=[]
    )
    service = LocalMediaReadingService(db)

    service.overwrite_analysis_version(
        media_id, content="Body text", analysis_content="Overwritten analysis"
    )

    assert db.get_connection().in_transaction is False
    rows = _versions_from_second_connection(db_path)
    assert rows[-1]["analysis_content"] == "Overwritten analysis"


def test_local_service_delete_analysis_version_commits_for_other_connections(
    file_db_factory,
):
    """TASK-31942: the soft delete must be visible to a second connection."""
    db, db_path = file_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Report", content="Body text", media_type="article", keywords=[]
    )
    service = LocalMediaReadingService(db)
    saved = service.save_analysis_version(
        media_id, content="Body text", analysis_content="Doomed analysis"
    )

    assert service.delete_analysis_version(saved["uuid"]) is True

    assert db.get_connection().in_transaction is False
    rows = _versions_from_second_connection(db_path)
    deleted_row = next(row for row in rows if row["uuid"] == saved["uuid"])
    assert deleted_row["deleted"] == 1


def test_local_service_failed_analysis_save_rolls_back_and_raises(
    file_db_factory, monkeypatch
):
    """TASK-31942 AC#3: a mid-write failure leaves no partial version row.

    The Reader's ``_save_library_media_analysis`` only warns the user when
    the call *raises*, so the failure must propagate rather than return a
    half-written version.
    """
    db, db_path = file_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Report", content="Body text", media_type="article", keywords=[]
    )
    service = LocalMediaReadingService(db)
    before = _versions_from_second_connection(db_path)

    original_log_sync_event = type(db)._log_sync_event

    def exploding_log_sync_event(self, conn, entity, *args, **kwargs):
        if entity == "DocumentVersions":
            raise RuntimeError("sync log write failed")
        return original_log_sync_event(self, conn, entity, *args, **kwargs)

    monkeypatch.setattr(type(db), "_log_sync_event", exploding_log_sync_event)

    with pytest.raises(MediaDatabaseError, match="sync log write failed"):
        service.save_analysis_version(
            media_id, content="Body text", analysis_content="Never persisted"
        )

    assert db.get_connection().in_transaction is False
    assert _versions_from_second_connection(db_path) == before


def test_local_service_saves_direct_reading_item_with_content(memory_db_factory):
    db = memory_db_factory()
    service = LocalMediaReadingService(db)

    item = service.save_reading_item(
        url="https://example.com/local-direct",
        title="Local Direct",
        tags=["AI", "reading"],
        status="saved",
        content="Direct local reading body",
    )

    stored = db.get_media_by_url("https://example.com/local-direct")
    assert stored is not None
    assert item["id"] == stored["id"]
    assert item["title"] == "Local Direct"
    assert item["media_type"] == "article"
    assert item["url"] == "https://example.com/local-direct"
    assert item["is_read_it_later"] is True
    assert item["saved_at"] is not None
    assert db.get_media_read_it_later_state(stored["id"])["is_read_it_later"] is True


def test_local_service_saves_direct_reading_item_with_injected_scraper(
    memory_db_factory,
):
    db = memory_db_factory()
    calls = []

    def fake_scraper(url, *, custom_cookies=None):
        calls.append((url, custom_cookies))
        return {
            "url": url,
            "title": "Scraped Title",
            "content": "Scraped local reading body",
            "author": "Local Author",
            "keywords": ["scraped"],
        }

    service = LocalMediaReadingService(db, url_article_scraper=fake_scraper)

    item = service.save_reading_item(
        url="https://example.com/scraped",
        title="Caller Title",
        tags=["manual"],
    )

    stored = db.get_media_by_url("https://example.com/scraped")
    assert stored is not None
    assert calls == [("https://example.com/scraped", None)]
    assert item["id"] == stored["id"]
    assert item["title"] == "Caller Title"
    assert item["author"] == "Local Author"
    assert item["is_read_it_later"] is True


def test_local_service_direct_reading_item_archived_status_clears_saved_state(
    memory_db_factory,
):
    db = memory_db_factory()
    service = LocalMediaReadingService(db)

    saved = service.save_reading_item(
        url="https://example.com/status",
        title="Saved First",
        status="saved",
        content="Saved body",
    )
    archived = service.save_reading_item(
        url="https://example.com/status",
        title="Archived Next",
        status="archived",
        content="Archived body",
    )

    assert saved["is_read_it_later"] is True
    assert archived["id"] == saved["id"]
    assert archived["is_read_it_later"] is False
    assert db.get_media_read_it_later_state(archived["id"]) is None


def test_local_service_persists_reading_highlights(memory_db_factory):
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Highlighted",
        content="Important local content",
        media_type="article",
        keywords=[],
    )
    service = LocalMediaReadingService(db)

    created = service.create_highlight(
        media_id,
        quote="Important",
        start_offset=0,
        end_offset=9,
        color="yellow",
        note="review",
    )
    listed = service.list_highlights(media_id)
    updated = service.update_highlight(
        created["id"], color="blue", note="done", state="stale"
    )
    deleted = service.delete_highlight(created["id"])

    assert created["item_id"] == media_id
    assert created["quote"] == "Important"
    assert created["start_offset"] == 0
    assert created["end_offset"] == 9
    assert created["anchor_strategy"] == "fuzzy_quote"
    assert created["state"] == "active"
    assert listed == [created]
    assert updated["color"] == "blue"
    assert updated["note"] == "done"
    assert updated["state"] == "stale"
    assert deleted == {"success": True}
    assert service.list_highlights(media_id) == []


def test_scope_service_local_highlight_seam_persists_against_real_db(memory_db_factory):
    """Real-backend regression for the Library media viewer's highlights seam.

    The Library viewer (``LibraryMediaController._add_library_media_highlight``
    / ``_fetch_library_media_highlights`` /
    ``_delete_library_media_highlight``; wave-7 moved all three off
    ``LibraryScreen``) calls
    ``media_reading_scope_service.create_highlight``/``list_highlights``/
    ``delete_highlight`` with ``mode="local"`` -- the unprefixed scope
    methods, distinct from the ``reading_``-prefixed scope methods the Media
    hub uses (those historically dispatched leaf names only
    ``ServerMediaReadingService`` had and AttributeError'd against a local
    service; task-15768 fixed their dispatch to the unprefixed leaf contract,
    covered by ``Tests/Media/test_media_reading_scope_service.py``'s
    ``test_scope_service_reading_highlight_crud_reaches_real_local_service``).
    This test drives the Library seam through ``MediaReadingScopeService``
    against a real ``LocalMediaReadingService`` backed by a real in-memory
    ``MediaDatabase``, proving the UI's create/list/delete round-trip
    persists for real (a fake scope service could hide a signature/field-name
    mismatch that this test would catch).
    """
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Scoped Highlight",
        content="Reviewed local content",
        media_type="article",
        keywords=[],
    )
    local_service = LocalMediaReadingService(db)
    scope = MediaReadingScopeService(local_service=local_service, server_service=None)

    created = asyncio.run(
        scope.create_highlight(
            mode="local",
            item_id=media_id,
            quote="Reviewed",
            color="yellow",
            note="worth citing",
        )
    )
    listed = asyncio.run(scope.list_highlights(mode="local", item_id=media_id))
    deleted = asyncio.run(
        scope.delete_highlight(mode="local", highlight_id=created["id"])
    )

    assert created["item_id"] == media_id
    assert created["quote"] == "Reviewed"
    assert created["color"] == "yellow"
    assert created["note"] == "worth citing"
    assert listed == [created]
    assert deleted == {"success": True}
    assert asyncio.run(scope.list_highlights(mode="local", item_id=media_id)) == []


def test_local_service_persists_document_annotations(memory_db_factory):
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Annotated",
        content="Annotated local content",
        media_type="document",
        keywords=[],
    )
    service = LocalMediaReadingService(db)

    created = service.create_annotation(
        media_id,
        location="page:12",
        text="selected text",
        color="yellow",
        note="remember",
        annotation_type="highlight",
        chapter_title="Chapter 1",
        percentage=42.5,
    )
    listed = service.list_annotations(media_id)
    updated = service.update_annotation(
        media_id, created["id"], text="updated", color="blue", note="done"
    )
    deleted = service.delete_annotation(media_id, created["id"])
    after_delete = service.list_annotations(media_id)
    synced = service.sync_annotations(
        media_id,
        annotations=[
            {
                "location": "page:13",
                "text": "offline note",
                "annotation_type": "page_note",
            }
        ],
        client_ids=["client-1"],
    )

    assert created["id"].startswith("local-ann-")
    assert created["media_id"] == media_id
    assert created["location"] == "page:12"
    assert created["text"] == "selected text"
    assert created["color"] == "yellow"
    assert created["note"] == "remember"
    assert created["annotation_type"] == "highlight"
    assert created["chapter_title"] == "Chapter 1"
    assert created["percentage"] == 42.5
    assert listed["media_id"] == media_id
    assert listed["annotations"] == [created]
    assert listed["total_count"] == 1
    assert updated["text"] == "updated"
    assert updated["color"] == "blue"
    assert updated["note"] == "done"
    assert deleted == {}
    assert after_delete["total_count"] == 0
    assert synced["media_id"] == media_id
    assert synced["synced_count"] == 1
    assert synced["annotations"][0]["text"] == "offline note"
    assert synced["id_mapping"] == {"client-1": synced["annotations"][0]["id"]}


def test_local_service_builds_media_navigation_from_markdown_headings(
    memory_db_factory,
):
    db = memory_db_factory()
    content = (
        "# Opening\n"
        "Opening body.\n\n"
        "## First Beat\n"
        "Beat body.\n\n"
        "# Closing\n"
        "Closing body."
    )
    media_id, _, _ = db.add_media_with_keywords(
        title="Navigable",
        content=content,
        media_type="document",
        keywords=[],
    )
    service = LocalMediaReadingService(db)

    navigation = service.get_media_navigation(media_id, max_depth=1)
    beat_content = service.get_media_navigation_content(
        media_id,
        "heading-1",
        format="markdown",
        include_alternates=True,
    )

    assert navigation["media_id"] == media_id
    assert navigation["available"] is True
    assert navigation["source_order_used"] == ["local_markdown_headings"]
    assert [node["id"] for node in navigation["nodes"]] == [
        "heading-0",
        "heading-1",
        "heading-2",
    ]
    assert navigation["nodes"][0] == {
        "id": "heading-0",
        "parent_id": None,
        "level": 0,
        "title": "Opening",
        "order": 0,
        "path_label": "Opening",
        "target_type": "char_range",
        "target_start": 0,
        "target_end": content.index("# Closing"),
        "target_href": None,
        "source": "local_markdown_headings",
        "confidence": 1.0,
    }
    assert navigation["nodes"][1]["parent_id"] == "heading-0"
    assert navigation["nodes"][1]["level"] == 1
    assert navigation["nodes"][2]["parent_id"] is None
    assert navigation["stats"] == {
        "returned_node_count": 3,
        "node_count": 3,
        "max_depth": 1,
        "truncated": False,
    }
    assert beat_content["node_id"] == "heading-1"
    assert beat_content["title"] == "First Beat"
    assert beat_content["content_format"] == "markdown"
    assert beat_content["available_formats"] == ["markdown", "plain"]
    assert beat_content["content"] == "## First Beat\nBeat body."
    assert beat_content["alternate_content"] == {"plain": "First Beat\nBeat body."}
    assert beat_content["target"]["target_type"] == "char_range"


def test_local_service_builds_generated_media_navigation_from_chunks(memory_db_factory):
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Chunked",
        content="Alpha text.\n\nBeta text.",
        media_type="article",
        keywords=[],
        chunks=[
            {
                "text": "Alpha text.",
                "start_char": 0,
                "end_char": 11,
                "chunk_type": "section",
            },
            {
                "text": "Beta text.",
                "start_char": 13,
                "end_char": 23,
                "chunk_type": "section",
            },
        ],
    )
    service = LocalMediaReadingService(db)

    without_fallback = service.get_media_navigation(media_id)
    with_fallback = service.get_media_navigation(
        media_id, include_generated_fallback=True
    )

    assert without_fallback["available"] is False
    assert without_fallback["nodes"] == []
    assert with_fallback["available"] is True
    assert with_fallback["source_order_used"] == ["local_chunks"]
    assert [node["title"] for node in with_fallback["nodes"]] == [
        "Alpha text.",
        "Beta text.",
    ]
    assert [node["id"] for node in with_fallback["nodes"]] == ["chunk-0", "chunk-1"]


def test_local_service_persists_reading_digest_schedules(memory_db_factory):
    db = memory_db_factory()
    service = LocalMediaReadingService(db)

    created = service.create_reading_digest_schedule(
        name="Morning",
        cron="0 8 * * *",
        timezone="America/Los_Angeles",
        enabled=True,
        require_online=False,
        format="md",
        retention_days=14,
        filters={"status": ["saved"], "tags": ["research"]},
    )
    listed = service.list_reading_digest_schedules(limit=10, offset=0)
    detail = service.get_reading_digest_schedule(created["id"])
    updated = service.update_reading_digest_schedule(
        created["id"],
        name="Evening",
        cron="0 18 * * *",
        enabled=False,
        filters={"status": ["archived"]},
    )
    outputs = service.list_reading_digest_outputs(
        schedule_id=created["id"], limit=5, offset=0
    )
    deleted = service.delete_reading_digest_schedule(created["id"])
    after_delete = service.list_reading_digest_schedules()

    assert created["id"].startswith("local-digest-")
    assert created["name"] == "Morning"
    assert created["cron"] == "0 8 * * *"
    assert created["timezone"] == "America/Los_Angeles"
    assert created["enabled"] is True
    assert created["require_online"] is False
    assert created["format"] == "md"
    assert created["retention_days"] == 14
    assert created["filters"] == {"status": ["saved"], "tags": ["research"]}
    assert listed["items"] == [created]
    assert listed["total"] == 1
    assert detail == created
    assert updated["name"] == "Evening"
    assert updated["cron"] == "0 18 * * *"
    assert updated["enabled"] is False
    assert updated["filters"] == {"status": ["archived"]}
    assert outputs == {"items": [], "total": 0, "limit": 5, "offset": 0}
    assert deleted == {"ok": True, "id": created["id"]}
    assert after_delete["items"] == []


def test_local_service_runs_due_reading_digest_schedules(memory_db_factory):
    db = memory_db_factory()
    service = LocalMediaReadingService(db)
    media_id, _, _ = db.add_media_with_keywords(
        url="https://example.com/read",
        title="Saved Article",
        media_type="article",
        content="Saved article body. Second sentence.",
        keywords=["research"],
    )
    service.save_to_read_it_later(media_id)
    schedule = service.create_reading_digest_schedule(
        name="Morning",
        cron="0 8 * * *",
        timezone="UTC",
        filters={"status": ["saved"], "tags": ["research"]},
    )

    result = service.run_due_reading_digest_schedules(now="2026-04-25T08:00:00+00:00")
    duplicate = service.run_due_reading_digest_schedules(
        now="2026-04-25T08:00:30+00:00"
    )
    outputs = service.list_reading_digest_outputs(schedule_id=schedule["id"])

    assert result["executed_count"] == 1
    assert result["skipped_count"] == 0
    assert result["results"][0]["output"]["schedule_id"] == schedule["id"]
    assert "Saved Article" in result["results"][0]["output"]["content"]
    assert "https://example.com/read" in result["results"][0]["output"]["content"]
    assert result["results"][0]["output"]["metadata"]["item_count"] == 1
    assert duplicate["executed_count"] == 0
    assert duplicate["skipped_count"] == 1
    assert duplicate["results"][0]["reason"] == "already_executed_for_current_minute"
    assert outputs["total"] == 1


def test_local_service_persists_file_artifacts_and_reference_images(memory_db_factory):
    db = memory_db_factory()
    service = LocalMediaReadingService(db)

    created = service.create_file_artifact(
        file_type="reference_image",
        payload={
            "mime_type": "image/png",
            "width": 640,
            "height": 480,
            "alt": "Figure",
        },
        title="Figure 1",
        export={
            "format": "md",
            "content": "![Figure 1](local://figure-1.png)",
            "filename": "figure.md",
        },
        options={"persist": True},
    )
    detail = service.get_file_artifact(created["artifact"]["file_id"])
    reference_images = service.list_reference_images()
    exported = service.export_file_artifact(created["artifact"]["file_id"], format="md")
    deleted = service.delete_file_artifact(
        created["artifact"]["file_id"], hard=False, delete_file=False
    )
    after_delete = service.list_reference_images()
    purged = service.purge_file_artifacts()

    assert created["artifact"]["file_type"] == "reference_image"
    assert created["artifact"]["title"] == "Figure 1"
    assert detail["artifact"]["structured"]["alt"] == "Figure"
    assert reference_images["total"] == 1
    assert reference_images["items"][0]["file_id"] == created["artifact"]["file_id"]
    assert reference_images["items"][0]["mime_type"] == "image/png"
    assert exported["content"] == b"![Figure 1](local://figure-1.png)"
    assert exported["filename"] == "figure.md"
    assert deleted == {"success": True, "file_deleted": False}
    assert after_delete == {"items": [], "total": 0}
    assert purged == {"removed": 1, "files_deleted": 0}


@pytest.mark.bootstrap_profile
def test_local_service_processes_text_like_files_without_persisting(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()
    notes = tmp_path / "notes.txt"
    doc = tmp_path / "doc.md"
    code = tmp_path / "main.py"
    notes.write_text("Plain text body", encoding="utf-8")
    doc.write_text("# Heading\n\nDocument body", encoding="utf-8")
    code.write_text("print('hello')\n", encoding="utf-8")
    service = LocalMediaReadingService(db)

    plaintext = service.process_plaintext(
        file_paths=[str(notes)], perform_chunking=True, chunk_size=6, chunk_overlap=0
    )
    document = service.process_document(file_paths=[str(doc)])
    code_result = service.process_code(file_paths=[str(code)], chunk_method="lines")

    assert plaintext["processed_count"] == 1
    assert plaintext["results"][0]["media_type"] == "plaintext"
    assert plaintext["results"][0]["content"] == "Plain text body"
    # task 9 (chunking-engine-parity): _chunk_text now routes through the
    # engine (words method), so chunks are whole-word slices of the original
    # text instead of the legacy raw-char slices ("Plain ", "text b", "ody").
    assert [chunk["text"] for chunk in plaintext["results"][0]["chunks"]] == [
        "Plain text body",
    ]
    assert document["results"][0]["title"] == "doc.md"
    assert document["results"][0]["media_type"] == "document"
    assert code_result["results"][0]["media_type"] == "code"
    assert code_result["results"][0]["content"] == "print('hello')\n"
    assert service.list_media_items()["pagination"]["total_items"] == 0


@pytest.mark.bootstrap_profile
def test_local_service_processes_pdf_and_ebook_files_without_persisting(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\nPDF body text\n%%EOF")
    epub_path = tmp_path / "book.epub"
    with zipfile.ZipFile(epub_path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr(
            "OPS/chapter.xhtml",
            "<html><body><h1>Chapter</h1><p>EPUB body text</p></body></html>",
        )
    service = LocalMediaReadingService(db)

    pdf = service.process_pdf(
        file_paths=[str(pdf_path)], perform_chunking=True, chunk_size=8, chunk_overlap=0
    )
    ebook = service.process_ebook(file_paths=[str(epub_path)], perform_chunking=False)

    assert pdf["processed_count"] == 1
    assert pdf["results"][0]["media_type"] == "pdf"
    assert "PDF body text" in pdf["results"][0]["content"]
    # task 9 (chunking-engine-parity): engine (words method) yields one
    # whole-text chunk here instead of the legacy raw-char slices
    # ("PDF body", " text\n").
    assert [chunk["text"] for chunk in pdf["results"][0]["chunks"][:2]] == [
        "PDF body text",
    ]
    assert ebook["processed_count"] == 1
    assert ebook["results"][0]["media_type"] == "ebook"
    assert "Chapter" in ebook["results"][0]["content"]
    assert "EPUB body text" in ebook["results"][0]["content"]
    assert service.list_media_items()["pagination"]["total_items"] == 0


def test_local_service_processes_email_files_without_persisting(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()
    email_path = tmp_path / "message.eml"
    email_path.write_text(
        "From: sender@example.com\n"
        "To: reader@example.com\n"
        "Subject: Local Mail\n"
        "Date: Sat, 25 Apr 2026 08:00:00 +0000\n"
        "Content-Type: text/plain; charset=utf-8\n"
        "\n"
        "Email body text",
        encoding="utf-8",
    )
    service = LocalMediaReadingService(db)

    email = service.process_emails(file_paths=[str(email_path)], title="Inbox")

    assert email["processed_count"] == 1
    assert email["results"][0]["media_type"] == "email"
    assert email["results"][0]["title"] == "Local Mail"
    assert email["results"][0]["subject"] == "Local Mail"
    assert email["results"][0]["from"] == "sender@example.com"
    assert email["results"][0]["to"] == "reader@example.com"
    assert email["results"][0]["content"] == "Email body text"
    assert service.list_media_items()["pagination"]["total_items"] == 0


def test_local_service_processes_web_scraping_urls_without_persisting(
    memory_db_factory,
):
    db = memory_db_factory()
    calls = []

    def fake_scraper(url, *, custom_cookies=None):
        calls.append((url, custom_cookies))
        return {
            "url": url,
            "title": "Scraped Post",
            "content": "Scraped body",
            "author": "Web Author",
            "keywords": ["scraped"],
        }

    service = LocalMediaReadingService(db, url_article_scraper=fake_scraper)

    web = service.process_web_scraping(
        scrape_method="individual",
        url_input="https://example.com/post",
        mode="ephemeral",
        keywords="ai,reading",
    )

    assert calls == [("https://example.com/post", None)]
    assert web["status"] == "success"
    assert web["backend"] == "local"
    assert web["persisted"] is False
    assert web["count"] == 1
    assert web["results"][0]["url"] == "https://example.com/post"
    assert web["results"][0]["title"] == "Scraped Post"
    assert web["results"][0]["content"] == "Scraped body"
    assert service.list_media_items()["pagination"]["total_items"] == 0


def test_local_service_processes_audio_and_video_without_persisting(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()
    audio_path = tmp_path / "clip.mp3"
    video_path = tmp_path / "clip.mp4"
    audio_path.write_bytes(b"audio")
    video_path.write_bytes(b"video")
    calls = []

    class FakeAudioProcessor:
        def process_audio_files(self, **kwargs):
            calls.append(("audio", kwargs))
            return {
                "processed_count": 1,
                "errors_count": 0,
                "errors": [],
                "results": [
                    {
                        "status": "Success",
                        "input_ref": str(audio_path),
                        "media_type": "audio",
                        "content": "audio transcript",
                    }
                ],
            }

    class FakeVideoProcessor:
        def process_videos(self, **kwargs):
            calls.append(("video", kwargs))
            return {
                "processed_count": 1,
                "errors_count": 0,
                "errors": [],
                "results": [
                    {
                        "status": "Success",
                        "input_ref": str(video_path),
                        "media_type": "video",
                        "content": "video transcript",
                    }
                ],
            }

    service = LocalMediaReadingService(
        db,
        audio_processor_factory=FakeAudioProcessor,
        video_processor_factory=FakeVideoProcessor,
    )

    audio = service.process_audio(
        file_paths=[str(audio_path)],
        transcription_model="tiny",
        perform_analysis=False,
    )
    video = service.process_video(
        file_paths=[str(video_path)],
        transcription_model="tiny",
        perform_analysis=False,
    )

    assert audio["backend"] == "local"
    assert audio["persisted"] is False
    assert audio["results"][0]["backend"] == "local"
    assert audio["results"][0]["persisted"] is False
    assert video["backend"] == "local"
    assert video["persisted"] is False
    assert calls[0] == (
        "audio",
        {
            "inputs": [str(audio_path)],
            "transcription_model": "tiny",
            "perform_analysis": False,
        },
    )
    assert calls[1] == (
        "video",
        {
            "inputs": [str(video_path)],
            "download_video_flag": False,
            # (TASK-20973) The provenance threads explicitly to the video
            # processor; the service seam's default is fail-closed UNKNOWN.
            "url_provenance": UrlProvenance.UNKNOWN,
            "transcription_model": "tiny",
            "perform_analysis": False,
        },
    )
    assert service.list_media_items()["pagination"]["total_items"] == 0


@pytest.mark.asyncio
async def test_local_service_processes_mediawiki_dump_without_persisting(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()
    dump_path = tmp_path / "wiki.xml"
    dump_path.write_text(
        """
        <mediawiki>
          <page>
            <title>Main Page</title>
            <ns>0</ns>
            <revision><text>Main body</text></revision>
          </page>
          <page>
            <title>Talk Page</title>
            <ns>1</ns>
            <revision><text>Talk body</text></revision>
          </page>
        </mediawiki>
        """,
        encoding="utf-8",
    )
    service = LocalMediaReadingService(db)

    pages = [
        page
        async for page in service.process_mediawiki_dump(
            dump_file_path=str(dump_path),
            wiki_name="Demo",
            namespaces_str="0",
        )
    ]

    assert pages == [
        {
            "status": "Success",
            "backend": "local",
            "persisted": False,
            "wiki_name": "Demo",
            "title": "Main Page",
            "namespace": "0",
            "content": "Main body",
            "media_type": "mediawiki_dump",
            "input_ref": str(dump_path),
        }
    ]
    assert service.list_media_items()["pagination"]["total_items"] == 0


@pytest.mark.asyncio
async def test_local_service_ingests_mediawiki_dump_as_persisted_pages(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()
    dump_path = tmp_path / "wiki.xml"
    dump_path.write_text(
        """
        <mediawiki>
          <page>
            <title>Main Page</title>
            <ns>0</ns>
            <revision><text>Main body</text></revision>
          </page>
          <page>
            <title>Redirected</title>
            <ns>0</ns>
            <redirect title="Main Page" />
            <revision><text>#REDIRECT [[Main Page]]</text></revision>
          </page>
        </mediawiki>
        """,
        encoding="utf-8",
    )
    service = LocalMediaReadingService(db)

    events = [
        event
        async for event in service.ingest_mediawiki_dump(
            dump_file_path=str(dump_path),
            wiki_name="Demo Wiki",
            namespaces_str="0",
            keywords=["wiki"],
        )
    ]

    assert events[0]["status"] == "Success"
    assert events[0]["backend"] == "local"
    assert events[0]["persisted"] is True
    assert events[0]["title"] == "Main Page"
    assert events[0]["media_type"] == "mediawiki_page"
    assert events[0]["url"].startswith("mediawiki://Demo%20Wiki/")
    assert events[0]["media_id"]
    assert events[-1] == {
        "type": "summary",
        "status": "Success",
        "backend": "local",
        "persisted": True,
        "processed": 1,
        "failed": 0,
        "input_ref": str(dump_path),
        "media_type": "mediawiki_page",
        "wiki_name": "Demo Wiki",
    }

    listed = service.list_media_items(include_keywords=True)
    assert listed["pagination"]["total_items"] == 1
    assert listed["items"][0]["title"] == "Main Page"
    assert listed["items"][0]["type"] == "mediawiki_page"


def test_local_service_extracts_document_intelligence_from_local_content(
    memory_db_factory,
):
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Intelligence",
        content=(
            "# Introduction\n"
            "This local paper describes a useful offline result.\n\n"
            "![Architecture Diagram](https://example.com/figure.png)\n\n"
            "## Methods\n"
            "The method is deterministic and local.\n\n"
            "References\n"
            "Smith J. 2024. Local Paper. https://doi.org/10.1234/local. https://example.com/paper\n"
        ),
        media_type="document",
        keywords=[],
    )
    service = LocalMediaReadingService(db)

    outline = service.get_document_outline(media_id)
    figures = service.get_document_figures(media_id, min_size=80)
    references = service.get_document_references(media_id, search="Smith", limit=10)
    insights = service.generate_document_insights(
        media_id, categories=["summary"], max_content_length=5000
    )

    assert outline["media_id"] == media_id
    assert outline["has_outline"] is True
    assert outline["entries"] == [
        {"level": 1, "title": "Introduction", "page": 1},
        {"level": 2, "title": "Methods", "page": 1},
    ]
    assert figures["has_figures"] is True
    assert figures["total_count"] == 1
    assert figures["figures"][0]["id"] == "local-fig-1"
    assert figures["figures"][0]["width"] == 80
    assert figures["figures"][0]["height"] == 80
    assert figures["figures"][0]["caption"] == "Architecture Diagram"
    assert references["has_references"] is True
    assert references["returned_count"] == 1
    assert references["references"][0]["doi"] == "10.1234/local"
    assert references["references"][0]["url"] == "https://example.com/paper"
    assert insights["model_used"] == "local-extractive"
    assert insights["cached"] is False
    assert insights["insights"][0]["category"] == "summary"
    assert "offline result" in insights["insights"][0]["content"]


def test_local_service_persists_saved_searches_and_note_links(memory_db_factory):
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Keep", content="A", media_type="article", keywords=[]
    )
    service = LocalMediaReadingService(db)

    created = service.create_saved_search(
        name=" Morning ", query={"q": "ai"}, sort="updated_desc"
    )
    listed = service.list_saved_searches(limit=25, offset=0)
    updated = service.update_saved_search(
        created["id"], name="Updated", query={"q": "ml"}
    )
    linked = service.link_note(media_id, "note-1")
    links = service.list_note_links(media_id)
    unlinked = service.unlink_note(media_id, "note-1")
    deleted = service.delete_saved_search(created["id"])

    assert created["name"] == "Morning"
    assert created["query"] == {"q": "ai"}
    assert listed["items"][0]["id"] == created["id"]
    assert listed["total"] == 1
    assert updated["name"] == "Updated"
    assert updated["query"] == {"q": "ml"}
    assert updated["sort"] == "updated_desc"
    assert linked["item_id"] == media_id
    assert linked["note_id"] == "note-1"
    assert linked["created_at"] is not None
    assert links["links"] == [linked]
    assert unlinked == {"deleted": True, "item_id": media_id, "note_id": "note-1"}
    assert service.list_note_links(media_id)["links"] == []
    assert deleted == {"deleted": True, "id": created["id"]}


def test_local_service_exports_saved_reading_items(memory_db_factory):
    db = memory_db_factory()
    saved_id, _, _ = db.add_media_with_keywords(
        title="Saved",
        content="Saved text",
        media_type="article",
        url="https://example.com/saved",
        keywords=["ai"],
    )
    other_id, _, _ = db.add_media_with_keywords(
        title="Other",
        content="Other text",
        media_type="article",
        url="https://example.org/other",
        keywords=["ml"],
    )
    db.save_media_to_read_it_later(saved_id)
    service = LocalMediaReadingService(db)
    highlight = service.create_highlight(saved_id, quote="Saved", color="yellow")

    exported = service.export_reading_items(
        format="jsonl",
        include_metadata=True,
        include_text=True,
        include_highlights=True,
    )
    zip_export = service.export_reading_items(format="zip", include_metadata=False)

    rows = [
        json.loads(line) for line in exported["content"].decode("utf-8").splitlines()
    ]
    assert exported["content_type"] == "application/x-ndjson"
    assert exported["filename"].endswith(".jsonl")
    assert rows[0]["id"] == saved_id
    assert rows[0]["title"] == "Saved"
    assert rows[0]["status"] == "saved"
    assert rows[0]["text"] == "Saved text"
    assert rows[0]["highlights"] == [highlight]
    assert "metadata" in rows[0]
    assert all(row["id"] != other_id for row in rows)

    with zipfile.ZipFile(io.BytesIO(zip_export["content"]), "r") as archive:
        zipped_rows = [
            json.loads(line)
            for line in archive.read("reading_export.jsonl")
            .decode("utf-8")
            .splitlines()
        ]
    assert zip_export["content_type"] == "application/zip"
    assert zip_export["filename"].endswith(".zip")
    assert zipped_rows[0]["id"] == saved_id
    assert "metadata" not in zipped_rows[0]


def test_local_service_creates_durable_reading_archive_snapshot(memory_db_factory):
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Saved",
        content="Saved text",
        media_type="article",
        url="https://example.com/saved",
        keywords=["ai"],
    )
    service = LocalMediaReadingService(db)

    archive = service.create_reading_archive(
        media_id, format="md", source="text", title="Snapshot"
    )

    assert archive["output_id"] > 0
    assert archive["title"].startswith("Snapshot (archive ")
    assert archive["format"] == "md"
    assert archive["storage_path"].endswith(".md")
    assert archive["download_url"].startswith("local://reading-archives/")

    row = (
        db.get_connection()
        .execute(
            "SELECT * FROM local_reading_archives WHERE id = ?",
            (archive["output_id"],),
        )
        .fetchone()
    )
    assert row is not None
    assert row["item_id"] == media_id
    assert row["content"].startswith("# Snapshot\n")
    assert "Saved text" in row["content"]


def test_local_service_bulk_updates_reading_status_and_tags(memory_db_factory):
    db = memory_db_factory()
    first_id, _, _ = db.add_media_with_keywords(
        title="First",
        content="First text",
        media_type="article",
        keywords=["old"],
    )
    second_id, _, _ = db.add_media_with_keywords(
        title="Second",
        content="Second text",
        media_type="article",
        keywords=["old"],
    )
    service = LocalMediaReadingService(db)

    saved = service.bulk_update_reading_items(
        item_ids=[first_id, second_id, first_id],
        action="set_status",
        status="saved",
    )
    tagged = service.bulk_update_reading_items(
        item_ids=[first_id],
        action="replace_tags",
        tags=["AI", " research "],
    )

    assert saved == {
        "total": 2,
        "succeeded": 2,
        "failed": 0,
        "results": [
            {"item_id": first_id, "success": True, "error": None},
            {"item_id": second_id, "success": True, "error": None},
        ],
    }
    assert db.get_media_read_it_later_state(first_id)["is_read_it_later"] is True
    assert db.get_media_read_it_later_state(second_id)["is_read_it_later"] is True
    assert tagged["succeeded"] == 1
    assert db.fetch_keywords_for_media_batch([first_id])[first_id] == ["ai", "research"]
    archived = service.bulk_update_reading_items(
        item_ids=[first_id],
        action="set_status",
        status="archived",
    )
    assert archived["succeeded"] == 1
    assert db.get_media_read_it_later_state(first_id) is None
    assert db.get_media_read_it_later_state(second_id)["is_read_it_later"] is True


def test_local_service_generates_extractive_reading_summary(memory_db_factory):
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Long Read",
        content="First sentence explains the topic. Second sentence adds context. Third sentence has details.",
        media_type="article",
        url="https://example.com/long",
        keywords=[],
    )
    service = LocalMediaReadingService(db)

    summary = service.summarize_reading_item(media_id)

    assert summary["item_id"] == media_id
    assert summary["provider"] == "local-extractive"
    assert summary["model"] == "first-passages"
    assert summary["summary"].startswith("First sentence explains the topic.")
    assert summary["citations"] == [
        {
            "item_id": media_id,
            "url": "https://example.com/long",
            "canonical_url": "https://example.com/long",
            "title": "Long Read",
            "source": "reading",
        }
    ]
    assert summary["generated_at"] is not None


@pytest.mark.asyncio
async def test_local_service_generates_reading_tts_with_injected_generator(
    memory_db_factory,
):
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Listen",
        content="First sentence. Second sentence.",
        media_type="article",
        url="https://example.com/listen",
        keywords=[],
    )
    calls = []

    async def fake_tts_generator(**kwargs):
        calls.append(kwargs)
        return b"audio-bytes"

    service = LocalMediaReadingService(db, tts_audio_generator=fake_tts_generator)

    audio = await service.tts_reading_item(
        media_id,
        model="kokoro",
        voice="af_heart",
        response_format="wav",
        max_chars=15,
    )

    assert calls[0]["text"] == "First sentence."
    assert calls[0]["model"] == "kokoro"
    assert calls[0]["voice"] == "af_heart"
    assert audio == {
        "item_id": media_id,
        "content": b"audio-bytes",
        "content_type": "audio/wav",
        "content_disposition": f"attachment; filename=reading_tts_{media_id}.wav",
        "filename": f"reading_tts_{media_id}.wav",
    }


def test_local_service_executes_csv_reading_import_jobs(memory_db_factory, tmp_path):
    db = memory_db_factory()
    service = LocalMediaReadingService(db)
    import_path = tmp_path / "pocket.csv"
    import_path.write_text("title,url\nSaved,https://example.com\n", encoding="utf-8")

    submitted = service.import_reading_items(
        str(import_path), source="pocket", merge_tags=False
    )
    listed = service.list_reading_import_jobs(status="completed", limit=25, offset=0)
    detail = service.get_reading_import_job(submitted["job_id"])

    assert submitted["job_id"] == detail["job_id"]
    assert submitted["status"] == "completed"
    assert submitted["job_uuid"]
    assert listed["total"] == 1
    assert listed["jobs"][0]["job_id"] == submitted["job_id"]
    assert detail["status"] == "completed"
    assert detail["progress_percent"] == 100
    assert detail["progress_message"] == "Completed"
    assert detail["result"]["source"] == "pocket"
    assert detail["result"]["imported"] == 1


def test_local_service_executes_jsonl_reading_import_and_materializes_saved_items(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()
    service = LocalMediaReadingService(db)
    import_path = tmp_path / "reading.jsonl"
    import_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "title": "Saved A",
                        "url": "https://example.com/a",
                        "text": "Alpha body",
                        "tags": ["AI", "research"],
                        "status": "saved",
                    }
                ),
                json.dumps(
                    {
                        "title": "Saved B",
                        "url": "https://example.com/b",
                        "text": "Beta body",
                        "tags": ["notes"],
                        "status": "saved",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    submitted = service.import_reading_items(
        str(import_path), source="jsonl", merge_tags=True
    )
    detail = service.get_reading_import_job(submitted["job_id"])
    saved = service.search_media(read_it_later_only=True, limit=10)

    assert submitted["status"] == "completed"
    assert detail["status"] == "completed"
    assert detail["progress_percent"] == 100
    assert detail["result"] == {
        "source": "jsonl",
        "imported": 2,
        "updated": 0,
        "skipped": 0,
        "errors": [],
    }
    assert {item["title"] for item in saved["items"]} == {"Saved A", "Saved B"}
    first = db.get_media_by_url("https://example.com/a")
    assert first is not None
    assert first["content"] == "Alpha body"
    assert db.fetch_keywords_for_media_batch([first["id"]])[first["id"]] == [
        "ai",
        "research",
    ]
    assert db.get_media_read_it_later_state(first["id"])["is_read_it_later"] is True


def test_local_service_persists_ingestion_sources_and_sync_jobs(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()
    service = LocalMediaReadingService(db)
    source_path = tmp_path / "source"
    source_path.mkdir()

    created = service.create_ingestion_source(
        source_type="local_directory",
        sink_type="media",
        policy="canonical",
        config={"path": str(source_path)},
    )
    listed = service.list_ingestion_sources()
    detail = service.get_ingestion_source(created["id"])
    patched = service.patch_ingestion_source(
        created["id"], enabled=False, schedule_enabled=True
    )
    items = service.list_ingestion_source_items(created["id"])
    synced = service.trigger_ingestion_source_sync(created["id"])
    job = service.get_ingest_job(synced["job_id"])
    jobs = service.list_ingest_jobs(job["batch_id"])
    cancelled = service.cancel_ingest_job(job["id"], reason="user requested")
    deleted = service.delete_ingestion_source(created["id"])

    assert listed[0]["id"] == created["id"]
    assert detail["source_type"] == "local_directory"
    assert patched["enabled"] is False
    assert patched["schedule_enabled"] is True
    assert items == []
    assert synced["status"] == "completed"
    assert job["source_id"] == created["id"]
    assert job["status"] == "completed"
    assert job["result"]["scanned"] == 0
    assert jobs["jobs"][0]["id"] == job["id"]
    assert cancelled["success"] is False
    assert cancelled["status"] == "completed"
    assert deleted["deleted"] is True
    with pytest.raises(KeyError):
        service.get_ingestion_source(created["id"])


def test_local_service_syncs_local_directory_ingestion_source_items(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()
    service = LocalMediaReadingService(db)
    source_path = tmp_path / "source"
    nested_path = source_path / "nested"
    nested_path.mkdir(parents=True)
    (source_path / "alpha.md").write_text("# Alpha\n", encoding="utf-8")
    (nested_path / "beta.txt").write_text("Beta\n", encoding="utf-8")
    source = service.create_ingestion_source(
        source_type="local_directory",
        sink_type="media",
        policy="canonical",
        config={"path": str(source_path)},
    )

    synced = service.trigger_ingestion_source_sync(source["id"])
    job = service.get_ingest_job(synced["job_id"])
    items = service.list_ingestion_source_items(source["id"])

    assert synced["status"] == "completed"
    assert job["status"] == "completed"
    assert job["result"] == {
        "source_id": source["id"],
        "source_type": "local_directory",
        "scanned": 2,
        "created": 2,
        "updated": 0,
        "missing": 0,
        "errors": [],
    }
    assert {item["normalized_relative_path"] for item in items} == {
        "alpha.md",
        "nested/beta.txt",
    }
    assert {item["sync_status"] for item in items} == {"pending"}
    assert all(item["content_hash"] for item in items)
    detail = service.get_ingestion_source(source["id"])
    assert detail["active_job_id"] == str(job["id"])
    assert detail["last_sync_status"] == "completed"
    assert detail["last_sync_completed_at"] is not None


def test_local_service_uploads_archive_snapshot_into_source_items(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()
    service = LocalMediaReadingService(db)
    archive_path = tmp_path / "snapshot.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("alpha.md", "# Alpha\n")
        archive.writestr("nested/beta.txt", "Beta\n")
    source = service.create_ingestion_source(
        source_type="archive_snapshot",
        sink_type="media",
        policy="canonical",
        config={},
    )

    uploaded = service.upload_ingestion_source_archive(source["id"], str(archive_path))
    job = service.get_ingest_job(uploaded["job_id"])
    items = service.list_ingestion_source_items(source["id"])

    assert uploaded["status"] == "completed"
    assert uploaded["snapshot_status"] == "materialized"
    assert job["status"] == "completed"
    assert job["result"]["source_type"] == "archive_snapshot"
    assert job["result"]["scanned"] == 2
    assert {item["normalized_relative_path"] for item in items} == {
        "alpha.md",
        "nested/beta.txt",
    }
    assert {item["sync_status"] for item in items} == {"pending"}
    assert all(item["content_hash"] for item in items)


def test_local_service_syncs_git_repository_source_items(memory_db_factory, tmp_path):
    db = memory_db_factory()
    service = LocalMediaReadingService(db)
    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    (repo_path / ".git").mkdir()
    (repo_path / "README.md").write_text("# Repo\n", encoding="utf-8")
    (repo_path / "docs").mkdir()
    (repo_path / "docs" / "guide.txt").write_text("Guide\n", encoding="utf-8")
    source = service.create_ingestion_source(
        source_type="git_repository",
        sink_type="media",
        policy="canonical",
        config={"repo_url": str(repo_path)},
    )

    synced = service.trigger_ingestion_source_sync(source["id"])
    job = service.get_ingest_job(synced["job_id"])
    items = service.list_ingestion_source_items(source["id"])

    assert synced["status"] == "completed"
    assert job["status"] == "completed"
    assert job["result"]["source_type"] == "git_repository"
    assert job["result"]["scanned"] == 2
    assert {item["normalized_relative_path"] for item in items} == {
        "README.md",
        "docs/guide.txt",
    }
    assert all(".git" not in item["normalized_relative_path"] for item in items)


def test_local_service_reattaches_detached_ingestion_source_item(memory_db_factory):
    db = memory_db_factory()
    service = LocalMediaReadingService(db)
    source = service.create_ingestion_source(
        source_type="local_directory",
        sink_type="notes",
        policy="canonical",
        config={"path": "/tmp/source"},
    )
    now = db._get_current_utc_timestamp_str()
    with db.transaction() as conn:
        cursor = conn.execute(
            """
            INSERT INTO local_ingestion_source_items (
                source_id, normalized_relative_path, content_hash, sync_status,
                binding_json, present_in_source, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source["id"],
                "note.md",
                "old-hash",
                "conflict_detached",
                '{"note_id": "note-1", "current_version": 2}',
                1,
                now,
                now,
            ),
        )
        item_id = cursor.lastrowid

    reattached = service.reattach_ingestion_source_item(source["id"], item_id)

    assert reattached["id"] == item_id
    assert reattached["sync_status"] == "sync_managed"
    assert reattached["content_hash"] is None
    assert reattached["binding"]["note_id"] == "note-1"
    assert reattached["binding"]["sync_status"] == "sync_managed"


@pytest.mark.bootstrap_profile
def test_local_service_submit_ingest_jobs_executes_url_article_and_file_jobs(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()

    def fake_scraper(url, *, custom_cookies=None):
        return {
            "url": url,
            "title": "Remote Article",
            "author": "Grace",
            "content": "Remote article body",
            "date": "2026-04-25T00:00:00Z",
            "extraction_successful": True,
        }

    service = LocalMediaReadingService(db, url_article_scraper=fake_scraper)
    file_path = tmp_path / "doc.txt"
    file_path.write_text("text placeholder", encoding="utf-8")

    submitted = service.submit_ingest_jobs(
        media_type="article",
        urls=["https://example.com/a.txt"],
        file_paths=[str(file_path)],
        keywords=["paper"],
    )

    assert submitted["batch_id"].startswith("local-batch-")
    assert [job["source_kind"] for job in submitted["jobs"]] == ["url", "file"]
    assert service.get_ingest_job(submitted["jobs"][0]["id"])["status"] == "completed"
    assert service.get_ingest_job(submitted["jobs"][1]["id"])["status"] == "completed"


def test_local_service_executes_url_article_ingest_jobs_with_injected_scraper(
    memory_db_factory,
):
    db = memory_db_factory()
    calls = []

    def fake_scraper(url, *, custom_cookies=None):
        calls.append((url, custom_cookies))
        return {
            "url": url,
            "title": "Saved URL",
            "author": "Ada",
            "content": "URL article content",
            "summary": "URL summary",
            "date": "2026-04-25T00:00:00Z",
            "extraction_successful": True,
        }

    service = LocalMediaReadingService(db, url_article_scraper=fake_scraper)

    submitted = service.submit_ingest_jobs(
        media_type="article",
        urls=["https://example.com/article"],
        keywords=["Read Later"],
        custom_cookies=[{"name": "session", "value": "abc"}],
    )
    job = service.get_ingest_job(submitted["jobs"][0]["id"])
    media = db.get_media_by_url("https://example.com/article")

    assert calls == [
        ("https://example.com/article", [{"name": "session", "value": "abc"}])
    ]
    assert submitted["jobs"][0]["status"] == "completed"
    assert job["result"]["source_kind"] == "url"
    assert job["result"]["imported"] == 1
    assert job["result"]["media_id"] == media["id"]
    assert media["title"] == "Saved URL"
    assert media["content"] == "URL article content"
    assert db.fetch_keywords_for_media_batch([media["id"]])[media["id"]] == [
        "read later"
    ]


@pytest.mark.bootstrap_profile
def test_local_service_executes_url_file_download_ingest_jobs_with_injected_downloader(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()
    calls = []

    def fake_downloader(url, *, media_type, options):
        calls.append((url, media_type, options.get("keywords")))
        downloaded = tmp_path / "downloaded.txt"
        downloaded.write_text("Downloaded text body", encoding="utf-8")
        return {"path": str(downloaded), "cleanup": False}

    service = LocalMediaReadingService(db, url_file_downloader=fake_downloader)

    submitted = service.submit_ingest_jobs(
        media_type="plaintext",
        urls=["https://example.com/downloaded.txt"],
        keywords=["Download"],
    )
    job = service.get_ingest_job(submitted["jobs"][0]["id"])
    media = db.get_media_by_url("https://example.com/downloaded.txt")

    assert calls == [("https://example.com/downloaded.txt", "plaintext", ["Download"])]
    assert submitted["jobs"][0]["status"] == "completed"
    assert job["result"]["source_kind"] == "url"
    assert job["result"]["downloaded_path"] == str(tmp_path / "downloaded.txt")
    assert job["result"]["media_id"] == media["id"]
    assert media["url"] == "https://example.com/downloaded.txt"
    assert media["content"] == "Downloaded text body"
    assert db.fetch_keywords_for_media_batch([media["id"]])[media["id"]] == ["download"]


@pytest.mark.asyncio
async def test_local_service_default_url_scraper_is_safe_from_async_scope(
    memory_db_factory, monkeypatch
):
    from tldw_chatbook.Web_Scraping import Article_Extractor_Lib

    db = memory_db_factory()

    def fake_scrape_article_sync(url, *, custom_cookies=None):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "scrape_article_sync was called inside the active event loop"
            )
        return {
            "url": url,
            "title": "Async Safe URL",
            "author": "Ada",
            "content": "Async safe URL article content",
            "extraction_successful": True,
        }

    monkeypatch.setattr(
        Article_Extractor_Lib, "scrape_article_sync", fake_scrape_article_sync
    )
    service = LocalMediaReadingService(db)

    submitted = service.submit_ingest_jobs(
        media_type="article",
        urls=["https://example.com/async-safe"],
    )
    media = db.get_media_by_url("https://example.com/async-safe")

    assert submitted["jobs"][0]["status"] == "completed"
    assert media["title"] == "Async Safe URL"


@pytest.mark.bootstrap_profile
def test_local_service_executes_local_file_ingest_jobs(memory_db_factory, tmp_path):
    db = memory_db_factory()
    service = LocalMediaReadingService(db)
    file_path = tmp_path / "note.txt"
    file_path.write_text("Standalone file body", encoding="utf-8")

    submitted = service.submit_ingest_jobs(
        media_type="plaintext",
        file_paths=[str(file_path)],
        keywords=["Offline"],
    )
    job = service.get_ingest_job(submitted["jobs"][0]["id"])
    media = db.get_media_by_url(f"file://{file_path.absolute()}")

    assert submitted["jobs"][0]["status"] == "completed"
    assert job["status"] == "completed"
    assert job["result"]["source_kind"] == "file"
    assert job["result"]["imported"] == 1
    assert job["result"]["media_id"] == media["id"]
    assert media["title"] == "note"
    assert media["content"] == "Standalone file body"
    assert db.fetch_keywords_for_media_batch([media["id"]])[media["id"]] == ["offline"]


@pytest.mark.bootstrap_profile
def test_local_service_dispatches_completed_ingest_job_notifications(
    memory_db_factory, tmp_path
):
    db = memory_db_factory()
    dispatcher = RecordingNotificationDispatcher()
    notify = object()
    service = LocalMediaReadingService(
        db,
        notification_dispatcher=dispatcher,
        notify=notify,
    )
    file_path = tmp_path / "notify.txt"
    file_path.write_text("Notification body", encoding="utf-8")

    submitted = service.submit_ingest_jobs(
        media_type="plaintext",
        file_paths=[str(file_path)],
    )
    job = submitted["jobs"][0]

    assert job["status"] == "completed"
    assert dispatcher.calls == [
        {
            "notify": notify,
            "category": "media_ingestion",
            "title": "Media ingestion job completed",
            "message": "Completed",
            "severity": "information",
            "source_backend": "local",
            "source_entity_kind": "media_ingest_job",
            "source_entity_id": str(job["id"]),
            "payload": {
                "job_id": job["id"],
                "batch_id": job["batch_id"],
                "source_id": None,
                "job_type": "media_ingest",
                "media_type": "plaintext",
                "source_kind": "file",
                "status": "completed",
                "result": job["result"],
                "error_message": None,
            },
        }
    ]


def test_local_service_dispatches_cancelled_ingest_job_notifications(memory_db_factory):
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Needs Reprocess",
        content="Body",
        media_type="article",
        keywords=[],
    )
    dispatcher = RecordingNotificationDispatcher()
    notify = object()
    service = LocalMediaReadingService(
        db,
        notification_dispatcher=dispatcher,
        notify=notify,
    )
    queued = service.reprocess_media(media_id)

    cancelled = service.cancel_ingest_job(queued["job_id"], reason="user requested")
    job = service.get_ingest_job(queued["job_id"])

    assert cancelled["success"] is True
    assert cancelled["status"] == "cancelled"
    assert dispatcher.calls == [
        {
            "notify": notify,
            "category": "media_ingestion",
            "title": "Media ingestion job cancelled",
            "message": "Cancelled",
            "severity": "warning",
            "source_backend": "local",
            "source_entity_kind": "media_ingest_job",
            "source_entity_id": str(queued["job_id"]),
            "payload": {
                "job_id": queued["job_id"],
                "batch_id": job["batch_id"],
                "source_id": None,
                "job_type": "media_reprocess",
                "media_type": "media",
                "source_kind": "media",
                "status": "cancelled",
                "result": {},
                "error_message": None,
            },
        }
    ]


# ---------------------------------------------------------------------------
# Library query seams (task-1337 plan Task 2)
# ---------------------------------------------------------------------------


def _set_media_timestamps(db, media_id, last_modified):
    # Media sync triggers require version to increment by exactly 1 per UPDATE.
    db.execute_query(
        "UPDATE Media SET last_modified = ?, version = version + 1 WHERE id = ?",
        (last_modified, media_id),
    )


def _seed_active_media(
    db,
    *,
    title,
    content=None,
    keywords=None,
    media_type="article",
    author="author",
    last_modified="2026-01-01 00:00:00",
):
    # add_media_with_keywords dedups on identical content, so default to a
    # title-derived body to keep every seeded row distinct.
    media_id, media_uuid, _ = db.add_media_with_keywords(
        title=title,
        media_type=media_type,
        content=content if content is not None else f"body for {title}",
        keywords=keywords or [],
        author=author,
    )
    assert media_id is not None, f"seed for {title!r} collided with existing media"
    _set_media_timestamps(db, media_id, last_modified)
    return media_id, media_uuid


def _walk_values(node):
    if isinstance(node, dict):
        for value in node.values():
            yield from _walk_values(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _walk_values(value)
    else:
        yield node


def test_library_media_page_lists_active_only_with_stable_order(memory_db_factory):
    db = memory_db_factory()
    first_id, _ = _seed_active_media(
        db, title="First", last_modified="2026-01-01 00:00:00"
    )
    second_id, _ = _seed_active_media(
        db, title="Second", last_modified="2026-01-03 00:00:00"
    )
    third_id, _ = _seed_active_media(
        db, title="Third", last_modified="2026-01-02 00:00:00"
    )
    deleted_id, _ = _seed_active_media(
        db, title="Deleted", last_modified="2026-01-04 00:00:00"
    )
    trashed_id, _ = _seed_active_media(
        db, title="Trashed", last_modified="2026-01-05 00:00:00"
    )
    db.soft_delete_media(deleted_id)
    db.mark_as_trash(trashed_id)

    service = LocalMediaReadingService(db)
    page_one = service.list_library_media(limit=2, offset=0)

    assert page_one["total"] == 3
    assert page_one["limit"] == 2
    assert page_one["offset"] == 0
    assert [item["id"] for item in page_one["items"]] == [second_id, third_id]

    page_two = service.list_library_media(limit=2, offset=2)
    assert page_two["total"] == 3
    assert [item["id"] for item in page_two["items"]] == [first_id]

    beyond = service.list_library_media(limit=10, offset=50)
    assert beyond["total"] == 3
    assert beyond["items"] == []


def test_library_media_page_projection_is_safe_and_bounded(memory_db_factory):
    db = memory_db_factory()
    media_id, media_uuid = _seed_active_media(
        db,
        title="Projected",
        content="secret body " * 100,
        keywords=["alpha", "beta"],
    )
    db.execute_query(
        "UPDATE Media SET vector_embedding = ?, version = version + 1 WHERE id = ?",
        (b"\x00\x01\x02\x03" * 256, media_id),
    )

    service = LocalMediaReadingService(db)
    payload = service.list_library_media(limit=10, offset=0)
    item = payload["items"][0]

    assert item["uuid"] == media_uuid
    assert item["title"] == "Projected"
    assert len(item["preview"]) <= 241
    assert item["keywords"] == ["alpha", "beta"]
    assert item["keyword_total"] == 2
    assert item["keywords_truncated"] is False
    for forbidden in ("content", "vector_embedding", "url", "path", "file_path"):
        assert forbidden not in item
    assert all(
        not isinstance(value, (bytes, bytearray)) for value in _walk_values(payload)
    )


def test_library_media_page_keywords_capped_with_exact_total(memory_db_factory):
    db = memory_db_factory()
    keywords = [f"kw{index:02d}" for index in range(25)]
    _seed_active_media(db, title="Keyword heavy", keywords=keywords)

    service = LocalMediaReadingService(db)
    item = service.list_library_media(limit=10, offset=0)["items"][0]

    assert len(item["keywords"]) == 20
    assert item["keyword_total"] == 25
    assert item["keywords_truncated"] is True


def test_library_media_search_exact_title_first_and_distinct_total(memory_db_factory):
    db = memory_db_factory()
    exact_id, _ = _seed_active_media(
        db,
        title="Quarterly",
        content="nothing relevant here",
        keywords=["quarterly", "quarterly-finance"],
        last_modified="2026-01-01 00:00:00",
    )
    content_id, _ = _seed_active_media(
        db,
        title="Other",
        content="a quarterly deep dive",
        last_modified="2026-02-01 00:00:00",
    )

    service = LocalMediaReadingService(db)
    payload = service.search_library_media(query="quarterly", limit=10, offset=0)

    # The exact-title item has two keyword hits but must be counted once.
    assert payload["total"] == 2
    assert [item["id"] for item in payload["items"]] == [exact_id, content_id]
    exact_item, content_item = payload["items"]
    assert "title" in exact_item["matched_fields"]
    assert "keywords" in exact_item["matched_fields"]
    assert "quarterly" in exact_item["matched_keywords"]
    assert "quarterly-finance" in exact_item["matched_keywords"]
    assert "content" in content_item["matched_fields"]


def test_library_media_search_treats_wildcards_and_operators_literally(
    memory_db_factory,
):
    db = memory_db_factory()
    target_id, _ = _seed_active_media(db, title="100% ready_now", content="plain")
    _seed_active_media(db, title="readyXnow decoy", content="plain decoy body")

    service = LocalMediaReadingService(db)
    percent = service.search_library_media(query="100%", limit=10, offset=0)
    assert [item["id"] for item in percent["items"]] == [target_id]

    underscore = service.search_library_media(query="ready_now", limit=10, offset=0)
    assert [item["id"] for item in underscore["items"]] == [target_id]

    # FTS operator syntax in the raw query must never raise or change semantics.
    for hostile in ('"unclosed', "ready OR", "AND )(", "ready*", "NEAR/1"):
        result = service.search_library_media(query=hostile, limit=10, offset=0)
        assert isinstance(result["total"], int)
        assert isinstance(result["items"], list)


def test_library_media_search_matches_quotes_in_content(memory_db_factory):
    db = memory_db_factory()
    media_id, _ = _seed_active_media(db, title="Quotes", content="it's a test body")

    service = LocalMediaReadingService(db)
    payload = service.search_library_media(query="it's", limit=10, offset=0)
    assert payload["total"] == 1
    assert payload["items"][0]["id"] == media_id


def test_library_media_detail_windows_text_and_hides_blobs(memory_db_factory):
    db = memory_db_factory()
    content = "abcdef" * 900  # 5400 chars
    media_id, media_uuid = _seed_active_media(
        db, title="Long read", content=content, media_type="document"
    )
    db.execute_query(
        "UPDATE Media SET vector_embedding = ?, version = version + 1 WHERE id = ?",
        (b"\xff" * 1024, media_id),
    )

    service = LocalMediaReadingService(db)
    detail = service.get_library_media_text(media_uuid, start=1200, max_chars=2000)

    assert detail is not None
    assert detail["uuid"] == media_uuid
    assert detail["title"] == "Long read"
    assert detail["media_type"] == "document"
    assert detail["total_chars"] == len(content)
    assert detail["start"] == 1200
    assert detail["returned_chars"] == 2000
    assert detail["has_more"] is True
    assert detail["text"] == content[1200:3200]
    for forbidden in ("content", "vector_embedding", "url", "path", "file_path"):
        assert forbidden not in detail
    assert all(
        not isinstance(value, (bytes, bytearray)) for value in _walk_values(detail)
    )

    tail = service.get_library_media_text(media_uuid, start=5000, max_chars=2000)
    assert tail["text"] == content[5000:]
    assert tail["returned_chars"] == len(content) - 5000
    assert tail["has_more"] is False


def test_library_media_detail_returns_none_for_missing_uuid(memory_db_factory):
    db = memory_db_factory()
    service = LocalMediaReadingService(db)
    assert (
        service.get_library_media_text("no-such-uuid", start=0, max_chars=100) is None
    )


def test_library_media_detail_read_runs_inside_transaction(memory_db_factory):
    db = memory_db_factory()
    _, media_uuid = _seed_active_media(db, title="Transactional", content="body")
    conn = db.get_connection()
    conn.commit()
    observed: list[bool] = []

    def record_transaction_state(sql: str) -> None:
        if "FROM Media" in sql and "AS total_chars" in sql:
            observed.append(conn.in_transaction)

    conn.set_trace_callback(record_transaction_state)
    try:
        assert db.get_library_media_text(media_uuid, start=0, max_chars=20) is not None
    finally:
        conn.set_trace_callback(None)

    assert observed == [True]


# ---------------------------------------------------------------------------
# task-4022 (review round 2, I1b): the trash-restore fix
# (Client_Media_DB_v2.add_media_with_keywords) made restoring a trashed
# match opt-in (``restore_trashed=True``). ``_materialize_reading_import_row``
# guards its OWN existing-check on the url leg only
# (``db.get_media_by_url(url)``, which excludes trashed rows by default),
# but its fallback ``add_media_with_keywords`` call can still match a
# trashed row via the content-hash leg (a different url, identical bytes).
# Since this caller never passes ``restore_trashed=True``, that match must
# stay untouched -- not silently resurrected. Real file-backed
# ``MediaDatabase`` (not ``memory_db_factory``'s ``:memory:`` instance),
# per this programme's DB-layer testing requirement.
# ---------------------------------------------------------------------------


def test_reading_import_content_hash_match_does_not_resurrect_trashed_row(tmp_path):
    db_path = tmp_path / "reading_import.sqlite"
    db = Database(db_path=str(db_path), client_id="reading_import_test")
    service = LocalMediaReadingService(db)

    content = "identical body text, different saved url"
    media_id, _, _ = db.add_media_with_keywords(
        title="Saved A",
        media_type="article",
        content=content,
        keywords=["kept"],
        url="https://example.com/a",
    )
    assert db.mark_as_trash(media_id) is True

    import_path = tmp_path / "reading.jsonl"
    import_path.write_text(
        json.dumps(
            {
                # A DIFFERENT url -- the url-leg existing-check
                # (get_media_by_url) will find nothing, so this falls
                # through to add_media_with_keywords, which then matches
                # the trashed row via the content-hash fallback leg.
                "title": "Saved A (re-saved)",
                "url": "https://example.com/a-mirror",
                "text": content,
                "tags": ["new-tag"],
                "status": "saved",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = service.import_reading_items(str(import_path), source="jsonl")
    assert result["status"] == "completed"
    assert result["result"]["skipped"] == 1, result["result"]
    assert result["result"]["imported"] == 0
    assert result["result"]["updated"] == 0

    row = db.get_media_by_id(media_id, include_trash=True)
    assert row["is_trash"] == 1, "content-hash match must not resurrect a trashed row"
    assert row["url"] == "https://example.com/a"
    # No second row was created for the mirror url either.
    cursor = db.execute_query("SELECT COUNT(*) FROM Media")
    assert cursor.fetchone()[0] == 1
    db.close_connection()


# ---------------------------------------------------------------------------
# task-4026: ``save_reading_item`` is an explicit user action naming one
# exact URL ("save this for me"), so re-saving something previously moved
# to Trash is an explicit restore decision -- the ONE reading-service
# caller that opts into ``restore_trashed=True`` (mirroring the Library
# ingest writer, ``persist_parsed_media``). Without the opt-in the DB
# layer now skips trashed matches even with ``overwrite=True`` (the
# task-4026 contract), which would leave this action failing with
# "did not produce a media record" and no remedy. Real file-backed
# ``MediaDatabase`` per this programme's DB-layer testing requirement.
# ---------------------------------------------------------------------------


def test_save_reading_item_restores_trashed_match(tmp_path):
    db_path = tmp_path / "save_reading_item.sqlite"
    db = Database(db_path=str(db_path), client_id="save_reading_item_test")
    service = LocalMediaReadingService(db)

    url = "https://example.com/saved-then-trashed"
    media_id, _, _ = db.add_media_with_keywords(
        title="Saved once",
        media_type="article",
        content="the first saved body",
        keywords=["kept"],
        url=url,
    )
    assert db.mark_as_trash(media_id) is True

    # Content supplied -> no scraping. The user is explicitly re-saving
    # the same URL with fresh content.
    detail = service.save_reading_item(
        url=url,
        title="Saved again",
        content="the freshly saved body",
        status="saved",
    )

    assert int(detail["id"]) == media_id, (
        "re-saving a trashed URL must restore the SAME row, not fail or fork"
    )
    row = db.get_media_by_id(media_id, include_trash=True)
    assert row["is_trash"] == 0, "explicit re-save must restore the trashed row"
    assert row["trash_date"] is None
    assert row["content"] == "the freshly saved body"
    assert detail.get("is_read_it_later") is True
    cursor = db.execute_query("SELECT COUNT(*) FROM Media")
    assert cursor.fetchone()[0] == 1
    db.close_connection()


def test_local_reading_export_refuses_filters_it_cannot_honour(memory_db_factory):
    """(TASK-32893) An unhonoured filter must not masquerade as an empty export.

    ``status=['archived']`` and ``favorite=True`` both used to set ``rows = []``
    and return a perfectly well-formed, completely empty export -- the same
    bytes the user would get if they genuinely had nothing saved.
    """
    db = memory_db_factory()
    saved_id, _, _ = db.add_media_with_keywords(
        title="Saved",
        content="Saved text",
        media_type="article",
        url="https://example.com/saved",
        keywords=["ai"],
    )
    db.save_media_to_read_it_later(saved_id)
    service = LocalMediaReadingService(db)

    with pytest.raises(ValueError, match="only holds 'saved'"):
        service.export_reading_items(status=["archived"])
    with pytest.raises(ValueError, match="favorite"):
        service.export_reading_items(favorite=True)

    # The supported shape still exports, so the refusal is not a blanket veto.
    exported = service.export_reading_items(status=["saved"], favorite=False)
    assert exported["content"].strip(), "the honourable export still produces rows"


def test_local_reading_export_refuses_a_domain_filter_it_can_only_half_apply(
    memory_db_factory,
):
    """(TASK-32893) The domain filter runs in Python AFTER a paged query.

    With a full page it can only have seen part of the scope, so the export it
    produces is truncated by an unknown amount and says nothing about it.
    """
    db = memory_db_factory()
    for index in range(3):
        media_id, _, _ = db.add_media_with_keywords(
            title=f"Item {index}",
            content=f"Body {index}",
            media_type="article",
            url=f"https://example.com/{index}",
            keywords=[],
        )
        db.save_media_to_read_it_later(media_id)
    service = LocalMediaReadingService(db)

    with pytest.raises(ValueError, match="domain filter"):
        service.export_reading_items(domain="example.com", size=2)

    # A page that is NOT full has seen the whole scope, so it still exports.
    exported = service.export_reading_items(domain="example.com", size=50)
    rows = [
        json.loads(line) for line in exported["content"].decode("utf-8").splitlines()
    ]
    assert len(rows) == 3


def test_a_full_but_final_page_still_exports_with_a_domain_filter(memory_db_factory):
    """A full page is only truncated when the search's ``total`` says so.

    The refusal used to trip on ``len(rows) == page_size`` alone, so an export
    whose scope happened to be an exact multiple of the page size -- the plain
    case being ``size`` chosen to equal the number of saved items -- was
    refused even though the page had already seen every row there is.
    """
    db = memory_db_factory()
    for index in range(2):
        media_id, _, _ = db.add_media_with_keywords(
            title=f"Item {index}",
            content=f"Body {index}",
            media_type="article",
            url=f"https://example.com/{index}",
            keywords=[],
        )
        db.save_media_to_read_it_later(media_id)
    service = LocalMediaReadingService(db)

    # Exactly two saved items and a page size of two: full, and also final.
    exported = service.export_reading_items(domain="example.com", size=2)
    rows = [
        json.loads(line) for line in exported["content"].decode("utf-8").splitlines()
    ]
    assert len(rows) == 2, "a page that reached the end of the scope is complete"


def test_local_reading_export_fails_rather_than_dropping_an_items_body(
    memory_db_factory, monkeypatch
):
    """(TASK-32893) A per-item detail failure used to be swallowed.

    ``_local_export_detail_row`` returned the bare search row, so the item was
    written into the export WITHOUT its text/clean-html/notes and nothing in
    the artifact said so.
    """
    db = memory_db_factory()
    media_id, _, _ = db.add_media_with_keywords(
        title="Saved",
        content="The body that must not vanish",
        media_type="article",
        url="https://example.com/saved",
        keywords=[],
    )
    db.save_media_to_read_it_later(media_id)
    service = LocalMediaReadingService(db)

    def _boom(_media_id):
        raise RuntimeError("detail read failed")

    monkeypatch.setattr(service, "get_media_detail", _boom)

    with pytest.raises(ValueError, match="without its body content"):
        service.export_reading_items(include_text=True)


class _BareConnectionDB:
    """Only the two seams `_purge_expired_reading_digest_outputs` touches.

    Deliberately not a real `MediaDatabase`: the recovery-profile gate blocks
    constructing one in a clean worktree, and the purge's defect is pure SQL
    shape, so a bare connection pins it without the gate.
    """

    def __init__(self, connection):
        self._connection = connection

    def get_connection(self):
        return self._connection

    @contextmanager
    def transaction(self):
        try:
            yield self._connection
            self._connection.commit()
        except BaseException:
            self._connection.rollback()
            raise


def test_digest_retention_purge_survives_more_rows_than_sqlite_variables():
    """Retention must not wedge once one schedule outgrows the variable limit.

    The purge built a single `DELETE ... WHERE id IN (...)` from every expired
    id. Past `SQLITE_MAX_VARIABLE_NUMBER` that raises `OperationalError`, and
    because nothing is then deleted the next run hits the same wall: the
    schedule is permanently wedged and its output table never shrinks again.
    """
    from datetime import datetime, timezone

    with closing(sqlite3.connect(":memory:")) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute(
            "CREATE TABLE local_reading_digest_outputs ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, schedule_id TEXT NOT NULL,"
            " created_at TEXT NOT NULL)"
        )
        over_limit = connection.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER) + 10
        connection.executemany(
            "INSERT INTO local_reading_digest_outputs (schedule_id, created_at)"
            " VALUES (?, ?)",
            [("sched-1", "2020-01-01T00:00:00+00:00") for _ in range(over_limit)],
        )
        connection.commit()
        service = LocalMediaReadingService(_BareConnectionDB(connection))

        service._purge_expired_reading_digest_outputs(
            {"id": "sched-1", "retention_days": 1},
            run_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )

        remaining = connection.execute(
            "SELECT COUNT(*) FROM local_reading_digest_outputs"
        ).fetchone()[0]
        assert remaining == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,provider,internal_model,fmt,mime,speed",
    [
        ("tts-1", "openai", "openai_official_tts-1", "mp3", "audio/mpeg", None),
        ("tts-1-hd", "openai", "openai_official_tts-1-hd", "wav", "audio/wav", 1.5),
        ("kokoro", "kokoro", "local_kokoro_default_onnx", "opus", "audio/opus", None),
        (
            "chatterbox",
            "chatterbox",
            "local_chatterbox_default",
            "flac",
            "audio/flac",
            0.75,
        ),
        ("alltalk", "alltalk", "alltalk_default", "aac", "audio/aac", None),
        (
            "higgs",
            "higgs",
            "local_higgs_default",
            "pcm",
            "application/octet-stream",
            2.0,
        ),
        (
            "elevenlabs_custom",
            "elevenlabs",
            "elevenlabs_elevenlabs_custom",
            "wav",
            "audio/wav",
            None,
        ),
        ("custom_model", "openai", "custom_model", "wav", "audio/wav", None),
    ],
)
async def test_shared_local_speech_routes_both_entrypoints(
    memory_db_factory, monkeypatch, model, provider, internal_model, fmt, mime, speed
):
    from tldw_chatbook import TTS
    from tldw_chatbook.Audio_Services_Interop.local_audio_services_service import (
        LocalAudioServicesService,
    )

    class BoundSpeech:
        def __init__(self):
            self.calls = []
            self.fail = False

        async def generate_audio_stream(self, request, model_id):
            self.calls.append(
                (
                    request.input,
                    request.model,
                    model_id,
                    request.voice,
                    request.response_format,
                    request.speed,
                    request.stream,
                )
            )
            yield b"first "
            if self.fail:
                raise RuntimeError("speech failed")
            yield bytearray(b"second")

    service = BoundSpeech()

    async def get_bound_service():
        return service

    monkeypatch.setitem(vars(TTS), "get_tts_service", get_bound_service)
    db = memory_db_factory()
    text = "Read me aloud."
    media_id, _, _ = db.add_media_with_keywords(
        title="Listen", content=text, media_type="article", keywords=[]
    )
    reader = LocalMediaReadingService(db)
    audio = LocalAudioServicesService()
    options = {
        "model": model,
        "voice": "voice_A",
        "response_format": fmt,
        "stream": False,
    }
    if speed is not None:
        options["speed"] = speed
    spoken = await audio.create_audio_speech({"input": text, **options})
    reading = await reader.tts_reading_item(media_id, **options)

    assert (
        service.calls
        == [(text, model, internal_model, "voice_A", fmt, speed or 1.0, False)] * 2
    )
    assert spoken["content"] == reading["content"] == b"first second"
    assert spoken["content_type"] == reading["content_type"] == mime
    assert spoken["provider"] == provider
    assert (await audio.get_tts_history_entry(spoken["history_id"]))[
        "content"
    ] == spoken["content"]
    assert reading["filename"] == f"reading_tts_{media_id}.{fmt}"
    assert (
        reading["content_disposition"] == f"attachment; filename={reading['filename']}"
    )

    service.fail = True
    with pytest.raises(RuntimeError, match="speech failed"):
        await audio.create_audio_speech({"input": text, **options})
    with pytest.raises(RuntimeError, match="speech failed"):
        await reader.tts_reading_item(media_id, **options)
    assert (await audio.list_tts_history())["total"] == 1


def test_shared_local_speech_mime_lookup_keeps_synthesis_runtime_lazy():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from tldw_chatbook.TTS.local_speech import speech_content_type\n"
            "assert speech_content_type('unknown') == 'application/octet-stream'\n"
            "assert 'tldw_chatbook.TTS.TTS_Generation' not in sys.modules\n"
            "assert 'tldw_chatbook.TTS.TTS_Backends' not in sys.modules\n",
        ],
        check=True,
    )
