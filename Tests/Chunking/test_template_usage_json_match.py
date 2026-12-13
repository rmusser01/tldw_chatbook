"""TASK-19645: both template-usage readers match ``Media.chunking_config``
structurally.

``ChunkingInteropService.get_documents_using_template`` used to match the
stored JSON as text (``chunking_config LIKE '%"template": "<name>"%'``) while
``get_template_statistics`` grouped by ``json_extract(chunking_config,
'$.template')``. The text match depended on ``json.dumps``' default
separators and ASCII-escaping, treated ``_``/``%`` in a name as wildcards,
ignored ASCII case, counted a nested ``template`` key, and crashed on a
matching non-JSON row -- so the two readers disagreed about which documents
use a template. These tests run the real service against real SQLite rows.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List

import pytest

from tldw_chatbook.Chunking.chunking_interop_library import ChunkingInteropService
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase


@pytest.fixture()
def media_db(tmp_path: Path) -> Iterator[MediaDatabase]:
    db = MediaDatabase(str(tmp_path / "usage.db"), client_id="test-19645")
    yield db
    db.close_connection()


@pytest.fixture()
def service(media_db: MediaDatabase) -> ChunkingInteropService:
    return ChunkingInteropService(media_db)


def _add_media(db: MediaDatabase, label: str, chunking_config: str) -> int:
    """Insert one live media row and store ``chunking_config`` verbatim."""
    media_id, _, _ = db.add_media_with_keywords(
        title=f"doc-{label}",
        media_type="plaintext",
        content=f"body of {label}",
        keywords=None,
    )
    assert media_id is not None
    # The Media sync-validation trigger requires version+1 and a fresh
    # last_modified on UPDATE (same shape as the ingest writer's UPDATE).
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    with db.transaction() as conn:
        conn.execute(
            "UPDATE Media SET chunking_config = ?, last_modified = ?, "
            "version = version + 1 WHERE id = ?",
            (chunking_config, now, media_id),
        )
    return media_id


def _ids(service: ChunkingInteropService, name: str) -> List[int]:
    return sorted(doc["id"] for doc in service.get_documents_using_template(name))


def _most_used(service: ChunkingInteropService) -> Dict[str, int]:
    stats = service.get_template_statistics()
    return {row["template"]: row["count"] for row in stats["most_used_templates"]}


def test_whitespace_and_key_order_do_not_change_the_match(media_db, service):
    """AC 2: the same config spelled three ways is one template usage."""
    default = _add_media(
        media_db, "default", json.dumps({"template": "general", "chunk_size": 3})
    )
    compact_reordered = _add_media(
        media_db,
        "compact",
        json.dumps({"chunk_size": 3, "template": "general"}, separators=(",", ":")),
    )
    spaced = _add_media(media_db, "spaced", '{ "template" :  "general" , "x": 1 }')
    pretty = _add_media(
        media_db,
        "pretty",
        json.dumps({"method": "words", "template": "general"}, indent=2),
    )

    assert _ids(service, "general") == sorted(
        [default, compact_reordered, spaced, pretty]
    )
    assert _most_used(service) == {"general": 4}


def test_a_name_never_matches_a_different_template(media_db, service):
    """AC 2: ``general`` is not ``general_v2`` (either way), ``a`` is not
    ``ab``, ``_``/``%`` are not wildcards, and names are case-sensitive
    (``ChunkingTemplates.name`` has no NOCASE collation)."""
    general = _add_media(media_db, "general", json.dumps({"template": "general"}))
    general_v2 = _add_media(media_db, "v2", json.dumps({"template": "general_v2"}))
    short = _add_media(media_db, "a", json.dumps({"template": "a"}))
    longer = _add_media(media_db, "ab", json.dumps({"template": "ab"}))
    upper = _add_media(media_db, "upper", json.dumps({"template": "General"}))

    assert _ids(service, "general") == [general]
    assert _ids(service, "general_v2") == [general_v2]
    assert _ids(service, "a") == [short]
    assert _ids(service, "ab") == [longer]
    assert _ids(service, "General") == [upper]
    # LIKE metacharacters in the asked-for name are literal characters.
    assert _ids(service, "gener_l") == []
    assert _ids(service, "gen%") == []
    assert _ids(service, "%") == []


def test_only_the_top_level_template_key_counts(media_db, service):
    """A nested ``template`` key is not the item's template (the statistics
    reader reads ``$.template`` only, so the usage reader must too)."""
    top = _add_media(media_db, "top", json.dumps({"template": "general"}))
    _add_media(media_db, "nested", json.dumps({"options": {"template": "general"}}))
    _add_media(media_db, "auto-plan", json.dumps({"mode": "auto", "auto_tier": "plan"}))

    assert _ids(service, "general") == [top]
    assert _most_used(service) == {"general": 1}


def test_ascii_escaped_name_matches_its_decoded_name(media_db, service):
    """``json.dumps`` default escaping stores ``\\u00dc``; it is the same name."""
    name = "Übersicht"
    escaped = _add_media(media_db, "escaped", json.dumps({"template": name}))
    raw = _add_media(
        media_db, "raw", json.dumps({"template": name}, ensure_ascii=False)
    )
    assert "\\u00dc" in json.dumps({"template": name})

    assert _ids(service, name) == sorted([escaped, raw])
    assert _most_used(service) == {name: 2}


def test_non_json_config_row_is_skipped_by_both_readers(media_db, service):
    """A row whose ``chunking_config`` is not JSON is no template's usage and
    must not break either reader for the valid rows beside it. (SQLite's
    ``json_extract`` raises ``malformed JSON`` on such a row; the statistics
    reader used to swallow that into all-zero statistics.)"""
    valid = _add_media(media_db, "valid", json.dumps({"template": "general"}))
    _add_media(media_db, "broken", 'not json: "template": "general"')
    _add_media(media_db, "truncated", '{"template": "general"')

    assert _ids(service, "general") == [valid]
    stats = service.get_template_statistics()
    assert stats["configured_documents"] == 3
    assert stats["most_used_templates"] == [{"template": "general", "count": 1}]


def test_rows_without_a_template_never_take_a_top_five_slot(media_db, service):
    """Rows with no top-level ``template`` (an auto plan row, a method-only
    config, a non-JSON row) group as NULL. That group used to be ranked inside
    SQL's ``LIMIT 5`` and dropped in Python afterwards, so a NULL group larger
    than the named ones left four templates in the top five."""
    for count, name in enumerate(["t1", "t2", "t3", "t4", "t5"], start=1):
        for copy in range(count):
            _add_media(media_db, f"{name}-{copy}", json.dumps({"template": name}))
    no_template = [
        json.dumps({"mode": "auto", "auto_tier": "plan"}),
        json.dumps({"method": "words", "chunk_size": 3}),
        "{not json",
    ]
    for index, config in enumerate(no_template * 3):
        _add_media(media_db, f"none-{index}", config)

    stats = service.get_template_statistics()
    assert stats["configured_documents"] == 15 + 9
    assert stats["most_used_templates"] == [
        {"template": name, "count": count}
        for name, count in [("t5", 5), ("t4", 4), ("t3", 3), ("t2", 2), ("t1", 1)]
    ]


def test_both_readers_agree_on_every_stored_shape(media_db, service):
    """AC 1/3: for each name the statistics reader counts, the usage reader
    returns exactly that many documents, across every spelling above."""
    configs = [
        json.dumps({"template": "alpha"}),
        json.dumps({"template": "alpha"}, separators=(",", ":")),
        json.dumps({"chunk_size": 9, "template": "beta"}, indent=1),
        json.dumps({"mode": "auto", "auto_tier": "template", "template": "beta"}),
        json.dumps({"template": "beta_2"}),
        json.dumps({"template": "Ünï"}),
        json.dumps({"nested": {"template": "alpha"}}),
        "{not json",
    ]
    for index, config in enumerate(configs):
        _add_media(media_db, f"row{index}", config)

    counted = _most_used(service)
    assert counted == {"alpha": 2, "beta": 2, "beta_2": 1, "Ünï": 1}
    for name, count in counted.items():
        assert len(_ids(service, name)) == count, name
