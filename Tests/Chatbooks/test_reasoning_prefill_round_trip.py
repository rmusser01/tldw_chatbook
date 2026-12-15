"""Lossless Chatbook pin exchange excludes readable archive surfaces."""

import json
import shutil
import zipfile

import pytest
from loguru import logger

from Tests.Chatbooks.test_chatbook_thinking_round_trip import (
    _create_export,
    _import,
    _rewrite_export,
    _source_graph,
)
from tldw_chatbook.Chatbooks.chatbook_importer import ChatbookImporter
from tldw_chatbook.Chatbooks.conflict_resolver import ConflictResolution
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB


@pytest.mark.bootstrap_profile
def test_chatbook_pin_round_trip(tmp_path, chachanotes_template_db):
    paths, cid, _ = _source_graph(tmp_path, chachanotes_template_db)
    source = CharactersRAGDB(paths["ChaChaNotes"], "pin-source")
    pin = {"version": 1, "text": "  CHATBOOK-PIN-CANARY\n", "enabled": False}
    source.update_conversation(
        cid,
        {"metadata": json.dumps({"reasoning_prefill": pin})},
        expected_version=source.get_conversation_by_id(cid)["version"],
    )
    source.close_connection()
    archive, result = _create_export(tmp_path, paths, cid)
    assert result[0], result[1]
    with zipfile.ZipFile(archive) as handle:
        assert "CHATBOOK-PIN-CANARY" not in handle.read("README.md").decode()
        assert "CHATBOOK-PIN-CANARY" not in handle.read("manifest.json").decode()
    target_path = tmp_path / "target.db"
    shutil.copyfile(chachanotes_template_db, target_path)
    records = []
    sink = logger.add(
        records.append,
        format="{message}",
        filter=lambda record: (
            record["function"] == "_import_conversations_with_database"
        ),
    )
    try:
        success, message, status = _import(archive, target_path, tmp_path)
    finally:
        logger.remove(sink)
    assert success, message
    assert records
    for private_value in ("CHATBOOK-PIN-CANARY", "Thinking graph", cid, str(tmp_path)):
        assert private_value not in "".join(records)
    assert status.failed_items == 0
    target = CharactersRAGDB(target_path, "pin-target")
    try:
        row = (
            target.get_connection()
            .execute(
                "SELECT metadata FROM conversations WHERE title LIKE '%Thinking graph%'"
            )
            .fetchone()
        )
        assert json.loads(row["metadata"])["reasoning_prefill"] == pin
    finally:
        target.close_connection()


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("as_object", [True, False], ids=["object", "json"])
def test_chatbook_replace_imports_only_owned_pin_metadata(
    tmp_path, chachanotes_template_db, as_object
):
    paths, cid, _ = _source_graph(tmp_path, chachanotes_template_db)
    archive, result = _create_export(tmp_path, paths, cid)
    assert result[0], result[1]
    pin = {"version": 1, "text": "  Private input\n", "enabled": False}
    metadata = {"reasoning_prefill": pin, "pinned_response_prefill": "unrelated"}
    incoming = _rewrite_export(
        archive,
        tmp_path / "replacement.zip",
        lambda row: row.update(
            metadata=metadata if as_object else json.dumps(metadata)
        ),
    )
    importer = ChatbookImporter(paths)
    importer.temp_dir = tmp_path / "imports"
    importer.temp_dir.mkdir()
    success, message = importer.import_chatbook(
        incoming, conflict_resolution=ConflictResolution.REPLACE, prefix_imported=False
    )
    target = CharactersRAGDB(paths["ChaChaNotes"], "pin-target")
    try:
        active = target.get_conversation_by_name("Thinking graph", archive_scope="all")
        assert len(active) == 1, message
        assert active[0]["id"] != cid
        assert success, message
        imported = target.get_conversation_by_id(active[0]["id"])
        assert json.loads(imported["metadata"]) == {
            "reasoning_prefill": pin,
            "reasoning_prefill_configured_version": 1,
        }
    finally:
        target.close_connection()


@pytest.mark.bootstrap_profile
def test_invalid_chatbook_pin_is_rejected_before_import(
    tmp_path, chachanotes_template_db
):
    paths, cid, _ = _source_graph(tmp_path, chachanotes_template_db)
    archive, result = _create_export(tmp_path, paths, cid)
    assert result[0], result[1]
    pin = {"version": 99, "text": "INVALID-PIN-CANARY", "enabled": True}
    invalid = _rewrite_export(
        archive,
        tmp_path / "invalid.zip",
        lambda row: row.update(metadata=json.dumps({"reasoning_prefill": pin})),
    )
    target_path = tmp_path / "unchanged.db"
    shutil.copyfile(chachanotes_template_db, target_path)
    success, message, status = _import(invalid, target_path, tmp_path)
    assert not success
    assert status.failed_items == 1
    assert "INVALID-PIN-CANARY" not in message + str(status.errors)
    target = CharactersRAGDB(target_path, "pin-rejection")
    try:
        assert (
            not target.get_connection()
            .execute("SELECT 1 FROM conversations WHERE title LIKE '%Thinking graph%'")
            .fetchone()
        )
    finally:
        target.close_connection()
