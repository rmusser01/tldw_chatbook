"""A request given to a named agent stays the agent's through a Chatbook."""

import json
import shutil
import zipfile

import pytest

from Tests.Chatbooks.test_chatbook_thinking_round_trip import (
    _create_export,
    _import,
    _rewrite_export,
)
from tldw_chatbook.Chat.message_metadata import MessageMetadata
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

MEMBER = "content/conversations/conversation_delegated-chat.json"


@pytest.fixture
def exported(tmp_path, chachanotes_template_db):
    path = tmp_path / "source.db"
    shutil.copyfile(chachanotes_template_db, path)
    db = CharactersRAGDB(path, "source")
    db.add_conversation(
        {"id": "delegated-chat", "root_id": "delegated-chat", "title": "Delegated"}
    )
    parent = None
    for index, (text, metadata) in enumerate(
        [
            ("my own question", None),
            (
                "the agent's task",
                MessageMetadata(
                    origin="queued_delegation",
                    delegated_run_id="local-run",
                    delegated_agent="bug-hunter",
                ),
            ),
        ]
    ):
        parent = db.add_message(
            {
                "conversation_id": "delegated-chat",
                "parent_message_id": parent,
                "sender": "user",
                "content": text,
                "timestamp": f"2026-08-26T00:00:0{index}+00:00",
                "metadata_json": metadata.to_json() if metadata else None,
            }
        )
    db.set_conversation_active_leaf("delegated-chat", parent)
    db.close_connection()
    archive, (success, message) = _create_export(
        tmp_path, {"ChaChaNotes": str(path)}, "delegated-chat"
    )
    assert success, message
    return archive


def _destination(tmp_path, template):
    path = tmp_path / "destination.db"
    shutil.copyfile(template, path)
    return path


def test_the_mark_survives_without_the_run(tmp_path, chachanotes_template_db, exported):
    with zipfile.ZipFile(exported) as archive:
        raw = archive.read(MEMBER).decode()
    assert "local-run" not in raw
    own, delegated = json.loads(raw)["messages"]
    assert "delegated_to" not in own and delegated["delegated_to"] == "bug-hunter"

    path = _destination(tmp_path, chachanotes_template_db)
    success, message, status = _import(exported, path, tmp_path)
    assert success and status.failed_items == 0, message
    db = CharactersRAGDB(path, "check")
    try:
        chat = db.get_conversation_by_name("Delegated")[0]["id"]
        rows = db.execute_query(
            "SELECT metadata_json FROM messages WHERE conversation_id=? ORDER BY timestamp",
            (chat,),
        ).fetchall()
    finally:
        db.close_connection()
    assert rows[0][0] is None
    assert MessageMetadata.from_json(rows[1][0]) == MessageMetadata(
        origin="queued_delegation", delegated_agent="bug-hunter"
    )


@pytest.mark.parametrize("bad", [None, 3, "x" * 65])
def test_an_invalid_mark_is_refused(tmp_path, chachanotes_template_db, exported, bad):
    archive = _rewrite_export(
        exported, tmp_path / "bad.zip",
        lambda chat: chat["messages"][1].update(delegated_to=bad),
    )
    path = _destination(tmp_path, chachanotes_template_db)
    _success, _message, status = _import(archive, path, tmp_path)
    assert status.failed_items == 1
