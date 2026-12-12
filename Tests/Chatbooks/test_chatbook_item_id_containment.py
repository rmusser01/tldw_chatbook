"""A chatbook character or media item id cannot read a file outside its bundle.

TASK-46457: ``ChatbookImporter`` built the character and media file paths from
the manifest item id with no check -- ``character_{id}.json``,
``media_{id}.json`` and ``media_{id}.txt`` -- while the conversation and
kept-briefing fallbacks run the same kind of id-built name through
``validate_filename``. An id is bundle text, so a crafted id such as
``x/../../../../<somewhere>/card`` walked out of the extraction directory and
the importer read that local file into the user's character or media
database (found while auditing TASK-46240's note path fix).

The fixed ``character_`` / ``media_`` prefix keeps an absolute or rooted id
from forming an absolute path, so the escape is a ``..`` walk: with ``/``
everywhere, and also with ``\\`` on Windows. On POSIX the walk needs the
``character_x`` directory to exist, so each crafted bundle carries it as a
directory member, as an attacker's bundle would.

Real ZIPs through the real ``ChatbookImporter.import_chatbook`` into real
file-backed SQLite. Each bundle also holds one legitimate item of the same
type: only the crafted item may be refused.

A path that stays inside the bundle can still be no file: a directory, or on
Windows a device name such as ``CONIN$``, which ``validate_filename`` accepts
and which ``exists()`` in any directory (PR #4157's review). Every reader
checks ``is_file()``; the tests use directories, so no test opens a device.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import zipfile
from pathlib import Path

import pytest

from Tests.Chatbooks.factories import ContentItemFactory, ManifestFactory
from Tests.Chatbooks.test_chatbook_canvas_round_trip import _seed_canvas_graph
from tldw_chatbook.Canvas.archive import CanvasArchiveValidationError
from tldw_chatbook.Chatbooks.chatbook_creator import ChatbookCreator
from tldw_chatbook.Chatbooks.chatbook_importer import ChatbookImporter, ImportStatus
from tldw_chatbook.Chatbooks.chatbook_models import (
    ChatbookManifest,
    ChatbookVersion,
    ContentType,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

# ``bootstrap_profile``: the importer resolves its private temp root through
# ``get_user_data_dir()`` at construction (the sibling round-trip files carry
# the same marker for the same reason).
pytestmark = [pytest.mark.integration, pytest.mark.bootstrap_profile]

SECRET_MARKER = "TASK-46457 outside-the-bundle secret 4b81d2"

SEPARATORS = [
    pytest.param("/", id="forward_slash"),
    pytest.param(
        "\\",
        id="backslash",
        marks=pytest.mark.skipif(
            os.name != "nt", reason="a backslash is a separator only on Windows"
        ),
    ),
]


def _db_paths(root: Path) -> dict[str, str]:
    root.mkdir()
    return {
        "ChaChaNotes": str(root / "ChaChaNotes.db"),
        "Media": str(root / "Client_Media_DB.db"),
        "Prompts": str(root / "Prompts_DB.db"),
    }


def _crafted_id(separator: str, depth: int, target: str) -> str:
    """``x`` + ``depth`` parent steps + ``target``, joined by ``separator``.

    The importer prefixes the id (``character_x``), so ``depth`` steps from
    that prefix directory land ``depth - 1`` levels above the item directory.
    """
    parts = ["x", *[".."] * depth, *Path(target).parts]
    return separator.join(parts)


def _stem_from(base: Path, file: Path) -> str:
    if Path(base).drive != file.drive:
        pytest.skip("the profile temp root and tmp_path are on different drives")
    return os.path.relpath(file.with_suffix(""), base)


def _path_forms(path: Path) -> set[str]:
    """``path`` as plain text, as a ``repr`` writes it, and with ``/``."""
    resolved = Path(path).resolve()
    text = str(resolved)
    return {text, text.replace("\\", "\\\\"), resolved.as_posix()}


def _character_card(name: str, description: str) -> str:
    return json.dumps(
        {
            "spec": "chara_card_v2",
            "spec_version": "2.0",
            "data": {
                "name": name,
                "description": description,
                "personality": "",
                "scenario": "",
                "first_mes": "Hello",
                "mes_example": "",
            },
        }
    )


def _media_metadata(title: str, url: str, content: str = "") -> str:
    return json.dumps(
        {
            "id": 7,
            "title": title,
            "media_type": "document",
            "url": url,
            "author": "Test",
            "content": content,
            "metadata": {"media_keywords": []},
        }
    )


def _write_bundle(
    path: Path,
    content_type: ContentType,
    good_id: str,
    crafted_id: str,
    members: dict[str, str],
) -> None:
    items = [
        ContentItemFactory.create(content_type, item_id=good_id, title="Good", tags=[]),
        ContentItemFactory.create(
            content_type, item_id=crafted_id, title="Crafted", tags=[]
        ),
    ]
    manifest = ManifestFactory.create(
        name="Item id containment", content_items=items, version=ChatbookVersion.V1
    ).to_dict()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        for name, payload in members.items():
            archive.writestr(name, payload)


def _rows(db_path: str, query: str) -> list[tuple]:
    connection = sqlite3.connect(db_path)
    try:
        return [tuple(row) for row in connection.execute(query).fetchall()]
    finally:
        connection.close()


def _assert_only_the_crafted_item_was_refused(
    ok: bool,
    message: str,
    status: ImportStatus,
    content_type: ContentType,
    crafted_id: str,
) -> None:
    assert ok is True, message
    result = status.result_for(content_type)
    assert (result.successful, result.failed) == (1, 1), status.to_dict()
    assert any(crafted_id in error for error in status.errors), status.errors
    for reported in [message, *status.errors, *status.warnings]:
        assert SECRET_MARKER not in reported, reported


@pytest.mark.parametrize("separator", SEPARATORS)
def test_a_character_id_cannot_read_a_card_outside_the_bundle(tmp_path, separator):
    secret = tmp_path / "outside" / "card.json"
    secret.parent.mkdir()
    secret.write_text(_character_card("Crafted Card", SECRET_MARKER), encoding="utf-8")
    db_paths = _db_paths(tmp_path / "dest")
    importer = ChatbookImporter(db_paths)
    crafted = _crafted_id(separator, 4, _stem_from(importer.temp_dir, secret))
    # Negative control: from an extraction directory the crafted name really
    # is the secret, so a pass is the importer refusing it.
    probe = importer.temp_dir / "import_probe" / "content" / "characters"
    assert (probe / f"character_{crafted}.json").resolve() == secret.resolve()

    bundle = tmp_path / "crafted.zip"
    _write_bundle(
        bundle,
        ContentType.CHARACTER,
        "good",
        crafted,
        {
            "content/characters/character_good.json": _character_card(
                "Good Card", "A card inside the bundle"
            ),
            "content/characters/character_x/": "",
        },
    )
    status = ImportStatus()
    ok, message = importer.import_chatbook(bundle, import_status=status)

    rows = _rows(
        db_paths["ChaChaNotes"], "SELECT name, description FROM character_cards"
    )
    assert not any(SECRET_MARKER in (row[1] or "") for row in rows), rows
    names = {row[0] for row in rows}
    assert "Good Card" in names and "Crafted Card" not in names, rows
    _assert_only_the_crafted_item_was_refused(
        ok, message, status, ContentType.CHARACTER, crafted
    )


@pytest.mark.parametrize("separator", SEPARATORS)
def test_a_media_id_cannot_read_metadata_outside_the_bundle(tmp_path, separator):
    secret = tmp_path / "outside" / "meta.json"
    secret.parent.mkdir()
    secret.write_text(
        _media_metadata("Crafted Media", "https://example.com/crafted", SECRET_MARKER),
        encoding="utf-8",
    )
    db_paths = _db_paths(tmp_path / "dest")
    importer = ChatbookImporter(db_paths)
    crafted = _crafted_id(separator, 5, _stem_from(importer.temp_dir, secret))
    probe = importer.temp_dir / "import_probe" / "content" / "media" / "metadata"
    assert (probe / f"media_{crafted}.json").resolve() == secret.resolve()

    bundle = tmp_path / "crafted.zip"
    _write_bundle(
        bundle,
        ContentType.MEDIA,
        "7",
        crafted,
        {
            "content/media/metadata/media_7.json": _media_metadata(
                "Good Media", "https://example.com/good"
            ),
            "content/media/media_7.txt": "Good media text",
            "content/media/metadata/media_x/": "",
        },
    )
    status = ImportStatus()
    ok, message = importer.import_chatbook(bundle, import_status=status)

    rows = _rows(db_paths["Media"], "SELECT title, content FROM Media")
    assert not any(SECRET_MARKER in (row[1] or "") for row in rows), rows
    assert rows == [("Good Media", "Good media text")], rows
    _assert_only_the_crafted_item_was_refused(
        ok, message, status, ContentType.MEDIA, crafted
    )


@pytest.mark.parametrize("separator", SEPARATORS)
def test_a_media_id_cannot_read_content_text_outside_the_bundle(tmp_path, separator):
    """The ``.txt`` path sits one directory higher than the metadata path, so
    one id can pair metadata INSIDE the bundle with text OUTSIDE it: here a
    file in the importer's temp root, beside the extraction directory."""
    db_paths = _db_paths(tmp_path / "dest")
    importer = ChatbookImporter(db_paths)
    outside_dir = importer.temp_dir / "outside-46457"
    secret = outside_dir / "secret.txt"
    outside_dir.mkdir()
    try:
        secret.write_text(SECRET_MARKER, encoding="utf-8")
        target = _stem_from(importer.temp_dir, secret)
        crafted = _crafted_id(separator, 4, target)
        extract_probe = importer.temp_dir / "import_probe"
        media_probe = extract_probe / "content" / "media"
        assert (media_probe / f"media_{crafted}.txt").resolve() == secret.resolve()
        inside_metadata = (media_probe / "metadata" / f"media_{crafted}.json").resolve()
        assert inside_metadata == (extract_probe / f"{target}.json").resolve()

        bundle = tmp_path / "crafted.zip"
        _write_bundle(
            bundle,
            ContentType.MEDIA,
            "7",
            crafted,
            {
                "content/media/metadata/media_7.json": _media_metadata(
                    "Good Media", "https://example.com/good"
                ),
                "content/media/media_7.txt": "Good media text",
                # The crafted item's metadata, inside the bundle.
                f"{Path(target).as_posix()}.json": _media_metadata(
                    "Crafted Media", "https://example.com/crafted"
                ),
                "content/media/media_x/": "",
                "content/media/metadata/media_x/": "",
            },
        )
        status = ImportStatus()
        ok, message = importer.import_chatbook(bundle, import_status=status)
    finally:
        shutil.rmtree(outside_dir, ignore_errors=True)

    rows = _rows(db_paths["Media"], "SELECT title, content FROM Media")
    assert not any(SECRET_MARKER in (row[1] or "") for row in rows), rows
    assert rows == [("Good Media", "Good media text")], rows
    _assert_only_the_crafted_item_was_refused(
        ok, message, status, ContentType.MEDIA, crafted
    )


# Each row: the bundle's items (type, id, manifest file_path or None for the
# default), its members (a name ending in ``/`` is a directory), the
# (successful, failed) counts expected, and the warning expected, if any.
_NON_FILE_ROWS = [
    pytest.param(
        [(ContentType.CHARACTER, "good", None), (ContentType.CHARACTER, "dir", None)],
        {
            "content/characters/character_good.json": _character_card(
                "Good Card", "A card inside the bundle"
            ),
            "content/characters/character_dir.json/": "",
        },
        ContentType.CHARACTER,
        (1, 1),
        "Character file not found: character_dir.json",
        id="character_card",
    ),
    pytest.param(
        [(ContentType.MEDIA, "7", None), (ContentType.MEDIA, "8", None)],
        {
            "content/media/metadata/media_7.json": _media_metadata(
                "Good Media", "https://example.com/good"
            ),
            "content/media/media_7.txt": "Good media text",
            "content/media/metadata/media_8.json/": "",
        },
        ContentType.MEDIA,
        (1, 1),
        "Media metadata file not found: media_8.json",
        id="media_metadata",
    ),
    pytest.param(
        [(ContentType.MEDIA, "7", None)],
        {
            "content/media/metadata/media_7.json": _media_metadata(
                "Good Media", "https://example.com/good"
            ),
            "content/media/media_7.txt/": "",
        },
        ContentType.MEDIA,
        (1, 0),
        None,
        id="media_text",
    ),
    pytest.param(
        [
            (
                ContentType.CONVERSATION,
                "dir",
                "content/conversations/conversation_dir.json",
            )
        ],
        {"content/conversations/conversation_dir.json/": ""},
        ContentType.CONVERSATION,
        (0, 1),
        "Conversation file not found: conversation_dir.json",
        id="conversation",
    ),
    pytest.param(
        [
            (
                ContentType.KEPT_BRIEFING,
                "dir",
                "content/kept_briefings/kept_briefing_dir.json",
            )
        ],
        {"content/kept_briefings/kept_briefing_dir.json/": ""},
        ContentType.KEPT_BRIEFING,
        (0, 1),
        "Kept briefing file not found: kept_briefing_dir.json",
        id="kept_briefing",
    ),
]


@pytest.mark.parametrize(
    ("items", "members", "content_type", "counts", "warning"), _NON_FILE_ROWS
)
def test_a_non_file_inside_the_bundle_reads_as_missing_and_is_never_opened(
    tmp_path, items, members, content_type, counts, warning
):
    """A directory stands in for a Windows device name: both pass every
    path check and ``exists()``. Opened, a directory fails with an error
    naming the profile path, and a device such as ``CONIN$`` waits on the
    console; read as missing, neither is opened."""
    db_paths = _db_paths(tmp_path / "dest")
    importer = ChatbookImporter(db_paths)
    manifest_items = [
        ContentItemFactory.create(
            item_type,
            item_id=item_id,
            title=item_id,
            tags=[],
            **({"file_path": file_path} if file_path else {}),
        )
        for item_type, item_id, file_path in items
    ]
    manifest = ManifestFactory.create(
        name="Non-file item paths",
        content_items=manifest_items,
        version=ChatbookVersion.V1,
    ).to_dict()
    bundle = tmp_path / "non-file.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        for name, payload in members.items():
            archive.writestr(name, payload)

    status = ImportStatus()
    _ok, message = importer.import_chatbook(bundle, import_status=status)

    result = status.result_for(content_type)
    assert (result.successful, result.failed) == counts, status.to_dict()
    if warning is not None:
        assert warning in status.warnings, status.warnings
    temp_root = _path_forms(importer.temp_dir)
    for reported in [message, *status.errors, *status.warnings]:
        assert not any(form in reported for form in temp_root), reported
    if content_type == ContentType.MEDIA and counts == (1, 0):
        rows = _rows(db_paths["Media"], "SELECT title, content FROM Media")
        assert rows == [("Good Media", "")], rows


def test_the_canvas_same_identity_compare_refuses_a_non_file(tmp_path):
    """The Canvas restore of a conversation the profile already holds
    compares the archived conversation file with the stored one before any
    write. A directory (or a device name) at that path is a conflict, not a
    read."""
    source_path = tmp_path / "same.sqlite"
    expected = _seed_canvas_graph(source_path)
    archive_path = tmp_path / "same.zip"
    creator = ChatbookCreator({"ChaChaNotes": str(source_path)})
    assert creator.create_chatbook(
        name="same",
        description="same",
        content_selections={ContentType.CONVERSATION: [expected["conversation_id"]]},
        output_path=archive_path,
    )[0]
    extracted = tmp_path / "extracted"
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(extracted)
    manifest = ChatbookManifest.from_dict(
        json.loads((extracted / "manifest.json").read_text(encoding="utf-8"))
    )
    conversation_path = next((extracted / "content" / "conversations").glob("*.json"))
    conversation_path.unlink()
    conversation_path.mkdir()

    database = CharactersRAGDB(source_path, client_id="non-file-compare")
    importer = ChatbookImporter({"ChaChaNotes": str(source_path)})
    try:
        before = tuple(database.get_connection().iterdump())
        with pytest.raises(CanvasArchiveValidationError):
            importer._validate_same_identity_conversation(
                database,
                extracted,
                manifest,
                expected["conversation_id"],
            )
        assert tuple(database.get_connection().iterdump()) == before
    finally:
        database.close_connection()
