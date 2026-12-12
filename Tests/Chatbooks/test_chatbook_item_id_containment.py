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
from tldw_chatbook.Chatbooks.chatbook_importer import ChatbookImporter, ImportStatus
from tldw_chatbook.Chatbooks.chatbook_models import ChatbookVersion, ContentType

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
    return os.path.relpath(file.with_suffix(""), base)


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
