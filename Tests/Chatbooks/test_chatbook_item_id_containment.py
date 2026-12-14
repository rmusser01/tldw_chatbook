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
    """``path``, resolved and as given, as plain text, as a ``repr`` writes
    it, and with ``/`` (the two differ where a parent is a link, such as
    macOS ``/var`` and ``/private/var``)."""
    forms = set()
    for candidate in {Path(path), Path(path).resolve()}:
        text = str(candidate)
        forms |= {text, text.replace("\\", "\\\\"), candidate.as_posix()}
    return forms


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
    # Status messages quote at most the first 120 characters of an id.
    assert any(crafted_id[:100] in error for error in status.errors), status.errors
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
    database = CharactersRAGDB(source_path, client_id="non-file-compare")
    importer = ChatbookImporter({"ChaChaNotes": str(source_path)})
    try:
        # Positive control: the untouched extraction compares clean, so the
        # refusal below is the non-file, not some other difference.
        importer._validate_same_identity_conversation(
            database, extracted, manifest, expected["conversation_id"]
        )
        conversation_path = next(
            (extracted / "content" / "conversations").glob("*.json")
        )
        conversation_path.unlink()
        conversation_path.mkdir()

        before = tuple(database.get_connection().iterdump())
        with pytest.raises(CanvasArchiveValidationError) as refused:
            importer._validate_same_identity_conversation(
                database,
                extracted,
                manifest,
                expected["conversation_id"],
            )
        assert refused.value.code == "same_identity_conflict"
        assert tuple(database.get_connection().iterdump()) == before
    finally:
        database.close_connection()


@pytest.mark.parametrize("damage", ["missing", "directory"])
def test_the_canvas_same_identity_compare_refuses_a_non_file_attachment(
    tmp_path, damage
):
    """The same compare reads each archived attachment beside the stored
    one. A missing member or a directory there is a conflict too, not an
    error that names the extraction path."""
    source_path = tmp_path / "same.sqlite"
    expected = _seed_canvas_graph(source_path)
    seed = CharactersRAGDB(source_path, client_id="attachment-seed")
    try:
        seed.set_message_attachments(
            expected["message_ids"][0],
            [
                {
                    "position": 1,
                    "data": b"\x89PNG attachment bytes",
                    "mime_type": "image/png",
                    "display_name": "attached.png",
                }
            ],
        )
    finally:
        seed.close_connection()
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
    (attachment,) = (extracted / "content" / "conversations" / "attachments").iterdir()

    database = CharactersRAGDB(source_path, client_id="attachment-compare")
    importer = ChatbookImporter({"ChaChaNotes": str(source_path)})
    try:
        # Positive control: with the attachment in place the compare is clean.
        importer._validate_same_identity_conversation(
            database, extracted, manifest, expected["conversation_id"]
        )
        attachment.unlink()
        if damage == "directory":
            attachment.mkdir()

        with pytest.raises(CanvasArchiveValidationError) as refused:
            importer._validate_same_identity_conversation(
                database, extracted, manifest, expected["conversation_id"]
            )
        assert refused.value.code == "same_identity_conflict"
    finally:
        database.close_connection()


def _unused_drive_letter(*taken: str) -> str:
    """A drive letter that is neither ``taken`` nor mounted here."""
    for letter in "QRSTUVWXYZ":
        if f"{letter}:" not in taken and not os.path.exists(f"{letter}:\\"):
            return letter
    pytest.skip("no unused drive letter on this machine")


@pytest.mark.skipif(os.name != "nt", reason="drive letters are Windows-only")
@pytest.mark.parametrize(
    ("content_type", "item_id"),
    [
        pytest.param(ContentType.CONVERSATION, "drive", id="conversation"),
        pytest.param(ContentType.KEPT_BRIEFING, "drive", id="kept_briefing"),
    ],
)
def test_a_drive_qualified_manifest_path_is_refused_naming_no_profile_path(
    tmp_path, content_type, item_id
):
    """``Q:x`` passes ``validate_filename`` (``Q:`` holds no separator) and is
    not absolute. Joined to the extraction directory it leaves the bundle,
    and the containment check used to report both paths in the import's
    errors. It is refused for its drive before anything resolves it."""
    db_paths = _db_paths(tmp_path / "dest")
    importer = ChatbookImporter(db_paths)
    letter = _unused_drive_letter(Path(importer.temp_dir).drive)
    item = ContentItemFactory.create(
        content_type,
        item_id=item_id,
        title=item_id,
        tags=[],
        file_path=f"{letter}:outside-46457.json",
    )
    manifest = ManifestFactory.create(
        name="Drive-qualified path", content_items=[item], version=ChatbookVersion.V1
    ).to_dict()
    bundle = tmp_path / "drive.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))

    status = ImportStatus()
    _ok, message = importer.import_chatbook(bundle, import_status=status)

    result = status.result_for(content_type)
    assert (result.successful, result.failed) == (0, 1), status.to_dict()
    assert any("must be relative" in error for error in status.errors), status.errors
    temp_root = _path_forms(importer.temp_dir)
    for reported in [message, *status.errors, *status.warnings]:
        assert not any(form in reported for form in temp_root), reported


_LONG_COMPONENT = "\u00e9" * 200 + ".json"


@pytest.mark.parametrize(
    ("content_type", "item_id", "reason", "file_path"),
    [
        pytest.param(
            ContentType.CHARACTER,
            "\u00e9" * 200,
            "too long",
            None,
            id="character_multibyte",
        ),
        pytest.param(
            ContentType.CHARACTER, "x" * 5000, "too long", None, id="character_ascii"
        ),
        pytest.param(
            ContentType.MEDIA, "\u00e9" * 200, "too long", None, id="media_multibyte"
        ),
        pytest.param(
            ContentType.CHARACTER,
            "y" * 200 + "/x",
            "path separators",
            None,
            id="character_id_quoted_in_error",
        ),
        # No ``file_path``: the id-built ``conversation_<id>.json`` and
        # ``kept_briefing_<id>.json`` fallbacks.
        pytest.param(
            ContentType.CONVERSATION,
            "x" * 5000,
            "too long",
            None,
            id="conversation_fallback",
        ),
        pytest.param(
            ContentType.KEPT_BRIEFING,
            "x" * 5000,
            "too long",
            None,
            id="kept_briefing_fallback",
        ),
        # A strict manifest path whose last component is over 255 bytes.
        pytest.param(
            ContentType.CONVERSATION,
            "\u00e9" * 200,
            "too long",
            f"content/conversations/{_LONG_COMPONENT}",
            id="conversation_manifest_component",
        ),
        pytest.param(
            ContentType.KEPT_BRIEFING,
            "\u00e9" * 200,
            "too long",
            f"content/kept_briefings/{_LONG_COMPONENT}",
            id="kept_briefing_manifest_component",
        ),
    ],
)
def test_a_very_long_item_id_is_refused_with_bounded_text(
    tmp_path, content_type, item_id, reason, file_path
):
    """A 200-character id of ``\u00e9`` builds a 415-byte name: under
    Windows' 255-character limit, over Linux's 255 bytes, where ``is_file()``
    raised ``ENAMETOOLONG`` with the full path. A 5,000-character id is over
    both. Either is refused before the filesystem. The fourth row's built
    name fits, so it fails on its separator, and the error used to quote the
    whole 202-character id. The conversation and kept-briefing rows used to
    warn with the whole name ("Conversation file not found: ..."). No
    message quotes a whole long id or any profile path."""
    db_paths = _db_paths(tmp_path / "dest")
    importer = ChatbookImporter(db_paths)
    item = ContentItemFactory.create(
        content_type, item_id=item_id, title="Long", tags=[], file_path=file_path
    )
    manifest = ManifestFactory.create(
        name="Long id", content_items=[item], version=ChatbookVersion.V1
    ).to_dict()
    bundle = tmp_path / "long.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))

    status = ImportStatus()
    _ok, message = importer.import_chatbook(bundle, import_status=status)

    result = status.result_for(content_type)
    assert (result.successful, result.failed) == (0, 1), status.to_dict()
    assert any(reason in error for error in status.errors), status.errors
    temp_root = _path_forms(importer.temp_dir)
    for reported in [message, *status.errors, *status.warnings]:
        assert item_id not in reported, reported[:300]
        assert len(reported) < 800, reported[:300]
        assert not any(form in reported for form in temp_root), reported[:300]


class _FilesystemTouched(Exception):
    """A path check reached the filesystem."""


def _call_without_filesystem(monkeypatch, call):
    """Run ``call`` with every filesystem probe it could reach failing:
    ``Path.resolve``/``stat``/``lstat``/``is_file``/``exists``,
    ``os.stat``/``lstat`` and ``os.path.realpath``/``exists``/``isfile``.

    The patch is undone before the result or exception leaves, so pytest's
    own reporting can use the filesystem."""

    def touched(target, *args, **kwargs):
        raise _FilesystemTouched(
            f"the filesystem was touched for {os.fspath(target)[-80:]!r}"
        )

    with monkeypatch.context() as patched:
        for name in ("resolve", "stat", "lstat", "is_file", "exists"):
            patched.setattr(Path, name, touched)
        for name in ("stat", "lstat"):
            patched.setattr(os, name, touched)
        for name in ("realpath", "exists", "isfile"):
            patched.setattr(os.path, name, touched)
        try:
            call()
        except _FilesystemTouched as touched_error:
            failure = str(touched_error)
        else:
            return None
    pytest.fail(failure)


@pytest.mark.parametrize(
    "file_name",
    [
        pytest.param("media_x/../../t.txt", id="separator"),
        pytest.param("media_..x.txt", id="dot_dot"),
        pytest.param("CONIN$ .txt", id="conin_trailing_space"),
        pytest.param("conout$.txt", id="conout_lower"),
        pytest.param("COM0.txt", id="com0"),
        pytest.param("COM\u00b9.txt", id="com_superscript"),
        pytest.param("NUL .json", id="nul_trailing_space"),
        pytest.param("media_" + "\u00e9" * 125 + ".txt", id="over_255_bytes"),
    ],
)
def test_bundle_item_file_path_refuses_before_touching_the_filesystem(
    tmp_path, monkeypatch, file_name
):
    """The media text line cannot show its own guard in an import: the
    metadata line checks the same id first. So the helper is tested alone,
    with every filesystem call failing the test."""
    extract_dir = tmp_path / "import_x"
    media_dir = extract_dir / "content" / "media"
    named_paths = _path_forms(extract_dir)
    with pytest.raises(ValueError) as refused:
        _call_without_filesystem(
            monkeypatch,
            lambda: ChatbookImporter._bundle_item_file_path(
                extract_dir, media_dir, file_name
            ),
        )

    message = str(refused.value)
    for form in named_paths:
        assert form not in message, message


def test_bundle_item_file_path_resolves_a_plain_name_inside_the_bundle(tmp_path):
    extract_dir = tmp_path / "import_x"
    media_dir = extract_dir / "content" / "media"
    media_dir.mkdir(parents=True)

    resolved = ChatbookImporter._bundle_item_file_path(
        extract_dir, media_dir, "media_7.txt"
    )

    assert resolved == (media_dir / "media_7.txt").resolve()


@pytest.mark.parametrize(
    "relative",
    [
        "content/conversations/CONIN$",
        "content/conversations/CONIN$.json",
        "content/kept_briefings/CONOUT$ .json",
        "content/conversations/LPT\u00b2.json",
    ],
)
def test_a_strict_manifest_path_naming_a_device_is_refused_by_name(
    tmp_path, monkeypatch, relative
):
    """Conversation and kept-briefing manifest paths go through the strict
    check, which ``CONIN$`` and ``CONOUT$`` used to pass; ``resolve()`` then
    opened a handle to the device before ``is_file()`` refused it.

    What matters is the refusal by name, with no filesystem call. Either
    wording is accepted: merged with PR #4162, its ``has_unsafe_component``
    check refuses these first ("names a reserved file")."""
    with pytest.raises(ValueError, match=r"cannot name a device|names a reserved file"):
        _call_without_filesystem(
            monkeypatch,
            lambda: ChatbookImporter._safe_manifest_relative_path(tmp_path, relative),
        )


@pytest.mark.parametrize("strict_names", [True, False], ids=["strict", "note"])
def test_a_manifest_component_over_255_bytes_is_refused_before_the_filesystem(
    tmp_path, monkeypatch, strict_names
):
    """Linux allows no longer component, and there ``is_file()`` raised
    ``ENAMETOOLONG`` quoting the full path. Note paths (not strict) get the
    rule too: the archive preflight refuses a longer member, so no real
    export names one."""
    with pytest.raises(ValueError, match="too long") as refused:
        _call_without_filesystem(
            monkeypatch,
            lambda: ChatbookImporter._safe_manifest_relative_path(
                tmp_path, f"content/notes/{_LONG_COMPONENT}", strict_names=strict_names
            ),
        )

    assert _LONG_COMPONENT[:20] not in str(refused.value)


# Short components, so only the whole-path limits apply: 29 components and
# 1,086 bytes, then 33 components and 70 bytes.
_OVER_1024_BYTES = "content/notes/" + "/".join(["a" * 40] * 26) + "/x.json"
_DEEPER_THAN_32 = "/".join(["d"] * 32) + "/x.json"


@pytest.mark.parametrize("strict_names", [True, False], ids=["strict", "note"])
@pytest.mark.parametrize(
    "relative",
    [
        pytest.param(_OVER_1024_BYTES, id="over_1024_bytes"),
        pytest.param(_DEEPER_THAN_32, id="deeper_than_32"),
    ],
)
def test_a_manifest_path_over_the_archive_limits_is_refused_before_the_filesystem(
    tmp_path, monkeypatch, relative, strict_names
):
    """The archive preflight extracts no member over 1,024 bytes or 32
    components, so a longer manifest path names nothing in the bundle. On
    Linux a path past ``PATH_MAX`` made ``is_file()`` raise
    ``ENAMETOOLONG`` quoting the full path; Windows reports it as missing.
    Either way it is refused by name, with fixed text."""
    with pytest.raises(ValueError, match="file path is too long") as refused:
        _call_without_filesystem(
            monkeypatch,
            lambda: ChatbookImporter._safe_manifest_relative_path(
                tmp_path, relative, strict_names=strict_names
            ),
        )

    assert relative[:20] not in str(refused.value)


@pytest.mark.parametrize(
    ("resolver", "item_dir"),
    [
        pytest.param("_conversation_file_path", "conversations", id="conversation"),
        pytest.param("_kept_briefing_file_path", "kept_briefings", id="kept_briefing"),
    ],
)
def test_an_id_built_fallback_over_255_bytes_is_refused_before_the_filesystem(
    tmp_path, monkeypatch, resolver, item_dir
):
    """With no manifest ``file_path`` the name is built from the id, so it
    gets the item-id rules: one component of at most 255 bytes, no device,
    inside the bundle."""
    extract_dir = tmp_path / "import_x"
    manifest = ManifestFactory.create(name="No paths", content_items=[])
    long_id = "x" * 5000
    with pytest.raises(ValueError, match="too long") as refused:
        _call_without_filesystem(
            monkeypatch,
            lambda: getattr(ChatbookImporter, resolver)(
                extract_dir, extract_dir / "content" / item_dir, manifest, long_id
            ),
        )

    assert long_id[:200] not in str(refused.value)


@pytest.mark.parametrize(
    ("name", "is_device"),
    [
        ("NUL", True),
        ("nul", True),
        ("NUL.json", True),
        ("NUL .json", True),
        ("NUL.", True),
        ("NUL..  ", True),
        ("NUL:stream", True),
        ("CON .json", True),
        ("CONIN$", True),
        ("conin$.json", True),
        ("CONOUT$ .json", True),
        ("PRN.txt", True),
        ("AUX", True),
        ("COM0", True),
        ("com9.txt", True),
        ("LPT0", True),
        ("COM\u00b9", True),
        ("LPT\u00b3.json", True),
        ("COM10", False),
        ("CONX", False),
        (" NUL", False),
        ("character_NUL.json", False),
        ("media_7.txt", False),
        ("content", False),
    ],
)
def test_windows_device_names_are_recognised_by_name(name, is_device):
    from tldw_chatbook.Chatbooks.bundle_names import is_windows_device_name

    assert is_windows_device_name(name) is is_device


@pytest.mark.parametrize(
    ("item_id", "expected"),
    [
        ("character_1", "character_1"),
        (7, "7"),
        ("x" * 120, "x" * 120),
        ("x" * 121, "x" * 117 + "..."),
        ("y" * 5000, "y" * 117 + "..."),
    ],
)
def test_bounded_item_id_quotes_at_most_120_characters(item_id, expected):
    from tldw_chatbook.Chatbooks.bundle_names import bounded_item_id

    assert bounded_item_id(item_id) == expected
