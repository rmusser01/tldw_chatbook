"""A chatbook note's manifest ``file_path`` cannot read outside its bundle.

TASK-46240: ``ChatbookImporter._import_notes`` opened
``extract_dir / note_item.file_path`` with no containment check, while the
conversation and kept-briefing paths route the same manifest field through
``_safe_manifest_relative_path``. The archive preflight validates ZIP member
names only, never the manifest's ``file_path`` strings, so a crafted bundle
whose note item names ``../<somewhere>/secret.txt`` or an absolute path made
the importer read that local file into the user's notes database.

These tests build a real bundle ZIP, import it through the real
``ChatbookImporter.import_chatbook`` into real file-backed SQLite, and read
the destination ``notes`` table: the claim is that no byte of the outside
file reaches it, that the escaping item is refused on its own (the bundle's
other note still lands), and that nothing the importer reports carries the
outside file's contents.

The last test pins the other side: the creator names a note's file from its
title, so ``Ideas... for later.md`` is a legitimate bundle path. The
conversation helper's strict per-name check refuses any ``..`` substring, so
notes keep the containment checks without it; a real export of such a note
must still import.
"""

from __future__ import annotations

import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from Tests.Chatbooks.factories import ContentItemFactory, ManifestFactory
from Tests.Chatbooks.test_chatbook_keywords_round_trip import (
    _add_note,
    _db_trio,
    _export,
    _import,
    _manifest_items,
)
from tldw_chatbook.Chatbooks.chatbook_importer import ChatbookImporter, ImportStatus
from tldw_chatbook.Chatbooks.chatbook_models import ChatbookVersion, ContentType
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

# ``bootstrap_profile``: the importer resolves its private temp root through
# ``get_user_data_dir()`` at construction (the sibling round-trip files carry
# the same marker for the same reason).
pytestmark = [pytest.mark.integration, pytest.mark.bootstrap_profile]

SECRET_MARKER = "TASK-46240 outside-the-bundle secret 7f3c9e"
INSIDE_BODY = "Body of the note that lives inside the bundle"


def _note_markdown(note_id: str, title: str, body: str) -> str:
    return f"---\nid: {note_id}\ntitle: {title}\n---\n\n{body}\n"


def _write_bundle(path: Path, escaping_file_path: str) -> None:
    """One note inside the bundle, one whose manifest path escapes it."""
    stamp = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
    items = [
        ContentItemFactory.create(
            ContentType.NOTE,
            item_id="inside-note",
            title="Inside Note",
            tags=[],
            created_at=stamp,
            updated_at=stamp,
            file_path="content/notes/inside-note.md",
        ),
        ContentItemFactory.create(
            ContentType.NOTE,
            item_id="escaping-note",
            title="Escaping Note",
            tags=[],
            created_at=stamp,
            updated_at=stamp,
            file_path=escaping_file_path,
        ),
    ]
    manifest = ManifestFactory.create(
        name="Note path containment", content_items=items, version=ChatbookVersion.V1
    ).to_dict()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        archive.writestr(
            "content/notes/inside-note.md",
            _note_markdown("inside-note", "Inside Note", INSIDE_BODY),
        )


def _escaping_path(kind: str, secret: Path, importer: ChatbookImporter) -> str:
    """The manifest ``file_path`` that points at ``secret`` from the bundle.

    The importer extracts into a fresh ``<temp_dir>/import_*`` directory, so
    one ``..`` lands in ``temp_dir`` and the rest is the ordinary relative
    path from there to the secret. ``rooted_without_drive`` (Windows only)
    carries no drive, so it names the secret only on the temp root's drive.
    """
    if kind == "absolute":
        return secret.as_posix()
    if Path(importer.temp_dir).drive != secret.drive:
        pytest.skip("the profile temp root and tmp_path are on different drives")
    if kind == "rooted_without_drive":
        return str(secret)[len(secret.drive) :]
    relative = Path(os.path.relpath(secret, importer.temp_dir)).as_posix()
    if kind == "mid_path_traversal":
        return f"content/../../{relative}"
    return f"../{relative}"


def _dest_db_paths(tmp_path: Path) -> dict[str, str]:
    dest_dir = tmp_path / "dest"
    dest_dir.mkdir()
    return {
        "ChaChaNotes": str(dest_dir / "ChaChaNotes.db"),
        "Media": str(dest_dir / "Client_Media_DB.db"),
        "Prompts": str(dest_dir / "Prompts_DB.db"),
    }


def _note_rows(db_paths: dict[str, str]) -> list[dict]:
    db = CharactersRAGDB(db_paths["ChaChaNotes"], "containment-check")
    try:
        return [
            dict(row)
            for row in db.execute_query("SELECT title, content FROM notes").fetchall()
        ]
    finally:
        db.close_connection()


@pytest.mark.parametrize(
    "kind",
    [
        "relative_traversal",
        "mid_path_traversal",
        "absolute",
        pytest.param(
            "rooted_without_drive",
            marks=pytest.mark.skipif(
                os.name != "nt", reason="a drive-less rooted path is Windows-only"
            ),
        ),
    ],
)
def test_a_note_file_path_outside_the_bundle_is_refused_and_never_read(tmp_path, kind):
    secret = tmp_path / "outside" / "secret.txt"
    secret.parent.mkdir()
    secret.write_text(
        _note_markdown("escaping-note", "Escaping Note", SECRET_MARKER),
        encoding="utf-8",
    )

    db_paths = _dest_db_paths(tmp_path)
    importer = ChatbookImporter(db_paths)
    escaping = _escaping_path(kind, secret, importer)
    # Negative control: the crafted path really does name the secret from an
    # extraction directory, so a pass below is the importer refusing it, not
    # a path that would have missed anyway.
    probe_extract_dir = importer.temp_dir / "import_probe"
    assert (probe_extract_dir / escaping).resolve() == secret.resolve()

    bundle = tmp_path / "crafted.zip"
    _write_bundle(bundle, escaping)

    status = ImportStatus()
    ok, message = importer.import_chatbook(bundle, import_status=status)

    rows = _note_rows(db_paths)

    # The outside file's contents reached no note row.
    assert not any(SECRET_MARKER in (row["content"] or "") for row in rows), rows
    # The escaping item alone is refused; the bundle's other note still lands.
    assert ok is True, message
    assert [row["title"] for row in rows] == ["Inside Note"], rows
    assert rows[0]["content"] == INSIDE_BODY
    note_result = status.result_for(ContentType.NOTE)
    assert (note_result.successful, note_result.failed) == (1, 1)
    assert any("escaping-note" in error for error in status.errors), status.errors
    # Nothing the importer reports carries the outside file's contents, and
    # the refusal names neither the profile path nor the crafted target.
    named_paths = _path_forms(importer.temp_dir) | _path_forms(secret)
    for reported in [message, *status.errors, *status.warnings]:
        assert SECRET_MARKER not in reported, reported
        assert not any(form in reported for form in named_paths), reported


def _path_forms(path: Path) -> set[str]:
    """``path`` as plain text, as a ``repr`` writes it, and with ``/``."""
    resolved = Path(path).resolve()
    text = str(resolved)
    return {text, text.replace("\\", "\\\\"), resolved.as_posix()}


def _unused_drive_letter(*taken: str) -> str:
    """A drive letter that is neither ``taken`` nor mounted here."""
    for letter in "QRSTUVWXYZ":
        if f"{letter}:" not in taken and not os.path.exists(f"{letter}:\\"):
            return letter
    pytest.skip("no unused drive letter on this machine")


@pytest.mark.skipif(os.name != "nt", reason="drive letters are Windows-only")
def test_a_drive_qualified_note_path_is_refused_as_not_relative(tmp_path):
    """``D:x`` names a file relative to another drive's working directory. It
    is not absolute and holds no ``..``, so before the anchor check it
    reached ``resolve()``, which opens the target. It must be refused for its
    drive before anything resolves it."""
    db_paths = _dest_db_paths(tmp_path)
    importer = ChatbookImporter(db_paths)
    letter = _unused_drive_letter(Path(importer.temp_dir).drive)
    bundle = tmp_path / "crafted.zip"
    _write_bundle(bundle, f"{letter}:outside-46240.txt")

    status = ImportStatus()
    ok, message = importer.import_chatbook(bundle, import_status=status)

    assert ok is True, message
    assert [row["title"] for row in _note_rows(db_paths)] == ["Inside Note"]
    note_result = status.result_for(ContentType.NOTE)
    assert (note_result.successful, note_result.failed) == (1, 1)
    assert any(
        "escaping-note" in error and "must be relative" in error
        for error in status.errors
    ), status.errors


@pytest.mark.skipif(os.name != "nt", reason="device names are Windows-only")
def test_a_windows_device_name_is_not_read_as_a_note(tmp_path):
    """Windows maps ``NUL``, ``CON``, ``COM1``... to a device in any existing
    directory: ``content/notes/NUL`` resolves inside the bundle and exists,
    and reading ``CON`` would wait on console input. Only ``NUL`` is used
    here, because it never blocks."""
    db_paths = _dest_db_paths(tmp_path)
    importer = ChatbookImporter(db_paths)
    bundle = tmp_path / "crafted.zip"
    _write_bundle(bundle, "content/notes/NUL")
    # Premise: the device really sits inside an extracted bundle and exists
    # there (the stat only; nothing opens it). A Windows that stops mapping a
    # bare ``NUL`` inside a directory has nothing to test.
    probe = tmp_path / "probe" / "content" / "notes"
    probe.mkdir(parents=True)
    if not (probe / "NUL").exists():
        pytest.skip("this Windows does not map NUL inside a directory")

    status = ImportStatus()
    ok, message = importer.import_chatbook(bundle, import_status=status)

    assert ok is True, message
    assert [row["title"] for row in _note_rows(db_paths)] == ["Inside Note"]
    note_result = status.result_for(ContentType.NOTE)
    assert (note_result.successful, note_result.failed) == (1, 1)
    # The warning names the bundle's path, not the resolved one under the
    # profile directory.
    assert "Note file not found: content/notes/NUL" in status.warnings
    temp_root = _path_forms(importer.temp_dir)
    for reported in [message, *status.errors, *status.warnings]:
        assert not any(form in reported for form in temp_root), reported


def _link_directory(link: Path, target: Path) -> None:
    """``link`` -> ``target``: a symlink, or on Windows without the symlink
    privilege a junction, which ``resolve()`` follows the same way."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return
    except (OSError, NotImplementedError):
        if os.name != "nt":
            pytest.skip("symlinks cannot be created here")
    try:
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    except (ImportError, AttributeError, OSError):
        pytest.skip("neither a symlink nor a junction can be created here")


@pytest.mark.parametrize("strict_names", [True, False], ids=["strict", "notes"])
def test_a_path_that_resolves_outside_raises_fixed_text_naming_no_path(
    tmp_path, strict_names
):
    """A relative, unanchored, ``..``-free path can still resolve outside the
    bundle through a link. The containment check refuses it with fixed text:
    ``relative_to``'s own message names the profile path and the target, and
    it would land in the import's errors."""
    base = tmp_path / "bundle"
    base.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text(SECRET_MARKER, encoding="utf-8")
    link = base / "linked"
    _link_directory(link, outside)
    try:
        # Negative control: the path really resolves to the outside file.
        assert (base / "linked" / "secret.txt").resolve() == (
            outside / "secret.txt"
        ).resolve()

        with pytest.raises(ValueError) as refused:
            ChatbookImporter._safe_manifest_relative_path(
                base, "linked/secret.txt", strict_names=strict_names
            )
    finally:
        # Remove the link itself; never recurse through it.
        if os.path.islink(link) or getattr(os.path, "isjunction", bool)(link):
            if os.name == "nt":
                os.rmdir(link)
            else:
                os.unlink(link)

    message = str(refused.value)
    assert message == "Chatbook manifest file path resolves outside the chatbook"
    for form in _path_forms(base) | _path_forms(outside / "secret.txt"):
        assert form not in message, message


def test_a_note_whose_title_holds_dots_still_round_trips(tmp_path):
    title = "Ideas... for later"
    source = _db_trio(tmp_path / "source", "containment-src")
    note_id = _add_note(source["chachanotes_db"], title, [])
    bundle = _export(source, {ContentType.NOTE: [note_id]}, tmp_path / "dots.zip")
    # Negative control: the exported path really holds the ``..`` substring
    # the strict per-name check refuses.
    (item,) = _manifest_items(bundle, ContentType.NOTE)
    assert ".." in item["file_path"], item["file_path"]

    dest = _db_trio(tmp_path / "dest", "containment-dest")
    status = _import(dest, bundle)

    note_result = status.result_for(ContentType.NOTE)
    assert (note_result.successful, note_result.failed) == (1, 0)
    note = dest["chachanotes_db"].get_note_by_title(title)
    assert note is not None
    assert note["content"] == f"Body of {title}"
