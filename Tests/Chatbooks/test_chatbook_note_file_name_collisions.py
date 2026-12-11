"""Notes whose titles share an export file name each keep their own body.

TASK-34000.81: ``ChatbookCreator`` named every note file
``sanitize_filename(title) + ".md"``, so two titles that sanitize to the same
name wrote one file. ``a/b`` and ``a:b`` are both ``ab.md`` everywhere; titles
that differ only in case (``Meeting notes 2026-09-30`` / ``Meeting Notes
2026-09-30``, the live walk's pair) are one file on NTFS and APFS, and on a
case-sensitive filesystem two zip members the importer's own preflight
refuses as "duplicate archive member path". Either way the export said it
succeeded, and on import one body was lost and another was attached to the
wrong note.

The case-insensitive collision is checked by the property a case-insensitive
filesystem needs -- no two zip members equal after NFC + casefold, the same
key the importer's preflight uses -- so the test fails on base on every OS,
not only where NTFS or APFS overwrite the file. The round trips go through
the real creator and importer into real file-backed SQLite; the claim is the
destination database's rows.
"""

from __future__ import annotations

import json
import unicodedata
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
from tldw_chatbook.Chatbooks.conflict_resolver import ConflictResolution
from tldw_chatbook.Notes.note_import_parsers import split_frontmatter

# ``bootstrap_profile``: the creator and importer resolve their private temp
# roots through ``get_user_data_dir()`` at construction (the sibling
# round-trip files carry the same marker for the same reason).
pytestmark = [pytest.mark.integration, pytest.mark.bootstrap_profile]

COLLIDING_TITLES = {
    # Distinct names on ext4, one file on NTFS / APFS.
    "case": ("Meeting notes 2026-09-30", "Meeting Notes 2026-09-30"),
    # All three sanitize to ``ab.md`` on every filesystem.
    "separator": ("a/b", "a:b", "ab"),
    # The suffix a deduplicated name gets is itself someone's title.
    "suffix": ("a/b", "a:b", "ab (2)", "AB (2)"),
}


def _case_insensitive(path: str) -> str:
    """The key the importer's preflight compares members by."""
    return unicodedata.normalize("NFC", path).casefold()


def _export_titles(root: Path, titles: tuple[str, ...]) -> tuple[Path, dict[str, str]]:
    source = _db_trio(root / "source", "collide-source")
    ids = {title: _add_note(source["chachanotes_db"], title, []) for title in titles}
    bundle = _export(source, {ContentType.NOTE: list(ids.values())}, root / "notes.zip")
    return bundle, ids


@pytest.mark.parametrize("titles", COLLIDING_TITLES.values(), ids=COLLIDING_TITLES.keys())
def test_colliding_titles_export_one_file_per_note(tmp_path, titles):
    """AC#1: one zip member per note, unique even case-insensitively, and
    each manifest item's ``file_path`` holds that note's own id and body."""
    bundle, ids = _export_titles(tmp_path, titles)
    items = _manifest_items(bundle, ContentType.NOTE)
    assert sorted(item["id"] for item in items) == sorted(ids.values())

    with zipfile.ZipFile(bundle) as zf:
        members = zf.namelist()
        note_paths = [item["file_path"] for item in items]
        assert len({_case_insensitive(p) for p in note_paths}) == len(titles), note_paths
        assert len({_case_insensitive(m) for m in members}) == len(members), members
        for item in items:
            assert item["file_path"] in members, (item["file_path"], members)
            metadata, body = split_frontmatter(zf.read(item["file_path"]).decode("utf-8"))
            assert metadata is not None
            assert metadata["id"] == item["id"]
            assert metadata["title"] == item["title"]
            assert body.strip() == f"Body of {item['title']}"


@pytest.mark.parametrize("titles", COLLIDING_TITLES.values(), ids=COLLIDING_TITLES.keys())
def test_colliding_titles_round_trip_every_body_to_its_own_note(tmp_path, titles):
    """AC#2: the bundle imports, and every note comes back with its own title
    and body -- none lost, none carrying another note's body."""
    bundle, _ids = _export_titles(tmp_path, titles)
    dest = _db_trio(tmp_path / "dest", "collide-dest")
    status = _import(dest, bundle)

    result = status.result_snapshot(ContentType.NOTE)
    assert (result.successful, result.failed) == (len(titles), 0), status.warnings
    notes = dest["chachanotes_db"].list_notes(limit=100)
    assert sorted(note["title"] for note in notes) == sorted(titles)
    for note in notes:
        assert note["content"] == f"Body of {note['title']}", note["title"]


# --- AC#3: the importer checks the front matter id ----------------------------

STAMP = datetime(2026, 10, 24, 8, 30, tzinfo=timezone.utc)


def _note_file(note_id: object, title: str, body: str, *, legacy: bool = False) -> str:
    """A bundle note file. ``legacy`` is the pre-TASK-34000.31 shape: an
    unquoted colon title no YAML parser reads, so only the fence split sees it."""
    if legacy:
        return (
            f"---\nid: {note_id}\ntitle: {title}: legacy\n"
            f"created_at: {STAMP.isoformat()}\nupdated_at: {STAMP.isoformat()}\n"
            f"---\n\n{body}\n"
        )
    return (
        f"---\nid: {json.dumps(note_id)}\ntitle: {json.dumps(title)}\n"
        f"created_at: '{STAMP.isoformat()}'\nupdated_at: '{STAMP.isoformat()}'\n"
        f"---\n\n{body}\n"
    )


def _bundle(path: Path, notes: list[tuple[str, str, str, str]]) -> Path:
    """Write a bundle of ``(manifest id, title, file_path, file text)`` rows."""
    items = [
        ContentItemFactory.create(
            ContentType.NOTE,
            item_id=item_id,
            title=title,
            tags=[],
            created_at=STAMP,
            updated_at=STAMP,
            file_path=file_path,
        )
        for item_id, title, file_path, _text in notes
    ]
    manifest = ManifestFactory.create(
        name="Collided", content_items=items, version=ChatbookVersion.V1
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest.to_dict(), indent=2))
        for _item_id, _title, file_path, text in notes:
            zf.writestr(file_path, text)
    return path


def _import_raw(dest: dict, bundle: Path) -> tuple[bool, ImportStatus]:
    status = ImportStatus()
    success, _message = ChatbookImporter(dest["db_paths"]).import_chatbook(
        bundle, conflict_resolution=ConflictResolution.ASK, import_status=status
    )
    return success, status


@pytest.mark.parametrize("legacy", [False, True], ids=["yaml", "legacy-fence"])
def test_importer_refuses_a_note_file_whose_id_is_another_notes(tmp_path, legacy):
    """AC#3: the shape the old creator wrote on NTFS -- item A's path holds
    note B's file. A is refused with a reason naming both ids, never given
    B's body; B and an unrelated note C still import."""
    a_id, b_id, c_id = "note-a-1111", "note-b-2222", "note-c-3333"
    bundle = _bundle(
        tmp_path / "collided.zip",
        [
            (a_id, "Meeting notes", "content/notes/Meeting notes.md",
             _note_file(b_id, "Meeting Notes", "Body of B", legacy=legacy)),
            (b_id, "Meeting Notes", "content/notes/Meeting Notes (2).md",
             _note_file(b_id, "Meeting Notes", "Body of B", legacy=legacy)),
            (c_id, "Unrelated", "content/notes/Unrelated.md",
             _note_file(c_id, "Unrelated", "Body of C", legacy=legacy)),
        ],
    )
    dest = _db_trio(tmp_path / "dest", "collide-dest")
    success, status = _import_raw(dest, bundle)

    assert success is True
    result = status.result_snapshot(ContentType.NOTE)
    assert (result.successful, result.failed) == (2, 1)
    [reason] = [w for w in status.warnings if a_id in w]
    assert b_id in reason, reason
    contents = {n["title"]: n["content"] for n in dest["chachanotes_db"].list_notes(limit=10)}
    assert contents == {"Meeting Notes": "Body of B", "Unrelated": "Body of C"}


@pytest.mark.parametrize(
    "file_id, manifest_id",
    [("7", "7"), (7, "7")],
    ids=["quoted", "yaml-int"],
)
def test_importer_accepts_a_matching_id_and_a_file_without_one(tmp_path, file_id, manifest_id):
    """Guard: an ``id`` YAML types as an int still matches its manifest
    string, and a note file with no ``id`` at all (bundles written before the
    creator wrote one, hand-made bundles) imports as before."""
    bundle = _bundle(
        tmp_path / "ok.zip",
        [
            (manifest_id, "Typed id", "content/notes/typed.md",
             _note_file(file_id, "Typed id", "Typed body")),
            ("no-id", "No id", "content/notes/no-id.md", "# No id\n\nPlain body"),
        ],
    )
    dest = _db_trio(tmp_path / "dest", "collide-dest")
    success, status = _import_raw(dest, bundle)

    assert success is True, status.warnings
    assert status.result_snapshot(ContentType.NOTE).successful == 2, status.warnings
    contents = {n["title"]: n["content"] for n in dest["chachanotes_db"].list_notes(limit=10)}
    assert contents == {"Typed id": "Typed body", "No id": "# No id\n\nPlain body"}
