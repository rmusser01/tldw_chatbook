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

Review round 1 added: names capped at 255 UTF-8 bytes (the importer refuses a
longer path part; Linux and APFS refuse the file), Windows device and empty
stems, NTFS 8.3 aliases, a stable owner for the plain name, the importer's
recovery of the one body an old Windows/macOS bundle kept, and ids compared
as written rather than as YAML typed them.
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
from tldw_chatbook.Chatbooks.chatbook_creator import (
    _MAX_NOTE_FILE_NAME_ATTEMPTS,
    _NoteFileNamer,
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
    # One file on APFS; two members the preflight refuses (NFC) elsewhere.
    "nfc-nfd": ("Caf\u00e9", "Cafe\u0301"),
    # A non-ASCII casefold pair: distinct on NTFS, refused by the preflight.
    "casefold": ("Stra\u00dfe", "STRASSE"),
    # 250 bytes each, both ``x...ab``: the plain name fits, `` (2)`` must cut.
    "250-bytes": ("x" * 248 + "a/b", "x" * 248 + "a:b"),
}

# Names a filesystem or the importer rejects even without a second title.
AWKWARD_NAME_TITLES = {
    # 100 CJK characters are 300 UTF-8 bytes: over the 255-byte part limit.
    "cjk-over-limit": ("\u65e5" * 100, "\u65e5" * 100 + "!"),
    # Windows devices: ``CON.md`` raises, ``nul.md`` writes nowhere.
    "windows-device": ("CON", "nul", "COM1.old"),
    # Nothing left after sanitizing: both were ``.md``.
    "empty-stem": ("???", "///"),
}
TITLE_SETS = {**COLLIDING_TITLES, **AWKWARD_NAME_TITLES}


def _case_insensitive(path: str) -> str:
    """The key the importer's preflight compares members by."""
    return unicodedata.normalize("NFC", path).casefold()


def _note_databases(tmp_path: Path, request: pytest.FixtureRequest, name: str) -> dict:
    """Release each fixture handle before a later backup has to drain storage."""
    databases = _db_trio(tmp_path / name, f"collide-{name}")
    for key in ("chachanotes_db", "media_db", "prompts_db"):
        request.addfinalizer(databases[key].close_connection)
    return databases


@pytest.fixture
def source(tmp_path, request):
    return _note_databases(tmp_path, request, "source")


@pytest.fixture
def dest(tmp_path, request):
    return _note_databases(tmp_path, request, "dest")


def _export_titles(
    root: Path, titles: tuple[str, ...], source: dict
) -> tuple[Path, dict[str, str]]:
    ids = {title: _add_note(source["chachanotes_db"], title, []) for title in titles}
    bundle = _export(source, {ContentType.NOTE: list(ids.values())}, root / "notes.zip")
    return bundle, ids


@pytest.mark.parametrize("titles", TITLE_SETS.values(), ids=TITLE_SETS.keys())
def test_colliding_titles_export_one_file_per_note(tmp_path, titles, source):
    """AC#1: one zip member per note, unique even case-insensitively, every
    path part within 255 UTF-8 bytes, and each manifest item's ``file_path``
    holds that note's own id and body."""
    bundle, ids = _export_titles(tmp_path, titles, source)
    items = _manifest_items(bundle, ContentType.NOTE)
    assert sorted(item["id"] for item in items) == sorted(ids.values())

    with zipfile.ZipFile(bundle) as zf:
        members = zf.namelist()
        note_paths = [item["file_path"] for item in items]
        assert len({_case_insensitive(p) for p in note_paths}) == len(titles), note_paths
        assert len({_case_insensitive(m) for m in members}) == len(members), members
        assert all(
            len(part.encode("utf-8")) <= 255 for m in members for part in m.split("/")
        ), members
        for item in items:
            assert item["file_path"] in members, (item["file_path"], members)
            metadata, body = split_frontmatter(zf.read(item["file_path"]).decode("utf-8"))
            assert metadata is not None
            assert metadata["id"] == item["id"]
            assert metadata["title"] == item["title"]
            assert body.strip() == f"Body of {item['title']}"


@pytest.mark.parametrize("titles", TITLE_SETS.values(), ids=TITLE_SETS.keys())
def test_colliding_titles_round_trip_every_body_to_its_own_note(
    tmp_path, titles, source, dest
):
    """AC#2: the bundle imports, and every note comes back with its own title
    and body -- none lost, none carrying another note's body."""
    bundle, _ids = _export_titles(tmp_path, titles, source)
    status = _import(dest, bundle)

    result = status.result_snapshot(ContentType.NOTE)
    assert (result.successful, result.failed) == (len(titles), 0), status.warnings
    notes = dest["chachanotes_db"].list_notes(limit=100)
    assert sorted(note["title"] for note in notes) == sorted(titles)
    for note in notes:
        assert note["content"] == f"Body of {note['title']}", note["title"]


def test_which_colliding_note_keeps_the_plain_name_does_not_depend_on_order(
    tmp_path, source
):
    """The creation wizard hands over a set's order, so the same two notes
    must get the same file names whichever comes first: the smaller id keeps
    the plain name."""
    ids = [_add_note(source["chachanotes_db"], t, []) for t in COLLIDING_TITLES["case"]]
    names = []
    for order, out in ((ids, "forward.zip"), (ids[::-1], "reverse.zip")):
        bundle = _export(source, {ContentType.NOTE: order}, tmp_path / out)
        names.append({i["id"]: i["file_path"] for i in _manifest_items(bundle, ContentType.NOTE)})
    assert names[0] == names[1]
    assert not names[0][min(ids, key=str)].endswith(" (2).md"), names[0]


def test_a_name_held_by_an_ntfs_short_name_moves_on_instead_of_overwriting(tmp_path):
    """``MEETIN~1.md`` is the 8.3 alias of an existing long name on volumes
    that generate short names; creating it with mode "x" fails, so the note
    takes the next number and the first file keeps its body."""
    namer = _NoteFileNamer()
    first, handle = namer.create(tmp_path, "Meeting notes 2026-09-30")
    with handle:
        handle.write("first body")
    if not (tmp_path / "MEETIN~1.MD").exists():
        pytest.skip("this volume generates no 8.3 short names")
    second, handle = namer.create(tmp_path, "MEETIN~1")
    with handle:
        handle.write("second body")
    assert second.name == "MEETIN~1 (2).md"
    assert first.read_text(encoding="utf-8") == "first body"
    assert second.read_text(encoding="utf-8") == "second body"


def test_many_identical_titles_are_named_in_linear_time(tmp_path, monkeypatch):
    """The next number per stem is kept: 10,000 ``Untitled`` notes used to
    re-test every earlier name (34.6 s measured); file I/O is stubbed out."""
    import io
    import time

    from tldw_chatbook.Chatbooks import chatbook_creator

    monkeypatch.setattr(chatbook_creator, "open", lambda *a, **k: io.StringIO(), raising=False)
    namer = _NoteFileNamer()
    start = time.perf_counter()
    names = {namer.create(tmp_path, "Untitled")[0].name for _ in range(10_000)}
    assert len(names) == 10_000
    assert time.perf_counter() - start < 5.0


@pytest.mark.parametrize(
    "titles, expected",
    [
        (("CON", "nul", "COM1.old", "lpt9", "con .txt"),
         ["_CON.md", "_nul.md", "_COM1.old.md", "_lpt9.md", "_con .txt.md"]),
        (("COM0", "LPT0", "COM\u00b9", "CONIN$"),
         ["_COM0.md", "_LPT0.md", "_COM\u00b9.md", "_CONIN$.md"]),
        # Look-alikes that are not devices keep their names.
        (("CONSOLE", "COM10", "Nullable", "AUX-notes"),
         ["CONSOLE.md", "COM10.md", "Nullable.md", "AUX-notes.md"]),
        # Nothing left after sanitizing: no bare ``.md`` (a hidden file on
        # Linux and macOS), and a later empty stem goes on numbering.
        (("???", "///", ""), ["(2).md", "(3).md", "(4).md"]),
        (("CON", "con"), ["_CON.md", "_con (2).md"]),
    ],
    ids=["devices", "devices-0-and-superscript", "not-devices", "empty-stems", "device-collision"],
)
def test_the_namer_names_device_and_empty_titles_safely_on_every_os(tmp_path, titles, expected):
    """Review round 2, N5: on Linux the export round trip passes with or
    without the ``_`` prefix and the ``(2).md`` start, so the names are
    pinned here directly, on every OS."""
    namer = _NoteFileNamer()
    names = []
    for title in titles:
        path, handle = namer.create(tmp_path, title)
        handle.close()
        names.append(path.name)
    assert names == expected


def test_the_namer_gives_up_on_one_note_after_a_bounded_number_of_tries(tmp_path, monkeypatch):
    """Review round 2, N3: a filesystem that reports every name as existing
    used to spin the export worker forever. ``create`` now raises after
    ``_MAX_NOTE_FILE_NAME_ATTEMPTS`` tries, with no title in the message,
    and the export's per-note handler skips that note."""
    from tldw_chatbook.Chatbooks import chatbook_creator

    calls = []

    def always_exists(path, *args, **kwargs):
        calls.append(path)
        raise FileExistsError(17, "File exists", str(path))

    monkeypatch.setattr(chatbook_creator, "open", always_exists, raising=False)
    with pytest.raises(FileExistsError) as raised:
        _NoteFileNamer().create(tmp_path, "Secret title")
    assert len(calls) == _MAX_NOTE_FILE_NAME_ATTEMPTS
    assert "Secret" not in str(raised.value)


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


def _bundle(
    path: Path,
    notes: list[tuple[str, str, str, str]],
    *,
    members: dict[str, str] | None = None,
) -> Path:
    """Write a bundle of ``(manifest id, title, file_path, file text)`` rows.

    ``members`` replaces the zip's note files when given, for the shapes in
    which two items share one file or an item's file is missing.
    """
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
        if members is None:
            members = {file_path: text for _id, _title, file_path, text in notes}
        for file_path, text in members.items():
            zf.writestr(file_path, text)
    return path


def _import_raw(dest: dict, bundle: Path) -> tuple[bool, ImportStatus]:
    status = ImportStatus()
    success, _message = ChatbookImporter(dest["db_paths"]).import_chatbook(
        bundle, conflict_resolution=ConflictResolution.ASK, import_status=status
    )
    return success, status


@pytest.mark.parametrize("legacy", [False, True], ids=["yaml", "legacy-fence"])
def test_importer_refuses_a_note_file_whose_id_is_another_notes(tmp_path, legacy, dest):
    """AC#3, the id check alone: item A's path holds note B's file while B's
    own file is present too (a hand-edited bundle; the old creator never
    wrote this shape -- see the next test). A is refused with a reason naming
    both ids, never given B's body; B and an unrelated note C still import."""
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
    success, status = _import_raw(dest, bundle)

    assert success is True
    result = status.result_snapshot(ContentType.NOTE)
    assert (result.successful, result.failed) == (2, 1)
    [reason] = [w for w in status.warnings if a_id in w]
    assert b_id in reason, reason
    contents = {n["title"]: n["content"] for n in dest["chachanotes_db"].list_notes(limit=10)}
    assert contents == {"Meeting Notes": "Body of B", "Unrelated": "Body of C"}


# What the old creator really wrote: ONE member, at A's path, holding B's
# file. For a case or NFC/NFD pair B's manifest path is missing from the zip
# (the 2026-10-24 live walk's 04-bundle-inspection.txt: "MISSING FILE
# content/notes/Meeting Notes 2026-09-30.md"); for ``a/b`` / ``a:b`` both
# items name the same path.
OLD_BUNDLE_SHAPES = {
    "case": ("Meeting notes", "Meeting Notes",
             "content/notes/Meeting notes.md", "content/notes/Meeting Notes.md"),
    "nfc-nfd": ("Caf\u00e9", "Cafe\u0301",
                "content/notes/Caf\u00e9.md", "content/notes/Cafe\u0301.md"),
    "separator": ("a/b", "a:b", "content/notes/ab.md", "content/notes/ab.md"),
}


@pytest.mark.parametrize("legacy", [False, True], ids=["yaml", "legacy-fence"])
@pytest.mark.parametrize("kept", ["second", "first"], ids=["kept-B", "kept-A"])
@pytest.mark.parametrize("shape", OLD_BUNDLE_SHAPES.values(), ids=OLD_BUNDLE_SHAPES.keys())
def test_an_old_collided_bundle_restores_the_body_it_kept_to_its_own_note(
    tmp_path, shape, kept, legacy, dest
):
    """Review round 1: on a case-sensitive filesystem B's path is missing, so
    refusing A alone lost B's body too ("2 failed", where base at least kept
    it under A's title). Each item now takes the member whose path matches
    its own NFC-normalized and casefolded, and the id decides: the note the
    member belongs to comes back with its own title and body, the other
    fails with both ids named, C imports. Which note the one member holds
    depends on the old export's write order, so both are run.

    Review round 2, N4: the refusal names the member actually read (A's
    path), not the refused item's own path, which the zip does not hold.
    """
    a_title, b_title, a_path, b_path = shape
    a_id, b_id, c_id = "note-a-1111", "note-b-2222", "note-c-3333"
    if kept == "second":
        kept_id, kept_title, lost_id = b_id, b_title, a_id
    else:
        kept_id, kept_title, lost_id = a_id, a_title, b_id
    kept_file = _note_file(kept_id, kept_title, "Kept body", legacy=legacy)
    c_file = _note_file(c_id, "Unrelated", "Body of C", legacy=legacy)
    bundle = _bundle(
        tmp_path / "old.zip",
        [
            (a_id, a_title, a_path, ""),
            (b_id, b_title, b_path, ""),
            (c_id, "Unrelated", "content/notes/Unrelated.md", ""),
        ],
        members={a_path: kept_file, "content/notes/Unrelated.md": c_file},
    )
    success, status = _import_raw(dest, bundle)

    assert success is True
    result = status.result_snapshot(ContentType.NOTE)
    assert (result.successful, result.failed) == (2, 1), status.warnings
    [reason] = [w for w in status.warnings if lost_id in w]
    assert kept_id in reason, reason
    assert f"its file {a_path} holds" in reason, reason
    contents = {n["title"]: n["content"] for n in dest["chachanotes_db"].list_notes(limit=10)}
    assert contents == {kept_title: "Kept body", "Unrelated": "Body of C"}


@pytest.mark.parametrize(
    "file_id, manifest_id",
    [("7", "7"), (7, "7")],
    ids=["quoted", "yaml-int"],
)
def test_importer_accepts_a_matching_id_and_a_file_without_one(
    tmp_path, file_id, manifest_id, dest
):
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
    success, status = _import_raw(dest, bundle)

    assert success is True, status.warnings
    assert status.result_snapshot(ContentType.NOTE).successful == 2, status.warnings
    contents = {n["title"]: n["content"] for n in dest["chachanotes_db"].list_notes(limit=10)}
    assert contents == {"Typed id": "Typed body", "No id": "# No id\n\nPlain body"}


@pytest.mark.parametrize("raw_id", ["010", "0755", "12:30", "true"])
def test_an_id_yaml_would_type_is_compared_as_written(tmp_path, raw_id, dest):
    """Review round 1: YAML 1.1 reads an unquoted ``010`` as 8, ``0755`` as
    493, ``12:30`` as 750 and ``true`` as True; ``str()`` of that never equals
    the manifest id, so such a file was refused. It is read as written."""
    text = f"---\nid: {raw_id}\ntitle: Typed\n---\n\nTyped body\n"
    bundle = _bundle(tmp_path / "typed.zip", [(raw_id, "Typed", "content/notes/t.md", text)])
    success, status = _import_raw(dest, bundle)

    assert success is True, status.warnings
    assert status.result_snapshot(ContentType.NOTE).successful == 1, status.warnings
    assert [n["content"] for n in dest["chachanotes_db"].list_notes(limit=5)] == ["Typed body"]


@pytest.mark.parametrize(
    "block",
    [
        'id: ""',
        "id:",
        "id: null",
        "id: ''\ntitle: Empty: legacy",
        "id: null\ntitle: X: y",
        "id: ~\ntitle: X: y",
    ],
    ids=["empty-string", "bare", "null", "legacy-empty", "legacy-null", "legacy-tilde"],
)
def test_an_empty_or_null_id_is_no_id(tmp_path, block, dest):
    """An empty or null ``id`` names no note, on the YAML path and the legacy
    fence path alike (an unquoted ``title: X: y`` sends a block to the
    legacy path), so the file imports as one without an id would."""
    text = f"---\n{block}\n---\n\nEmpty-id body\n"
    bundle = _bundle(tmp_path / "e.zip", [("real-id", "Empty", "content/notes/e.md", text)])
    success, status = _import_raw(dest, bundle)

    assert success is True, status.warnings
    assert status.result_snapshot(ContentType.NOTE).successful == 1, status.warnings
