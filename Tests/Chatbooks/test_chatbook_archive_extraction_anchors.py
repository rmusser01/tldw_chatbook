"""Chatbook member names and bundle paths are refused by name (TASK-46458).

A chatbook is a ZIP someone else made: every member name and every path its
manifest or conversation files name is untrusted text.

* The archive check refused only a FIRST member component ending in ``:``.
  ``x/D:dir/evil.txt`` passed, and on Windows ``extract_dir.joinpath(*parts)``
  became ``D:dir\\evil.txt``, outside the extraction directory. Preview
  extracts too. Device names (``NUL``, ``CONIN$``, ``COM1.txt``), stream names
  (``a:b``) and trailing dots or spaces passed as well.
* The attachment reader resolved the attachment path before its containment
  check, so on Windows ``//host/share/x.png`` was opened, which sends the
  user's credentials to that host, and a failed read echoed the OSError text.
  The note reader and the conversation/kept-briefing path helper made the
  same kind of call on an anchored path before refusing it.

* Review pass 1: a manifest or attachment path naming a device
  (``content/notes/CONIN$``) still reached ``resolve()``/``stat`` in all three
  readers, which opens the device on Windows. And refusing a device-named
  member refused bundles the app made itself: a note titled "Aux" was
  exported as ``content/notes/Aux.md``. Now a member with a device name or
  a control character (the creator kept both from titles) is left out with
  a warning, the readers refuse such a path by name, and the creator names
  that note from its id.

Every test drives real ZIPs through the real entry points. None opens a
Windows device or contacts a host: the extraction's two write seams are
guarded so a device-named or outside target is recorded and refused without
the real call, and the path probes record and refuse any call on a path that
names ``host.invalid`` (a reserved name), leaves the bundle, or maps to a
device.

Platforms: the drive-letter rows and the lexical-containment row are
Windows-only, since POSIX has no drives. The colon, device-name, reserved
character, raw-name and trailing-dot rows run on Linux too and pin the name
rule there; on Linux those names are plain file names, so the rows guard
portability, not an escape (the backslash raw-name row was already refused
there). The attachment and note rows run everywhere: ``//host...`` is an
absolute POSIX path, and the backslash forms are refused by the Windows rule
on every platform.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from Tests.Chatbooks.factories import ContentItemFactory, ManifestFactory
from Tests.Chatbooks.test_chatbook_keywords_round_trip import (
    _add_note,
    _db_trio,
    _export,
)
from tldw_chatbook.Chatbooks import chatbook_importer as importer_module
from tldw_chatbook.Chatbooks.chatbook_importer import ChatbookImporter, ImportStatus
from tldw_chatbook.Chatbooks.chatbook_models import ChatbookVersion, ContentType
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

# ``bootstrap_profile``: the importer resolves its private temp root through
# ``get_user_data_dir()`` at construction.
pytestmark = [pytest.mark.integration, pytest.mark.bootstrap_profile]

UNC_HOST = "host.invalid"
PNG_LEGACY = b"png-bytes-position-0"
PNG_POS1 = b"png-bytes-position-1"
PNG_POS2 = b"png-bytes-position-2"

# The test's own copy, so a broken product list cannot weaken the guard.
_GUARD_DEVICE_STEMS = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
    f"{port}{digit}" for port in ("COM", "LPT") for digit in "0123456789¹²³"
}


class _GuardRefused(Exception):
    """Raised by a guard in place of a write or path call it must not make."""


def _device_like(part: str) -> bool:
    return part.split(".", 1)[0].rstrip(" ").upper() in _GUARD_DEVICE_STEMS


def _path_text(path: object) -> str:
    try:
        return os.fsdecode(path)  # type: ignore[arg-type]
    except TypeError:  # an int file descriptor
        return ""


_WRITE_OPEN_FLAGS = (
    os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
)


def _patch_os_func(monkeypatch: pytest.MonkeyPatch, name: str, wrapper) -> None:
    """Monkeypatch ``os.<name>`` while preserving POSIX ``supports_*`` sets.

    ``private_paths._posix_guards_available()`` checks membership of ``os.open``
    and ``os.stat`` in ``os.supports_dir_fd`` and ``os.supports_follow_symlinks``;
    replacing those callables without carrying their capability membership breaks
    POSIX private-path guards during the test.
    """
    real = getattr(os, name)
    monkeypatch.setattr(os, name, wrapper)
    for attr in ("supports_dir_fd", "supports_follow_symlinks"):
        supported = getattr(os, attr, None)
        if supported is not None and real in supported:
            monkeypatch.setattr(os, attr, set(supported) | {wrapper})


def _guard_writes(monkeypatch: pytest.MonkeyPatch, root: Path) -> list[str]:
    """Guard the extraction's write seams; return the refused targets.

    A target outside ``root``, or with a device-named or colon component, is
    recorded and refused without the real call. Anything else proceeds: it
    is inside the importer's private temp root.
    """
    attempts: list[str] = []
    root_parts = Path(root).parts
    real_open = os.open
    real_secure = importer_module.secure_private_directory

    def refused(path: object) -> bool:
        parts = Path(_path_text(path)).parts
        if parts[: len(root_parts)] != root_parts:
            return True
        return any(
            ":" in part or _device_like(part) for part in parts[len(root_parts) :]
        )

    def guarded_open(path, flags, mode=0o777, *args, **kwargs):
        # On POSIX, private_paths/storage_admission use read-only ``os.open``
        # (``O_RDONLY | O_DIRECTORY``) and ``dir_fd`` component walks outside
        # the extraction temp root; only guard writes and unsafe components.
        if kwargs.get("dir_fd") is not None:
            text = _path_text(path)
            if text and any(
                ":" in part or _device_like(part) for part in Path(text).parts
            ):
                attempts.append(text)
                raise _GuardRefused(f"os.open {text!r}")
            return real_open(path, flags, mode, *args, **kwargs)
        text = _path_text(path)
        if text == os.devnull:
            return real_open(path, flags, mode, *args, **kwargs)
        is_write = bool(flags & _WRITE_OPEN_FLAGS)
        parts = Path(text).parts
        inside_root = parts[: len(root_parts)] == root_parts
        if (is_write and not inside_root) or (
            inside_root
            and any(
                ":" in part or _device_like(part) for part in parts[len(root_parts) :]
            )
        ):
            attempts.append(text)
            raise _GuardRefused(f"os.open {text!r}")
        return real_open(path, flags, mode, *args, **kwargs)

    def guarded_secure(path, *args, **kwargs):
        if refused(path):
            attempts.append(_path_text(path))
            raise _GuardRefused(f"secure_private_directory {_path_text(path)!r}")
        return real_secure(path, *args, **kwargs)

    _patch_os_func(monkeypatch, "open", guarded_open)
    monkeypatch.setattr(importer_module, "secure_private_directory", guarded_secure)
    return attempts


def _record_path_calls(monkeypatch: pytest.MonkeyPatch, flagged) -> list[str]:
    """Record and refuse ``resolve``/``stat``/``lstat`` on a flagged path.

    Only the path a caller asks for is checked: POSIX ``realpath`` lstats
    every ancestor of an allowed path, which is not the caller's call.
    """
    calls: list[str] = []
    inside_resolve: list[bool] = []
    real_resolve = pathlib.Path.resolve
    real_stat = os.stat
    real_lstat = os.lstat

    def check(name: str, path: object) -> None:
        text = _path_text(path)
        if text and not inside_resolve and flagged(text):
            calls.append(f"{name} {text}")
            raise _GuardRefused(f"{name} reached {text!r}")

    def resolve(self, strict=False):
        check("resolve", self)
        inside_resolve.append(True)
        try:
            return real_resolve(self, strict=strict)
        finally:
            inside_resolve.pop()

    def stat_(path, *args, **kwargs):
        check("stat", path)
        return real_stat(path, *args, **kwargs)

    def lstat_(path, *args, **kwargs):
        check("lstat", path)
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "resolve", resolve)
    _patch_os_func(monkeypatch, "stat", stat_)
    _patch_os_func(monkeypatch, "lstat", lstat_)
    return calls


def _names_host(text: str) -> bool:
    return UNC_HOST in text


def _device_mapped(text: str) -> bool:
    """Whether ``text`` may name a Windows device.

    By name on every platform, and on Windows also by GetFullPathNameW
    (``nt._getfullpathname``), which is lexical and opens nothing: it maps a
    device name to ``\\\\.\\NAME`` (``aux:x`` included).
    """
    if any(_device_like(part) for part in Path(text).parts):
        return True
    if os.name != "nt":
        return False
    import nt

    try:
        return nt._getfullpathname(text).startswith("\\\\.\\")
    except (OSError, ValueError):
        return False


def _record_device_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record and refuse any path call on a device-mapped path.

    ``resolve``, ``stat`` and ``lstat``, plus ``ntpath._getfinalpathname``
    (the ``CreateFileW`` inside Windows ``resolve()``): the call is refused
    before the real one, so no device is opened.
    """
    calls: list[str] = []

    def guard(name: str, real):
        def guarded(path, *args, **kwargs):
            text = _path_text(path)
            if text and _device_mapped(text):
                calls.append(f"{name} {text}")
                raise _GuardRefused(f"{name} reached {text!r}")
            return real(path, *args, **kwargs)

        return guarded

    monkeypatch.setattr(pathlib.Path, "resolve", guard("resolve", pathlib.Path.resolve))
    _patch_os_func(monkeypatch, "stat", guard("stat", os.stat))
    _patch_os_func(monkeypatch, "lstat", guard("lstat", os.lstat))
    if os.name == "nt":
        import ntpath

        monkeypatch.setattr(
            ntpath,
            "_getfinalpathname",
            guard("_getfinalpathname", ntpath._getfinalpathname),
        )
    return calls


def _unused_drive_letter(*taken: str) -> str:
    """A drive letter that is neither ``taken`` nor mounted (a stat only)."""
    for letter in "QRSTUVWXYZ":
        if f"{letter}:" not in taken and not os.path.exists(f"{letter}:\\"):
            return letter
    pytest.skip("no unused drive letter on this machine")


def _dest_db_paths(tmp_path: Path) -> dict[str, str]:
    dest_dir = tmp_path / "dest"
    dest_dir.mkdir()
    return {
        "ChaChaNotes": str(dest_dir / "ChaChaNotes.db"),
        "Media": str(dest_dir / "Client_Media_DB.db"),
        "Prompts": str(dest_dir / "Prompts_DB.db"),
    }


def _bundle_with_member(
    path: Path, member: str, *, raw: bool = False, also: tuple[str, ...] = ()
) -> None:
    """A valid empty-manifest bundle plus one extra member (and ``also``).

    ``raw`` stores the name byte for byte: ``ZipInfo(name)`` would cut it at
    NUL and, on Windows, turn ``\\`` into ``/`` before writing.
    """
    manifest = ManifestFactory.create(
        name="Member names", version=ChatbookVersion.V1
    ).to_dict()
    info = zipfile.ZipInfo(member)
    if raw:
        info.filename = member
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr(info, b"payload written by a crafted member")
        for extra in also:
            archive.writestr(extra, b"another member")


# --- P1: member names ---------------------------------------------------------

_DRIVE_MEMBERS = [
    pytest.param("x/{L}:dir/evil.txt", id="mid-path-drive"),
    pytest.param("{L}:x/evil.txt", id="drive-relative-first-part"),
]
_REFUSED_NAME_MEMBERS = [
    pytest.param("x/a:b", id="stream-or-drive-a"),
    pytest.param("x/ab:stream", id="alternate-data-stream"),
    pytest.param("content/trailing.", id="trailing-dot"),
    pytest.param("content/trailing ", id="trailing-space"),
    pytest.param("content/a<b", id="reserved-less-than"),
    pytest.param("content/a>b", id="reserved-greater-than"),
    pytest.param('content/a"b', id="reserved-quote"),
    pytest.param("content/a|b", id="reserved-pipe"),
    pytest.param("content/a?b", id="reserved-question-mark"),
    pytest.param("content/a*b", id="reserved-asterisk"),
]
# Device names and control characters are left out of the extraction, not
# refused: an older export named a note's file after its title, so a note
# titled "Aux" was ``Aux.md`` (TASK-46458 review).
_LEFT_OUT_MEMBERS = [
    pytest.param("content/NUL", id="nul"),
    pytest.param("content/conin$.json", id="conin-extension-lowercase"),
    pytest.param("content/COM¹.txt", id="superscript-com"),
    pytest.param("content/lpt0", id="lpt0"),
    pytest.param("content/aux .md", id="trailing-space-before-dot"),
    pytest.param("NUL/x.txt", id="directory-component"),
    pytest.param("content/notes/Aux.md", id="older-export-note"),
    pytest.param("content/notes/bell\x07.md", id="control-character"),
]


def _member_for(template: str, importer: ChatbookImporter) -> str:
    if "{L}" not in template:
        return template
    if os.name != "nt":
        pytest.skip("drive letters are Windows-only")
    return template.replace("{L}", _unused_drive_letter(Path(importer.temp_dir).drive))


def _assert_refused_before_any_write(
    importer, bundle, monkeypatch, refusal: str = "Unsafe archive member path"
) -> None:
    temp_root = Path(importer.temp_dir)
    before = sorted(os.listdir(temp_root))
    attempts = _guard_writes(monkeypatch, temp_root)

    manifest, preview_error = importer.preview_chatbook(bundle)
    status = ImportStatus()
    ok, message = importer.import_chatbook(bundle, import_status=status)

    # Before the fix the drive rows reached the guard here with a target on
    # the other drive (``Q:dir``).
    assert attempts == []
    assert manifest is None
    assert preview_error is not None and refusal in preview_error
    assert ok is False
    assert refusal in message, message
    with pytest.raises(ValueError, match=refusal):
        importer._preflight_archive(bundle)
    assert sorted(os.listdir(temp_root)) == before


@pytest.mark.parametrize("template", _DRIVE_MEMBERS + _REFUSED_NAME_MEMBERS)
def test_a_crafted_member_name_is_refused_by_preview_and_import_before_any_write(
    tmp_path, monkeypatch, template
):
    """Preflight, preview and import all refuse the bundle before anything is
    written: no guarded write was even attempted, and the importer's temp
    root holds what it held before."""
    importer = ChatbookImporter(_dest_db_paths(tmp_path))
    bundle = tmp_path / "crafted.zip"
    _bundle_with_member(bundle, _member_for(template, importer))
    _assert_refused_before_any_write(importer, bundle, monkeypatch)


@pytest.mark.parametrize(
    "raw_name",
    [
        pytest.param("content/a\x00evil", id="nul-byte"),
        pytest.param("..\\x", id="backslash-parent"),
        pytest.param("a\\..\\..\\x", id="backslash-parent-mid-path"),
    ],
)
def test_a_raw_member_name_is_judged_by_its_stored_name(
    tmp_path, monkeypatch, raw_name
):
    """``ZipInfo`` cuts a name at NUL, and reads ``\\`` as ``/`` only on
    Windows. The stored name decides, with ``\\`` a separator everywhere, so
    ``..\\x`` is ``../x`` on every platform."""
    importer = ChatbookImporter(_dest_db_paths(tmp_path))
    bundle = tmp_path / "raw.zip"
    _bundle_with_member(bundle, raw_name, raw=True)
    with zipfile.ZipFile(bundle) as archive:
        assert raw_name in [member.orig_filename for member in archive.infolist()]
    _assert_refused_before_any_write(importer, bundle, monkeypatch)


def test_backslash_and_slash_names_of_one_path_are_refused_as_duplicates(
    tmp_path, monkeypatch
):
    """``a\\b`` and ``a/b`` are one path on Windows, so they must collide
    everywhere rather than extract as two files on Linux."""
    importer = ChatbookImporter(_dest_db_paths(tmp_path))
    bundle = tmp_path / "duplicate.zip"
    # One write session: appending rewrites the central directory from
    # ``ZipInfo.filename``, which Windows has already turned into ``a/b``.
    _bundle_with_member(bundle, "content/a\\b", raw=True, also=("content/a/b",))
    with zipfile.ZipFile(bundle) as archive:
        stored = [member.orig_filename for member in archive.infolist()]
    assert {"content/a\\b", "content/a/b"} <= set(stored), stored
    _assert_refused_before_any_write(
        importer, bundle, monkeypatch, "Unsafe or duplicate archive member path"
    )


def _rezip_with_backslashes(source: Path, target: Path) -> None:
    """Re-zip every member with ``\\`` separators, as Windows PowerShell's
    ``Compress-Archive`` stores them."""
    with zipfile.ZipFile(source) as original:
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as rezipped:
            for member in original.infolist():
                info = zipfile.ZipInfo(member.filename.replace("/", "\\"))
                info.filename = member.filename.replace("/", "\\")
                info.external_attr = member.external_attr
                rezipped.writestr(info, original.read(member))


def test_a_real_export_rezipped_with_backslashes_previews_and_imports(tmp_path):
    """A chatbook unzipped, edited and re-zipped with Windows' own tool stores
    ``content\\notes\\x.md``. It opens on every platform."""
    source = _db_trio(tmp_path / "source", "anchors-backslash")
    title = "Backslash zipped"
    note_id = _add_note(source["chachanotes_db"], title, [])
    export = _export(source, {ContentType.NOTE: [note_id]}, tmp_path / "real.zip")
    bundle = tmp_path / "rezipped.zip"
    _rezip_with_backslashes(export, bundle)
    with zipfile.ZipFile(bundle) as archive:
        stored = [member.orig_filename for member in archive.infolist()]
    assert any(name.startswith("content\\notes\\") for name in stored), stored

    db_paths = _dest_db_paths(tmp_path)
    importer = ChatbookImporter(db_paths)
    manifest, error = importer.preview_chatbook(bundle)
    assert error is None and manifest is not None
    status = ImportStatus()
    ok, message = importer.import_chatbook(bundle, import_status=status)
    assert ok is True, message
    assert (status.errors, status.warnings) == ([], [])
    assert _note_titles(db_paths) == [title]


def test_the_conflict_scan_reads_a_backslash_named_member(tmp_path):
    """The scan reads a conversation's name from its member by the manifest
    path: a member stored as ``content\\conversations\\...`` must be found."""
    stamp = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    item = ContentItemFactory.create(
        ContentType.CONVERSATION,
        item_id="c1",
        title="Conv A",
        created_at=stamp,
        updated_at=stamp,
        file_path="content/conversations/conversation_c1.json",
    )
    manifest = ManifestFactory.create(
        name="Scan", content_items=[item], version=ChatbookVersion.V1
    )
    bundle = tmp_path / "scan.zip"
    stored = "content\\conversations\\conversation_c1.json"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest.to_dict()))
        info = zipfile.ZipInfo(stored)
        info.filename = stored
        archive.writestr(info, json.dumps({"name": "Conv A"}))
    importer = ChatbookImporter(_dest_db_paths(tmp_path))
    with zipfile.ZipFile(bundle) as archive:
        parsed, _data = importer._preflight_archive(archive)
        keys = importer._scan_conflict_keys(archive, parsed)
    assert keys[ContentType.CONVERSATION] == [("Conv A", "Conv A")]


@pytest.mark.parametrize("member", _LEFT_OUT_MEMBERS)
def test_an_unwritable_member_is_left_out_and_the_bundle_still_opens(
    tmp_path, monkeypatch, member
):
    """Preview and import open the bundle, never write or touch the device
    name, and both say which file is left out."""
    importer = ChatbookImporter(_dest_db_paths(tmp_path))
    bundle = tmp_path / "device.zip"
    _bundle_with_member(bundle, member)
    temp_root = Path(importer.temp_dir)
    before = sorted(os.listdir(temp_root))
    attempts = _guard_writes(monkeypatch, temp_root)
    device_calls = _record_device_calls(monkeypatch)

    preview_warnings: list[str] = []
    manifest, preview_error = importer.preview_chatbook(bundle, preview_warnings)
    status = ImportStatus()
    importer.import_chatbook(bundle, import_status=status)

    assert (attempts, device_calls) == ([], [])
    assert preview_error is None and manifest is not None
    shown = member.replace("\x07", "?")
    expected = f"Skipped bundle file(s) with a reserved Windows name: {shown}"
    assert preview_warnings == [expected]
    assert status.warnings[:1] == [expected]
    assert sorted(os.listdir(temp_root)) == before


@pytest.mark.skipif(os.name != "nt", reason="drive letters are Windows-only")
def test_extraction_checks_the_joined_target_by_name_even_if_the_name_rule_misses(
    tmp_path, monkeypatch
):
    """Second line of defence: with the component rule switched off (the
    member then passes ``_validated_archive_parts``), the extraction still
    refuses a member whose join leaves the directory, before it creates or
    opens anything."""
    importer = ChatbookImporter(_dest_db_paths(tmp_path))
    letter = _unused_drive_letter(Path(importer.temp_dir).drive)
    member = f"x/{letter}:dir/evil.txt"
    bundle = tmp_path / "crafted.zip"
    _bundle_with_member(bundle, member)
    monkeypatch.setattr(
        importer_module, "is_refused_member_component", lambda _part: False
    )
    assert ChatbookImporter._validated_archive_parts(zipfile.ZipInfo(member)) == (
        "x",
        f"{letter}:dir",
        "evil.txt",
    )
    extract_dir = importer._create_extract_dir("anchors_")
    attempts = _guard_writes(monkeypatch, Path(importer.temp_dir))
    try:
        with pytest.raises(ValueError, match="Unsafe archive member path"):
            importer._extract_private_archive(bundle, extract_dir)
        assert attempts == []
        assert os.listdir(extract_dir) == []
    finally:
        shutil.rmtree(extract_dir, ignore_errors=True)


@pytest.mark.parametrize(
    ("name", "is_device"),
    [
        ("NUL", True),
        ("con.json", True),
        ("COM1 .txt", True),
        ("aux:stream", True),
        ("CONOUT$", True),
        ("lpt³.md", True),
        ("LPT0", True),
        ("prn. ", True),
        ("NULL", False),
        ("COM10", False),
        ("console.md", False),
        ("a.NUL", False),
        ("COM⁴", False),
    ],
)
def test_the_device_name_rule_reads_the_part_before_the_first_dot_or_colon(
    name, is_device
):
    from tldw_chatbook.Chatbooks.archive_paths import is_windows_device_name

    assert is_windows_device_name(name) is is_device


def test_a_real_export_with_a_dotted_and_colon_title_still_previews_and_imports(
    tmp_path,
):
    """The new name rule refuses no name the creator writes: the creator
    drops ``:`` from a note title and keeps its dots."""
    source = _db_trio(tmp_path / "source", "anchors-source")
    title = "Ideas... for later: part 1"
    note_id = _add_note(source["chachanotes_db"], title, [])
    bundle = _export(source, {ContentType.NOTE: [note_id]}, tmp_path / "real.zip")

    db_paths = _dest_db_paths(tmp_path)
    importer = ChatbookImporter(db_paths)
    manifest, error = importer.preview_chatbook(bundle)
    assert error is None and manifest is not None
    status = ImportStatus()
    ok, message = importer.import_chatbook(bundle, import_status=status)
    assert ok is True, message
    assert status.errors == [], status.errors
    titles = [
        row["title"]
        for row in CharactersRAGDB(db_paths["ChaChaNotes"], "anchors-check").list_notes(
            limit=10
        )
    ]
    assert titles == [title]


# --- P2: attachment paths -----------------------------------------------------


def _image_bundle(tmp_path: Path) -> Path:
    """A real export of one message carrying three images."""
    source = _db_trio(tmp_path / "source", "anchors-images")
    db = source["chachanotes_db"]
    conv_id = db.add_conversation({"title": "Anchored Attachments"})
    db.add_message(
        {
            "conversation_id": conv_id,
            "sender": "user",
            "content": "look at these",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "image_data": PNG_LEGACY,
            "image_mime_type": "image/png",
        }
    )
    message_id = str(db.get_messages_for_conversation(conv_id)[0]["id"])
    db.set_message_attachments(
        message_id,
        [
            {"position": 1, "data": PNG_POS1, "mime_type": "image/png"},
            {"position": 2, "data": PNG_POS2, "mime_type": "image/png"},
        ],
    )
    return _export(
        source, {ContentType.CONVERSATION: [conv_id]}, tmp_path / "images.zip"
    )


def _tamper_attachment(bundle: Path, out: Path, position: int, file_value: str) -> Path:
    with zipfile.ZipFile(bundle) as src, zipfile.ZipFile(out, "w") as dst:
        for item in src.infolist():
            payload = src.read(item.filename)
            if item.filename.startswith(
                "content/conversations/"
            ) and item.filename.endswith(".json"):
                conv = json.loads(payload)
                for entry in conv["messages"][0]["attachments"]:
                    if entry["position"] == position:
                        entry["file"] = file_value
                payload = json.dumps(conv).encode()
            dst.writestr(item, payload)
    return out


@pytest.mark.parametrize(
    "unc",
    [
        pytest.param(f"//{UNC_HOST}/share/x.png", id="forward-slash-unc"),
        pytest.param(f"\\\\{UNC_HOST}\\share\\x.png", id="backslash-unc"),
    ],
)
def test_a_unc_attachment_is_refused_without_any_path_call(tmp_path, monkeypatch, unc):
    """The import skips the anchored attachment with a warning and never
    resolves or stats it; the message and its other images still land."""
    tampered = _tamper_attachment(_image_bundle(tmp_path), tmp_path / "t.zip", 1, unc)
    db_paths = _dest_db_paths(tmp_path)
    importer = ChatbookImporter(db_paths)
    calls = _record_path_calls(monkeypatch, _names_host)

    status = ImportStatus()
    ok, message = importer.import_chatbook(tampered, import_status=status)

    assert calls == []
    assert ok is True, message
    assert any(
        "Skipped attachment outside chatbook archive" in w for w in status.warnings
    )
    dest = CharactersRAGDB(db_paths["ChaChaNotes"], "anchors-check")
    conversation = dest.get_conversation_by_name("Anchored Attachments")[0]
    imported = dest.get_messages_for_conversation(conversation["id"])[0]
    assert imported["image_data"] == PNG_LEGACY
    rows = dest.get_attachments_for_messages([str(imported["id"])]).get(
        str(imported["id"]), []
    )
    assert [(row["position"], row["data"]) for row in rows] == [(2, PNG_POS2)]


_LIMIT = "zz-limit"


@pytest.mark.parametrize(
    "file_value",
    [
        pytest.param(
            f"content/conversations/attachments/{_LIMIT}{'a' * 250}.png",
            id="component-over-255-bytes",
        ),
        pytest.param(
            "content/" + "/".join([f"{_LIMIT}{'b' * 92}"] * 11) + "/x.png",
            id="path-over-1024-bytes",
        ),
        pytest.param(
            "content/" + "/".join([_LIMIT] * 32) + "/x.png", id="deeper-than-32"
        ),
        pytest.param(
            f"content/conversations/attachments/{_LIMIT}{'a' * 192}\\{'b' * 200}.png",
            id="component-over-255-bytes-on-linux-only",
        ),
    ],
)
def test_an_attachment_path_past_the_member_limits_is_skipped_by_name(
    tmp_path, monkeypatch, file_value
):
    """No archive member is that long or deep, so no such file was
    extracted. On Linux ``is_file()`` raised ENAMETOOLONG, which failed the
    conversation with an error naming the profile path; here the attachment
    is skipped before any path call (on Windows it used to read as missing)
    and the rest of the conversation imports. The last row's components are
    200 and 204 bytes split at ``\\``, but Linux reads it as one 405-byte
    component."""
    tampered = _tamper_attachment(
        _image_bundle(tmp_path), tmp_path / "t.zip", 1, file_value
    )
    db_paths = _dest_db_paths(tmp_path)
    calls = _record_path_calls(monkeypatch, lambda text: _LIMIT in text)

    status = ImportStatus()
    ok, message = ChatbookImporter(db_paths).import_chatbook(
        tampered, import_status=status
    )

    assert calls == []
    assert ok is True, message
    shown = file_value if len(file_value) <= 200 else f"{file_value[:197]}..."
    assert f"Skipped attachment outside chatbook archive: {shown}" in status.warnings
    dest = CharactersRAGDB(db_paths["ChaChaNotes"], "anchors-check")
    conversation = dest.get_conversation_by_name("Anchored Attachments")[0]
    imported = dest.get_messages_for_conversation(conversation["id"])[0]
    assert imported["image_data"] == PNG_LEGACY
    rows = dest.get_attachments_for_messages([str(imported["id"])]).get(
        str(imported["id"]), []
    )
    assert [(row["position"], row["data"]) for row in rows] == [(2, PNG_POS2)]


@pytest.mark.parametrize(
    "anchored",
    [
        pytest.param(f"\\\\{UNC_HOST}", id="server-only"),
        pytest.param(f"//{UNC_HOST}", id="server-only-forward"),
        pytest.param(f"\\\\?\\UNC\\{UNC_HOST}\\share\\x.png", id="extended-unc"),
        pytest.param(f"//?/UNC/{UNC_HOST}/share/x.png", id="extended-unc-forward"),
        pytest.param(f"\\\\.\\{UNC_HOST}\\x.png", id="device-prefix"),
        pytest.param("\\rooted.png", id="rooted-backslash"),
        pytest.param("/rooted.png", id="rooted-slash"),
        pytest.param("Q:drive-relative.png", id="drive-relative"),
    ],
)
def test_every_anchored_attachment_form_is_refused_before_any_path_call(
    tmp_path, monkeypatch, anchored
):
    """Only the extraction root itself is resolved; the anchored entry is
    refused by name."""
    extract_dir = tmp_path / "extract"
    extract_dir.mkdir()
    allowed = str(extract_dir)
    status = ImportStatus()
    # A context, not the test-wide patch: fixture teardown stats other paths.
    with monkeypatch.context() as patch:
        calls = _record_path_calls(patch, lambda text: text != allowed)
        image_kwargs, rows = ChatbookImporter._load_message_attachments(
            extract_dir, {"attachments": [{"file": anchored, "position": 1}]}, status
        )
    assert calls == []
    assert (image_kwargs, rows) == ({}, [])
    assert status.warnings == [
        f"Skipped attachment outside chatbook archive: {anchored}"
    ]


def test_an_attachment_read_failure_reports_fixed_text(tmp_path, monkeypatch):
    """The read error's text names the resolved profile path; the warning
    carries only the bundle's own relative path."""
    extract_dir = tmp_path / "extract"
    relative = "content/conversations/attachments/m-1.png"
    (extract_dir / relative).parent.mkdir(parents=True)
    (extract_dir / relative).write_bytes(PNG_POS1)
    secret = str(tmp_path / "profile-secret-46458")

    def failing_read(self):
        raise PermissionError(13, "Permission denied", secret)

    status = ImportStatus()
    with monkeypatch.context() as patch:
        patch.setattr(pathlib.Path, "read_bytes", failing_read)
        ChatbookImporter._load_message_attachments(
            extract_dir, {"attachments": [{"file": relative, "position": 1}]}, status
        )
    assert status.warnings == [f"Failed to read attachment file: {relative}"]
    assert not any("profile-secret-46458" in w for w in status.warnings)


def test_a_very_long_attachment_path_is_bounded_in_the_warning(tmp_path):
    extract_dir = tmp_path / "extract"
    extract_dir.mkdir()
    status = ImportStatus()
    ChatbookImporter._load_message_attachments(
        extract_dir,
        {"attachments": [{"file": "../" + "a" * 5000, "position": 1}]},
        status,
    )
    assert len(status.warnings) == 1
    assert len(status.warnings[0]) < 300


# --- P2's class: manifest file paths ------------------------------------------


def test_a_drive_relative_manifest_path_is_refused_before_resolve(
    tmp_path, monkeypatch
):
    """``D:x`` is not absolute and ``validate_filename`` accepts ``D:``, so it
    reached ``resolve()``, which opens a path on that drive (a mapped network
    drive included). The conversation and kept-briefing helper refuses it by
    name now."""
    letter = _unused_drive_letter() if os.name == "nt" else "Q"
    base = tmp_path / "extract"
    base.mkdir()
    with monkeypatch.context() as patch:
        calls = _record_path_calls(patch, lambda text: f"{letter}:" in text)
        with pytest.raises(ValueError, match="must be relative"):
            ChatbookImporter._safe_manifest_relative_path(base, f"{letter}:conv.json")
    assert calls == []


def _note_bundle(path: Path, escaping_file_path: str, *members: str) -> None:
    """An inside note plus one at ``escaping_file_path``; ``members`` are
    stored as extra note files."""
    stamp = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    items = [
        ContentItemFactory.create(
            ContentType.NOTE,
            item_id=item_id,
            title=title,
            tags=[],
            created_at=stamp,
            updated_at=stamp,
            file_path=file_path,
        )
        for item_id, title, file_path in (
            ("inside-note", "Inside Note", "content/notes/inside-note.md"),
            ("unc-note", "UNC Note", escaping_file_path),
        )
    ]
    manifest = ManifestFactory.create(
        name="Note anchors", content_items=items, version=ChatbookVersion.V1
    ).to_dict()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr(
            "content/notes/inside-note.md",
            "---\nid: inside-note\ntitle: Inside Note\n---\n\nInside body\n",
        )
        for member in members:
            archive.writestr(member, "---\ntitle: Second Note\n---\n\nbody\n")


@pytest.mark.parametrize(
    "unc",
    [
        pytest.param(f"//{UNC_HOST}/share/n.md", id="forward-slash-unc"),
        pytest.param(f"\\\\{UNC_HOST}\\share\\n.md", id="backslash-unc"),
    ],
)
def test_a_unc_note_path_is_refused_without_any_path_call(tmp_path, monkeypatch, unc):
    db_paths = _dest_db_paths(tmp_path)
    importer = ChatbookImporter(db_paths)
    bundle = tmp_path / "notes.zip"
    _note_bundle(bundle, unc)
    calls = _record_path_calls(monkeypatch, _names_host)

    status = ImportStatus()
    ok, message = importer.import_chatbook(bundle, import_status=status)

    assert calls == []
    assert ok is True, message
    note_result = status.result_for(ContentType.NOTE)
    assert (note_result.successful, note_result.failed) == (1, 1)
    assert any("unc-note" in e and "must be relative" in e for e in status.errors)


# --- Device names at the readers (TASK-46458 review) --------------------------
#
# Extraction leaves a device-named member out, but a manifest or attachment
# path can still name one, and ``resolve()``/``stat`` open it (on Windows,
# ``CreateFileW`` on ``\\.\CONIN$``). Each reader refuses such a name first.


@pytest.mark.parametrize(
    "relative",
    [
        "content/conversations/attachments/COM1.png",
        "content/conversations/attachments/conin$.png",
        "NUL",
    ],
)
def test_a_device_named_attachment_is_refused_before_any_path_call(
    tmp_path, monkeypatch, relative
):
    extract_dir = tmp_path / "extract"
    extract_dir.mkdir()
    status = ImportStatus()
    with monkeypatch.context() as patch:
        calls = _record_device_calls(patch)
        image_kwargs, rows = ChatbookImporter._load_message_attachments(
            extract_dir, {"attachments": [{"file": relative, "position": 1}]}, status
        )
    assert calls == []
    assert (image_kwargs, rows) == ({}, [])
    assert status.warnings == [
        f"Skipped attachment outside chatbook archive: {relative}"
    ]


@pytest.mark.parametrize(
    "relative",
    [
        "content/conversations/CONIN$.json",
        "content/conversations/COM1 .json",
        "content/conversations/COM¹.json",
        "content/kept_briefings/conout$.json",
    ],
)
def test_a_device_named_manifest_path_is_refused_before_any_path_call(
    tmp_path, monkeypatch, relative
):
    """``validate_filename`` refuses ``CON`` and ``NUL`` but none of these."""
    base = tmp_path / "extract"
    base.mkdir()
    with monkeypatch.context() as patch:
        calls = _record_device_calls(patch)
        with pytest.raises(ValueError, match="cannot name a device"):
            ChatbookImporter._safe_manifest_relative_path(base, relative)
    assert calls == []


def _note_titles(db_paths: dict[str, str]) -> list[str]:
    db = CharactersRAGDB(db_paths["ChaChaNotes"], "anchors-check")
    return sorted(row["title"] for row in db.list_notes(limit=10))


@pytest.mark.parametrize(
    ("second_file_path", "members"),
    [
        pytest.param("content/notes/CONIN$.md", (), id="path-only"),
        pytest.param(
            "content/notes/Aux.md", ("content/notes/Aux.md",), id="older-export"
        ),
    ],
)
def test_a_device_named_note_reports_missing_and_the_rest_imports(
    tmp_path, monkeypatch, second_file_path, members
):
    """An older export with a note titled "Aux" holds ``content/notes/Aux.md``.
    The bundle opens, the inside note lands, that note alone is reported
    missing, and nothing writes or touches the device name."""
    db_paths = _dest_db_paths(tmp_path)
    importer = ChatbookImporter(db_paths)
    bundle = tmp_path / "notes.zip"
    _note_bundle(bundle, second_file_path, *members)
    attempts = _guard_writes(monkeypatch, Path(importer.temp_dir))
    device_calls = _record_device_calls(monkeypatch)

    status = ImportStatus()
    ok, message = importer.import_chatbook(bundle, import_status=status)

    assert (attempts, device_calls) == ([], [])
    assert ok is True, message
    assert _note_titles(db_paths) == ["Inside Note"]
    note_result = status.result_for(ContentType.NOTE)
    assert (note_result.successful, note_result.failed) == (1, 1)
    assert f"Note file not found: {second_file_path}" in status.warnings
    assert status.errors == [], status.errors


def test_a_note_titled_with_a_device_name_exports_under_its_id_and_round_trips(
    tmp_path, monkeypatch
):
    """The creator named a note's file from its title, so "Aux" became
    ``Aux.md`` (on Windows the export wrote to the AUX device), and a control
    character stayed in the name. Such a title now gets
    ``note-<sha256(id)[:12]>.md``, and the note imports."""
    from tldw_chatbook.Chatbooks import chatbook_creator as creator_module

    source = _db_trio(tmp_path / "source", "anchors-device-titles")
    titles = ["Aux", "con.txt", "NUL", "bell\x07"]
    note_ids = [_add_note(source["chachanotes_db"], title, []) for title in titles]
    opened_devices: list[str] = []
    real_open = open

    def guarded_open(file, *args, **kwargs):
        text = _path_text(file)
        if text and _device_mapped(text):
            opened_devices.append(text)
            raise _GuardRefused(f"open {text!r}")
        return real_open(file, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(creator_module, "open", guarded_open, raising=False)
        device_calls = _record_device_calls(patch)
        bundle = _export(
            source, {ContentType.NOTE: note_ids}, tmp_path / "device-titles.zip"
        )
    assert (opened_devices, device_calls) == ([], [])

    with zipfile.ZipFile(bundle) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        names = archive.namelist()
    expected = {
        f"content/notes/note-{hashlib.sha256(str(note_id).encode()).hexdigest()[:12]}.md"
        for note_id in note_ids
    }
    assert {item["file_path"] for item in manifest["content_items"]} == expected
    assert expected <= set(names)

    db_paths = _dest_db_paths(tmp_path)
    status = ImportStatus()
    ok, message = ChatbookImporter(db_paths).import_chatbook(
        bundle, import_status=status
    )
    assert ok is True, message
    assert (status.errors, status.warnings) == ([], [])
    assert _note_titles(db_paths) == sorted(titles)


# --- Echoed bundle text (TASK-46458 review pass 2) ----------------------------


@pytest.mark.parametrize(
    ("relative", "warning"),
    [
        pytest.param(
            "content/conversations/attachments/bell\x07.png",
            "Skipped attachment outside chatbook archive: "
            "content/conversations/attachments/bell?.png",
            id="control-character",
        ),
        pytest.param(
            "content/conversations/attachments/x\u202egnp.exe",
            "Attachment file missing from chatbook: "
            "content/conversations/attachments/x?gnp.exe",
            id="bidi-override",
        ),
        pytest.param(
            "content/conversations/attachments/x\u061cy\u2028z\u2029.png",
            "Attachment file missing from chatbook: "
            "content/conversations/attachments/x?y?z?.png",
            id="arabic-letter-mark-and-line-separators",
        ),
    ],
)
def test_an_echoed_attachment_path_shows_controls_and_bidi_marks_as_question_marks(
    tmp_path, relative, warning
):
    extract_dir = tmp_path / "extract"
    extract_dir.mkdir()
    status = ImportStatus()
    ChatbookImporter._load_message_attachments(
        extract_dir, {"attachments": [{"file": relative, "position": 1}]}, status
    )
    assert status.warnings == [warning]


def test_a_missing_note_path_is_echoed_with_bidi_marks_neutralized(tmp_path):
    """A missing note is reported by its bundle path, never the profile
    path it was joined to, and a bidi override shows as ``?``."""
    db_paths = _dest_db_paths(tmp_path)
    bundle = tmp_path / "notes.zip"
    _note_bundle(bundle, "content/notes/\u202edm.txt\u2066.md")
    status = ImportStatus()
    ok, message = ChatbookImporter(db_paths).import_chatbook(
        bundle, import_status=status
    )
    assert ok is True, message
    assert "Note file not found: content/notes/?dm.txt?.md" in status.warnings
    assert not any("\u202e" in text or "\u2066" in text for text in status.warnings)


@pytest.mark.asyncio
async def test_the_import_wizard_lists_the_preview_warnings_as_plain_text(
    monkeypatch,
):
    """The preview step shows the files an import will leave out, before the
    import; a member name holding markup is shown, not parsed."""
    from Tests.Chatbooks.test_chatbook_wizard_blocking_work_off_event_loop import (
        _FakeWizard,
        _StepHost,
    )
    from tldw_chatbook.Chatbooks.chatbook_models import ChatbookManifest
    from tldw_chatbook.UI.Wizards import ChatbookImportWizard as wizard_module
    from tldw_chatbook.UI.Wizards.BaseWizard import WizardStepConfig
    from textual.widgets import Static

    warning = "Skipped bundle file(s) with a reserved Windows name: content/[/]NUL"

    class _Importer:
        def __init__(self, db_paths):
            pass

        def preview_chatbook(self, path, warnings=None):
            warnings.append(warning)
            manifest = ChatbookManifest(
                version=ChatbookVersion.V1, name="Bundle", description="d"
            )
            return manifest, None

    monkeypatch.setattr(wizard_module, "ChatbookImporter", _Importer)
    monkeypatch.setattr(wizard_module, "get_chatbook_database_paths", lambda: {})
    step = wizard_module.PreviewValidationStep(
        wizard=_FakeWizard(**{"file-selection": {"file_path": "b.zip"}}),
        config=WizardStepConfig(id="preview-validation", title="P", step_number=2),
    )
    step.run_worker = lambda work, **kwargs: None  # type: ignore[method-assign]
    async with _StepHost(step).run_test(size=(120, 60)) as pilot:
        await step._load_and_validate_chatbook()
        await pilot.pause()
        shown = [
            str(item.render())
            for item in step.query("#validation-list Static").results(Static)
        ]
    assert f"⚠️ {warning}" in shown, shown


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["manifest", "error"])
async def test_the_import_wizard_shows_bundle_text_holding_markup_as_written(
    monkeypatch, case
):
    """The preview step shows the bundle's name, description and author, and
    a preview error, as written: ``[/]`` used to raise MarkupError and
    ``[b]`` was parsed as bold."""
    from Tests.Chatbooks.test_chatbook_wizard_blocking_work_off_event_loop import (
        _FakeWizard,
        _StepHost,
    )
    from tldw_chatbook.Chatbooks.chatbook_models import ChatbookManifest
    from tldw_chatbook.UI.Wizards import ChatbookImportWizard as wizard_module
    from tldw_chatbook.UI.Wizards.BaseWizard import WizardStepConfig
    from textual.widgets import Static

    class _Importer:
        def __init__(self, db_paths):
            pass

        def preview_chatbook(self, path, warnings=None):
            if case == "error":
                return None, "Bad bundle: x [/] y"
            manifest = ChatbookManifest(
                version=ChatbookVersion.V1,
                name="x [/] y",
                description="has [b]bold[/b] text",
                author="a [i]b",
            )
            return manifest, None

    monkeypatch.setattr(wizard_module, "ChatbookImporter", _Importer)
    monkeypatch.setattr(wizard_module, "get_chatbook_database_paths", lambda: {})
    step = wizard_module.PreviewValidationStep(
        wizard=_FakeWizard(**{"file-selection": {"file_path": "b.zip"}}),
        config=WizardStepConfig(id="preview-validation", title="P", step_number=2),
    )
    step.run_worker = lambda work, **kwargs: None  # type: ignore[method-assign]
    async with _StepHost(step).run_test(size=(120, 60)) as pilot:
        await step._load_and_validate_chatbook()
        await pilot.pause()
        listed = [
            str(item.render())
            for item in step.query("#validation-list Static").results(Static)
        ]
        header = {
            selector: str(step.query_one(selector, Static).render())
            for selector in (
                "#chatbook-title",
                "#chatbook-description",
                "#chatbook-author",
            )
        }
    if case == "error":
        assert listed == ["❌ Bad bundle: x [/] y"], listed
    else:
        assert header == {
            "#chatbook-title": "📚 x [/] y",
            "#chatbook-description": "has [b]bold[/b] text",
            "#chatbook-author": "a [i]b",
        }
        assert not any(text.startswith("❌") for text in listed), listed


def _wizard_step(monkeypatch, step_class, step_id, importer, **wizard_data):
    """A wizard step wired to a stub importer, its worker left unstarted."""
    from Tests.Chatbooks.test_chatbook_wizard_blocking_work_off_event_loop import (
        _FakeWizard,
    )
    from tldw_chatbook.UI.Wizards import ChatbookImportWizard as wizard_module
    from tldw_chatbook.UI.Wizards.BaseWizard import WizardStepConfig

    monkeypatch.setattr(wizard_module, "ChatbookImporter", importer)
    monkeypatch.setattr(wizard_module, "get_chatbook_database_paths", lambda: {})
    step = getattr(wizard_module, step_class)(
        wizard=_FakeWizard(**wizard_data),
        config=WizardStepConfig(id=step_id, title="S", step_number=3),
    )
    step.run_worker = lambda work, **kwargs: None  # type: ignore[method-assign]
    return step


def _plain_manifest():
    from tldw_chatbook.Chatbooks.chatbook_models import ChatbookManifest

    return ChatbookManifest(version=ChatbookVersion.V1, name="B", description="d")


@pytest.mark.asyncio
async def test_the_import_wizard_lists_a_conflict_whose_names_hold_markup_as_written(
    monkeypatch,
):
    """Re-importing a bundle with a note titled ``x [/] y`` lists the
    conflict as written; the title used to raise MarkupError."""
    from Tests.Chatbooks.test_chatbook_wizard_blocking_work_off_event_loop import (
        _StepHost,
    )
    from tldw_chatbook.Chatbooks.chatbook_importer import ImportConflict
    from textual.widgets import Static

    class _Importer:
        def __init__(self, db_paths):
            pass

        def scan_conflicts(self, path):
            return [ImportConflict(ContentType.NOTE, "x [/] y", "x [/] y")], None

    step = _wizard_step(
        monkeypatch,
        "ConflictResolutionStep",
        "conflict-resolution",
        _Importer,
        **{
            "file-selection": {"file_path": "b.zip"},
            "preview-validation": {"manifest": _plain_manifest()},
        },
    )
    async with _StepHost(step).run_test(size=(120, 60)) as pilot:
        await step._scan_conflicts()
        await pilot.pause()
        listed = [
            str(item.render())
            for item in step.query("#conflict-list Static").results(Static)
        ]
    assert listed == ['• Note "x [/] y" — already present as "x [/] y"'], listed


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["returned", "raised"])
async def test_the_import_wizard_shows_a_failure_message_holding_markup_as_written(
    monkeypatch, failure
):
    """An import failure whose message quotes bundle text is shown as
    written, whether the importer returns it or raises it; it used to raise
    MarkupError in the status row."""
    from Tests.Chatbooks.test_chatbook_wizard_blocking_work_off_event_loop import (
        _StepHost,
    )
    from tldw_chatbook.Chatbooks.conflict_resolver import ConflictResolution
    from textual.widgets import Static

    message = 'Note "x [/] y" could not be imported'

    class _Importer:
        def __init__(self, db_paths):
            pass

        def import_chatbook(self, **kwargs):
            if failure == "raised":
                raise ValueError(message)
            return False, message

    step = _wizard_step(
        monkeypatch,
        "ImportProgressStep",
        "import-progress",
        _Importer,
        **{
            "file-selection": {"file_path": "b.zip"},
            "preview-validation": {"manifest": _plain_manifest()},
            "conflict-resolution": {"resolution_strategy": ConflictResolution.SKIP},
            "import-options": {
                "execution_mode": "local",
                "import_media": True,
                "prefix_imported": False,
            },
        },
    )
    async with _StepHost(step).run_test(size=(120, 60)) as pilot:
        await step._import_chatbook()
        await pilot.pause()
        finalize = str(step.query_one("#status-finalize", Static).render())
        title = str(step.query_one("#progress-title", Static).render())
    assert finalize == f"✗ Error: {message}"
    assert title == "❌ Import Failed"
