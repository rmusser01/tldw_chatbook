from __future__ import annotations

import errno
import hashlib
import io
import os
import sqlite3
import stat
import subprocess
import sys
import textwrap
import tracemalloc
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest
from loguru import logger

# Avoid importing the unrelated optional MLX stack during focused Notes tests.
sys.modules.setdefault("parakeet_mlx", types.ModuleType("parakeet_mlx"))

import tldw_chatbook.Notes.file_notes_service as service_module  # noqa: E402
from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica  # noqa: E402
from tldw_chatbook.Notes.file_notes_session_owner import (  # noqa: E402
    FileNotesSessionOwner,
    SessionBinding,
    SessionChange,
)
from tldw_chatbook.Notes.file_notes_service import (  # noqa: E402
    INTERACTIVE_FILE_CHARS,
    LARGE_FILE_EXCERPT_CHARS,
    MAX_FILE_BYTES,
    MAX_FILE_CHARS,
    SCAN_PROGRESS_INTERVAL,
    FileNotesService,
    ScanCancelled,
)


def _digest(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


@pytest.mark.parametrize("supports_links", (True, False))
def test_restore_does_not_replace_a_destination_created_during_staging(
    tmp_path: Path, replica: FileNotesReplica, monkeypatch, supports_links: bool
) -> None:
    if not supports_links and sys.platform not in {"darwin", "linux"}:
        pytest.skip("POSIX exclusive-rename fallback")
    note = tmp_path / "draft.md"
    note.write_bytes(b"recovery bytes")
    service = FileNotesService(tmp_path, replica)
    service.scan()
    note.unlink()
    service.reconcile()
    flush_file = service_module.flush_file

    def write_competing_note(fd: int) -> None:
        flush_file(fd)
        note.write_bytes(b"external edit")

    monkeypatch.setattr(service_module, "flush_file", write_competing_note)
    if not supports_links:

        def no_hard_links(*args, **kwargs):
            raise OSError(errno.ENOTSUP, "filesystem has no hard links")

        monkeypatch.setattr(service_module.os, "link", no_hard_links)
    assert service.restore_file(note.name).status == "exists"
    assert note.read_bytes() == b"external edit"
    assert replica.get_restore_bytes(service.root_key, note.name) == b"recovery bytes"


@pytest.mark.parametrize("source", ("tombstone", "revision"))
@pytest.mark.parametrize("phase", ("writing", "published"))
def test_interrupted_restore_survives_reopen_and_rescan(tmp_path, source, phase):
    root = tmp_path / "notes"
    root.mkdir()
    original = root / "meeting.md"
    raw = b"\xef\xbb\xbf---\r\ntitle: Meeting\r\n---\r\noriginal\r\n"
    original.write_bytes(raw)
    original_mode = stat.S_IMODE(original.stat().st_mode)
    db_path = tmp_path / "replica.sqlite"
    replica = FileNotesReplica(db_path)
    service = FileNotesService(root, replica)
    assert service.reconcile().status == "ok"
    if source == "tombstone":
        original.unlink()
        assert service.reconcile().deleted == (original.name,)
    else:
        assert service.delete_file(original.name, expected_hash=_digest(raw)).succeeded
    replica.close()

    child = textwrap.dedent(
        """
        import os, sys
        from pathlib import Path
        from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica
        from tldw_chatbook.Notes.file_notes_service import FileNotesService

        root, database, source, phase = sys.argv[1:]
        service = FileNotesService(Path(root), FileNotesReplica(Path(database)))
        fdopen = os.fdopen
        def interrupt_write(fd, mode, *args, **kwargs):
            if mode == "wb":
                os.write(fd, b"interrupted")
                os._exit(73)
            return fdopen(fd, mode, *args, **kwargs)
        if phase == "writing":
            os.fdopen = interrupt_write
        else:
            service._finish_published_file = lambda *args, **kwargs: os._exit(73)
        if source == "tombstone":
            service.restore_file("meeting.md")
        else:
            service.restore_revision("meeting.md", "copy.md", kind="delete", session_key=None)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", child, str(root), str(db_path), source, phase],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 73, result.stderr
    destination = original if source == "tombstone" else root / "copy.md"
    replica = FileNotesReplica(db_path)
    try:
        service = FileNotesService(root, replica)
        assert service.scan().status == "ok"
        if phase == "writing":
            assert not destination.exists()
            if source == "tombstone":
                assert replica.get_restore_bytes(service.root_key, original.name) == raw
                assert service.restore_file(destination.name).succeeded
            else:
                assert service.restore_revision(
                    original.name, destination.name, kind="delete", session_key=None
                ).succeeded
        assert destination.read_bytes() == raw
        assert stat.S_IMODE(destination.stat().st_mode) == original_mode
        assert replica.get_bytes(service.root_key, destination.name) == raw
    finally:
        replica.close()


@pytest.fixture
def replica() -> FileNotesReplica:
    value = FileNotesReplica(":memory:")
    yield value
    value.close()


def _session_service(
    root: Path,
    replica: FileNotesReplica,
) -> tuple[FileNotesSessionOwner, SessionBinding, FileNotesService]:
    owner = FileNotesSessionOwner()
    binding = owner.select_root(root)
    service = FileNotesService(
        root,
        replica,
        session_owner=owner,
        session_binding=binding,
    )
    return owner, binding, service


def test_injected_owner_records_each_successful_disk_mutation_once(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    owner, binding, service = _session_service(root, replica)

    assert service.create_file("one.md", "one").status == "ok"
    opened = service.open_file("one.md")
    assert service.save_file(opened, "two", session_key="session").status == "ok"
    assert service.move_file("one.md", "moved.md").status == "ok"
    moved = service.open_file("moved.md")
    assert (
        service.delete_file("moved.md", expected_hash=moved.content_hash).status == "ok"
    )
    assert service.restore_file("moved.md").status == "ok"

    sequenced = owner.snapshot(binding).changes
    assert [item.sequence for item in sequenced] == [1, 2, 3, 4, 5]
    assert [item.change for item in sequenced] == [
        SessionChange("created", "one.md"),
        SessionChange("modified", "one.md"),
        SessionChange("moved", "one.md", "moved.md"),
        SessionChange("deleted", "moved.md"),
        SessionChange("restored", "moved.md"),
    ]
    assert service.session_changes == tuple(item.change for item in sequenced)
    assert all(isinstance(change, SessionChange) for change in service.session_changes)
    assert service_module.SessionChange is SessionChange


@pytest.mark.parametrize("operation", ["create", "modify", "move", "delete", "restore"])
def test_injected_owner_records_only_after_disk_success(
    operation: str,
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / operation
    root.mkdir()
    target = root / "note.md"

    if operation == "restore":
        target.write_text("recover", encoding="utf-8")
        setup = FileNotesService(root, replica)
        opened = setup.open_file("note.md")
        assert (
            setup.delete_file("note.md", expected_hash=opened.content_hash).status
            == "ok"
        )
    elif operation != "create":
        target.write_text("before", encoding="utf-8")

    owner, binding, service = _session_service(root, replica)
    if operation == "create":
        real_open = service_module.os.open

        def fail_open(
            path: str | os.PathLike[str],
            *args: object,
            **kwargs: object,
        ) -> int:
            if Path(path) == target:
                raise PermissionError("forced disk failure")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(service_module.os, "open", fail_open)
        result = service.create_file("note.md", "replacement")
    elif operation == "restore":

        def fail_publication(staged: Path, destination: Path) -> None:
            raise PermissionError("forced disk failure")

        monkeypatch.setattr(service_module, "_publish_restored_note", fail_publication)
        result = service.restore_file("note.md")
    elif operation == "modify":
        opened = service.open_file("note.md")
        real_replace = service_module.os.replace

        def fail_replace(
            source: str | os.PathLike[str],
            destination: str | os.PathLike[str],
        ) -> None:
            if Path(destination) == target:
                raise PermissionError("forced disk failure")
            real_replace(source, destination)

        monkeypatch.setattr(service_module.os, "replace", fail_replace)
        result = service.save_file(opened, "replacement", session_key="session")
    elif operation == "move":
        destination = root / "moved.md"
        real_unlink = service_module.os.unlink

        def fail_source_unlink(
            path: str | os.PathLike[str],
            *args: object,
            **kwargs: object,
        ) -> None:
            if Path(path) == target:
                raise PermissionError("forced disk failure")
            real_unlink(path, *args, **kwargs)

        monkeypatch.setattr(service_module.os, "unlink", fail_source_unlink)
        result = service.move_file("note.md", destination.name)
    else:
        opened = service.open_file("note.md")
        real_unlink = service_module.os.unlink

        def fail_delete_unlink(
            path: str | os.PathLike[str],
            *args: object,
            **kwargs: object,
        ) -> None:
            if Path(path) == target:
                raise PermissionError("forced disk failure")
            real_unlink(path, *args, **kwargs)

        monkeypatch.setattr(service_module.os, "unlink", fail_delete_unlink)
        result = service.delete_file("note.md", expected_hash=opened.content_hash)

    if operation == "create":
        assert not target.exists()
    elif operation == "move":
        assert target.exists()
        assert not (root / "moved.md").exists()
    elif operation == "restore":
        assert not target.exists()
    else:
        assert target.exists()

    assert result.status == "error"
    assert owner.snapshot(binding).changes == ()
    assert service.session_changes == ()


def test_late_success_from_old_root_generation_is_not_published(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    old_root = tmp_path / "old"
    new_root = tmp_path / "new"
    old_root.mkdir()
    new_root.mkdir()
    owner, old_binding, service = _session_service(old_root, replica)

    new_binding = owner.select_root(new_root)
    result = service.create_file("late.md", "disk write still succeeds")

    assert result.status == "ok"
    assert (old_root / "late.md").read_text(encoding="utf-8") == (
        "disk write still succeeds"
    )
    assert owner.snapshot(old_binding).changes == ()
    assert owner.snapshot(new_binding).changes == ()
    assert service.session_changes == ()


def test_scan_excludes_git_and_symlinks_and_rejects_unsafe_paths(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    root = tmp_path / "notes"
    outside = tmp_path / "outside"
    (root / ".git").mkdir(parents=True)
    (root / "nested").mkdir()
    outside.mkdir()
    (root / "visible.md").write_text("visible", encoding="utf-8")
    (root / "nested" / "also.TEXT").write_text("also", encoding="utf-8")
    (root / ".git" / "hidden.md").write_text("hidden", encoding="utf-8")
    (root / "ignored.rst").write_text("ignored", encoding="utf-8")
    (outside / "secret.md").write_text("secret", encoding="utf-8")
    (root / "linked.md").symlink_to(outside / "secret.md")
    (root / "linked-dir").symlink_to(outside, target_is_directory=True)
    service = FileNotesService(root, replica)

    result = service.scan()

    assert not result.offline
    assert [entry.relative_path for entry in result.entries] == [
        "nested/also.TEXT",
        "visible.md",
    ]
    with pytest.raises(ValueError, match="unsafe"):
        service.open_file("../outside/secret.md")
    with pytest.raises(ValueError, match="symlink"):
        service.open_file("linked.md")
    assert service.create_file("linked-dir/new.md", "nope").status == "unsafe"
    assert service.move_file("ignored.rst", "moved.md").status == "unsupported"
    assert (root / "ignored.rst").exists()
    assert service.delete_file("ignored.rst").status == "unsupported"
    assert (root / "ignored.rst").exists()


def test_unchanged_rescan_does_not_write_the_replica(
    tmp_path: Path, replica: FileNotesReplica
) -> None:
    for index in range(3):
        (tmp_path / f"note-{index}.md").write_text("original", encoding="utf-8")
    service = FileNotesService(tmp_path, replica)
    original = service.scan()
    assert original.replica_warning is None
    assert len(original.entries) == 3

    statements = []
    with replica._locked_connection():
        replica._connection.set_trace_callback(statements.append)
    try:
        assert service.scan() == original
    finally:
        with replica._locked_connection():
            replica._connection.set_trace_callback(None)

    assert not any(
        sql.lstrip().startswith(("INSERT INTO files", "DELETE FROM files_fts"))
        for sql in statements
    )
    assert replica.search(service.root_key, "original") == [
        entry.relative_path for entry in original.entries
    ]


def test_rescan_repairs_changed_bytes_and_inconsistent_search_rows(
    tmp_path: Path, replica: FileNotesReplica
) -> None:
    for name in ("changed", "missing", "stale", "duplicate", "bad-bytes", "reappeared"):
        (tmp_path / f"{name}.md").write_text("original", encoding="utf-8")
    service = FileNotesService(tmp_path, replica)
    assert service.scan().replica_warning is None
    root = service.root_key
    assert replica.mark_deleted(root, "reappeared.md")
    changed = tmp_path / "changed.md"
    before = changed.stat()
    changed.write_text("revision", encoding="utf-8")
    os.utime(changed, ns=(before.st_atime_ns, before.st_mtime_ns))

    with replica._locked_connection():
        connection = replica._connection
        connection.execute(
            "DELETE FROM files_fts WHERE root = ? AND relative_path = 'missing.md'",
            (root,),
        )
        connection.execute(
            "UPDATE files_fts SET decoded_text = 'stale' "
            "WHERE root = ? AND relative_path = 'stale.md'",
            (root,),
        )
        connection.executemany(
            "INSERT INTO files_fts (root, relative_path, decoded_text) VALUES (?, ?, ?)",
            [
                (root, "duplicate.md", "original"),
                (root, "reappeared.md", "original"),
                ("other-root", "duplicate.md", "foreign"),
            ],
        )
        connection.execute(
            "UPDATE files SET raw_bytes = ? WHERE root = ? AND relative_path = 'bad-bytes.md'",
            (b"damaged!", root),
        )

    assert service.scan().replica_warning is None
    assert replica.get_bytes(root, "changed.md") == b"revision"
    assert replica.get_bytes(root, "bad-bytes.md") == b"original"
    assert replica.list_deleted(root) == []
    assert replica.search(root, "original") == [
        "bad-bytes.md",
        "duplicate.md",
        "missing.md",
        "reappeared.md",
        "stale.md",
    ]
    assert replica.search(root, "revision") == ["changed.md"]
    assert replica.search(root, "stale") == []
    with replica._locked_connection():
        foreign = connection.execute(
            "SELECT decoded_text FROM files_fts WHERE root = ? AND relative_path = ?",
            ("other-root", "duplicate.md"),
        ).fetchone()
    assert foreign[0] == "foreign"


def test_dot_directories_are_hidden_from_the_tree(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    """task-32552 AC#2: one rule -- every dot-directory is hidden.

    Critique #3 (A 49; B 40): the tree listed ``.trash`` but not
    ``.obsidian``. Nothing special-cased ``.obsidian``: the walk skipped only
    ``.git``, and ``.obsidian`` simply held no supported file, so it fell out
    of the folder index -- ``.trash/Old idea.md`` is Markdown, so it stayed.
    """
    root = tmp_path / "vault"
    (root / ".obsidian").mkdir(parents=True)
    (root / ".trash").mkdir()
    (root / ".git").mkdir()
    (root / ".hidden-notes").mkdir()
    (root / "visible.md").write_text("visible", encoding="utf-8")
    (root / ".obsidian" / "app.json").write_text("{}", encoding="utf-8")
    (root / ".obsidian" / "readme.md").write_text("cfg", encoding="utf-8")
    (root / ".trash" / "Old idea.md").write_text("old", encoding="utf-8")
    (root / ".git" / "hidden.md").write_text("hidden", encoding="utf-8")
    (root / ".hidden-notes" / "secret.md").write_text("secret", encoding="utf-8")
    (root / ".dotfile.md").write_text("a dot FILE is not a folder", encoding="utf-8")
    service = FileNotesService(root, replica)

    result = service.scan()

    assert [entry.relative_path for entry in result.entries] == [
        ".dotfile.md",
        "visible.md",
    ]


def test_a_file_indexed_under_a_dot_directory_is_forgotten_not_recently_deleted(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    """task-32552 AC#2, upgrade path: the replica remembers what the walk no
    longer visits. Live on a profile that had indexed ``.trash/Old idea.md``
    before the rule, the first scan after it listed that file under
    "Recently deleted" -- it was still on disk, and Restore would refuse it
    as "exists". A hidden file is forgotten, not tombstoned, and it leaves
    the search index with it."""
    root = tmp_path / "vault"
    (root / ".trash").mkdir(parents=True)
    (root / ".trash" / "Old idea.md").write_text("old idea body", encoding="utf-8")
    (root / "visible.md").write_text("visible", encoding="utf-8")
    service = FileNotesService(root, replica)
    raw = b"old idea body"
    replica.upsert_file(
        service.root_key,
        ".trash/Old idea.md",
        raw,
        content_hash=_digest(raw),
        decoded_text="old idea body",
        size=len(raw),
        mtime_ns=0,
    )
    assert replica.search(service.root_key, "idea") == [".trash/Old idea.md"]

    assert [entry.relative_path for entry in service.scan().entries] == ["visible.md"]
    result = service.reconcile()

    assert [entry.relative_path for entry in result.entries] == ["visible.md"]
    assert result.deleted == ()
    assert replica.list_deleted(service.root_key) == []
    assert replica.search(service.root_key, "idea") == []


def test_a_tombstone_left_under_a_dot_directory_is_swept_on_the_next_scan(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    """task-32552 AC#2, the other half of the upgrade path.

    Forgetting a hidden file at reconcile only covers rows the walk still
    reported last time: ``old_files`` is ``list_active_files``, so a row
    already tombstoned by a build without the dot-directory rule is never
    revisited, and "Recently deleted" names it forever. The live wave-4
    profile was in exactly that state (``.trash/Old idea.md`` tombstoned at
    15:25Z on 2026-09-13). Both read seams sweep it.
    """
    root = tmp_path / "vault"
    (root / ".trash").mkdir(parents=True)
    (root / ".trash" / "Old idea.md").write_text("old idea body", encoding="utf-8")
    (root / "visible.md").write_text("visible", encoding="utf-8")
    service = FileNotesService(root, replica)
    raw = b"old idea body"
    replica.upsert_file(
        service.root_key,
        ".trash/Old idea.md",
        raw,
        content_hash=_digest(raw),
        decoded_text="old idea body",
        size=len(raw),
        mtime_ns=0,
    )
    assert replica.mark_deleted(service.root_key, ".trash/Old idea.md")
    assert replica.list_deleted(service.root_key) == [".trash/Old idea.md"]

    assert service.scan().status == "ok"

    assert replica.list_deleted(service.root_key) == []
    assert replica.get_restore_bytes(service.root_key, ".trash/Old idea.md") is None
    assert service.reconcile().deleted == ()


def test_a_tombstone_for_a_hidden_file_that_is_really_gone_still_restores(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    """task-32552 review, Important: the sweep must not eat the last copy.

    A tombstone row is where a deleted file's ``raw_bytes`` live, and
    ``restore_file`` is the only way back. The sweep above targets a file the
    dot-directory rule merely HID -- one still on disk. It cannot be allowed
    to also drop the tombstone of a file the user genuinely deleted under an
    older build: for that user the row, the "Recently deleted" entry and the
    only recoverable bytes would all vanish on the first scan after
    upgrading. Driven end to end: sweep, then restore, then read the file.
    """
    root = tmp_path / "vault"
    (root / ".trash").mkdir(parents=True)
    (root / "visible.md").write_text("visible", encoding="utf-8")
    service = FileNotesService(root, replica)
    raw = b"the only copy of a deleted idea"
    replica.upsert_file(
        service.root_key,
        ".trash/Deleted for real.md",
        raw,
        content_hash=_digest(raw),
        decoded_text=raw.decode(),
        size=len(raw),
        mtime_ns=0,
    )
    assert replica.mark_deleted(service.root_key, ".trash/Deleted for real.md")
    # The defining difference from the sweep case: nothing on disk.
    assert not (root / ".trash" / "Deleted for real.md").exists()

    assert service.scan().status == "ok"
    assert service.reconcile().status == "ok"

    assert replica.list_deleted(service.root_key) == [".trash/Deleted for real.md"]
    result = service.restore_file(".trash/Deleted for real.md")
    assert result.status == "ok", result
    assert (root / ".trash" / "Deleted for real.md").read_bytes() == raw


def test_reconcile_tombstones_a_hidden_file_that_left_the_disk(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    """task-32552 review, Important: the SIBLING forget site, same exposure.

    The sweep reads tombstones; reconcile reads ``list_active_files``. A
    replica built before the dot-directory rule holds an ACTIVE row for a
    hidden path, and if the user deleted that file on disk before upgrading,
    reconcile is the site that decides its fate. Forgetting it there destroys
    the bytes just as surely -- ``mark_deleted`` is what retains them. So the
    guard is one predicate both sites call, and this pins the reconcile half:
    gone from disk means tombstone (and restore), not forget.
    """
    root = tmp_path / "vault"
    (root / ".trash").mkdir(parents=True)
    (root / "visible.md").write_text("visible", encoding="utf-8")
    service = FileNotesService(root, replica)
    raw = b"deleted before the upgrade"
    replica.upsert_file(
        service.root_key,
        ".trash/Gone.md",
        raw,
        content_hash=_digest(raw),
        decoded_text=raw.decode(),
        size=len(raw),
        mtime_ns=0,
    )
    assert replica.list_active_files(service.root_key)
    assert not (root / ".trash" / "Gone.md").exists()

    result = service.reconcile()

    assert result.deleted == (".trash/Gone.md",)
    assert replica.list_deleted(service.root_key) == [".trash/Gone.md"]
    assert service.restore_file(".trash/Gone.md").status == "ok"
    assert (root / ".trash" / "Gone.md").read_bytes() == raw


def test_service_uses_shared_path_confinement(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    service = FileNotesService(root, replica)
    calls: list[tuple[Path, Path]] = []

    def reject_path(candidate: Path, base: Path) -> None:
        calls.append((candidate, base))
        return None

    monkeypatch.setattr(
        service_module,
        "get_safe_relative_path",
        reject_path,
        raising=False,
    )

    result = service.create_file("blocked.md", "blocked")

    assert result.status == "unsafe"
    assert calls == [(root / "blocked.md", root.resolve())]
    assert not (root / "blocked.md").exists()


def test_root_replacement_cannot_move_confinement_boundary(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    service = FileNotesService(root, replica)

    def replace_root_with_symlink() -> bool:
        root.rmdir()
        try:
            root.symlink_to(outside, target_is_directory=True)
        except OSError as error:
            pytest.skip(f"directory symlinks unavailable: {error}")
        return True

    monkeypatch.setattr(service, "_root_is_online", replace_root_with_symlink)

    result = service.create_file("escaped.md", "blocked")

    assert result.status == "unsafe"
    assert not (outside / "escaped.md").exists()


def test_open_and_save_preserve_bom_frontmatter_crlf_final_newline_and_mode(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    path = root / "note.md"
    raw = b"\xef\xbb\xbf---\r\ntitle: Exact\r\n...\r\nold\r\nbody\r\n"
    path.write_bytes(raw)
    path.chmod(0o640)
    service = FileNotesService(root, replica)

    opened = service.open_file("note.md")

    assert opened.preserved_prefix == b"\xef\xbb\xbf---\r\ntitle: Exact\r\n...\r\n"
    assert opened.body == "old\nbody\n"
    assert opened.newline == "\r\n"
    assert opened.has_final_newline
    assert opened.content_hash == _digest(raw)

    result = service.save_file(
        opened,
        "new\nbody",
        session_key="open-1",
    )

    assert result.status == "ok"
    assert path.read_bytes() == (
        b"\xef\xbb\xbf---\r\ntitle: Exact\r\n...\r\nnew\r\nbody\r\n"
    )
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert replica.get_bytes(str(root.resolve()), "note.md") == path.read_bytes()
    assert [
        (change.action, change.relative_path) for change in service.session_changes
    ] == [("modified", "note.md")]


def test_save_preserves_mode_when_fchmod_is_unavailable(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    path = root / "note.md"
    path.write_text("old\n", encoding="utf-8")
    path.chmod(0o640)
    service = FileNotesService(root, replica)
    opened = service.open_file("note.md")
    monkeypatch.delattr(service_module.os, "fchmod", raising=False)

    result = service.save_file(opened, "new\n", session_key="open-1")

    assert result.status == "ok"
    assert path.read_text(encoding="utf-8") == "new\n"
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o640


def test_save_copy_preserves_exact_format_and_never_clobbers(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    source = root / "source.md"
    source_bytes = b"\xef\xbb\xbf---\r\ntitle: Exact\r\n---\r\nold\r\nbody\r\n"
    source.write_bytes(source_bytes)
    occupied = root / "occupied.md"
    occupied.write_bytes(b"keep me")
    service = FileNotesService(root, replica)
    opened = service.open_file(source.name)

    result = service.save_copy(opened, "copied\nbody", "copy.md")

    expected = b"\xef\xbb\xbf---\r\ntitle: Exact\r\n---\r\ncopied\r\nbody\r\n"
    assert result.status == "ok"
    assert source.read_bytes() == source_bytes
    assert (root / "copy.md").read_bytes() == expected
    assert replica.get_bytes(str(root.resolve()), "copy.md") == expected
    assert service.session_changes[-1].action == "created"
    changes = service.session_changes

    existing = service.save_copy(opened, "replacement", occupied.name)

    assert existing.status == "exists"
    assert occupied.read_bytes() == b"keep me"
    assert service.session_changes == changes


@pytest.mark.parametrize("operation", ["save", "create", "restore"])
def test_post_publication_stat_failure_still_records_success(
    operation: str,
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    service = FileNotesService(root, replica)
    target = root / f"{operation}.md"
    if operation == "save":
        target.write_bytes(b"before")
        opened = service.open_file(target.name)
        expected = b"after"
        action = "modified"
    elif operation == "restore":
        target.write_bytes(b"restore me")
        opened = service.open_file(target.name)
        assert (
            service.delete_file(
                target.name,
                expected_hash=opened.content_hash,
            ).status
            == "ok"
        )
        expected = b"restore me"
        action = "restored"
    else:
        expected = b"created"
        action = "created"

    real_stat = Path.stat

    def fail_published_stat(
        candidate: Path,
        *args: object,
        **kwargs: object,
    ) -> os.stat_result:
        if candidate == target:
            raise FileNotFoundError("forced post-publication race")
        return real_stat(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fail_published_stat)
    if operation == "save":
        result = service.save_file(opened, "after", session_key="post-publish")
    elif operation == "restore":
        result = service.restore_file(target.name)
    else:
        result = service.create_file(target.name, "created")
    monkeypatch.setattr(Path, "stat", real_stat)

    assert result.status == "ok"
    assert result.content_hash == _digest(expected)
    assert result.replica_warning
    assert target.read_bytes() == expected
    assert service.session_changes[-1].action == action

    service.reconcile()
    assert replica.get_bytes(str(root.resolve()), target.name) == expected


def test_open_keeps_unclosed_frontmatter_in_body_and_marks_unsafe_text_read_only(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert MAX_FILE_BYTES == 8_000_000
    assert MAX_FILE_CHARS == 2_000_000
    root = tmp_path / "notes"
    root.mkdir()
    (root / "unclosed.md").write_bytes(b"\xef\xbb\xbf---\ntitle: Open\nbody")
    (root / "mixed.md").write_bytes(b"one\r\ntwo\n")
    (root / "binary.txt").write_bytes(b"\xef\xbb\xbf---\ntitle: Raw\n---\n\xff\xfe")
    (root / "bytes.text").write_bytes(b"12345")
    (root / "chars.markdown").write_text("abcd", encoding="utf-8")
    service = FileNotesService(root, replica)

    unclosed = service.open_file("unclosed.md")
    assert unclosed.preserved_prefix == b"\xef\xbb\xbf"
    assert unclosed.body == "---\ntitle: Open\nbody"
    assert unclosed.editable
    assert (
        service.save_file(unclosed, "edited\n\n", session_key="no-final").status == "ok"
    )
    assert (root / "unclosed.md").read_bytes() == b"\xef\xbb\xbfedited"
    assert service.open_file("mixed.md").read_only_reason == "mixed-newlines"
    binary = service.open_file("binary.txt")
    assert binary.read_only_reason == "undecodable-utf8"
    assert binary.preserved_prefix == b"\xef\xbb\xbf---\ntitle: Raw\n---\n"

    monkeypatch.setattr(service_module, "MAX_FILE_BYTES", 4)

    large = service.open_file("bytes.text")
    assert large.read_only_reason == "too-many-bytes"
    assert large.raw_bytes == b"12345"
    monkeypatch.setattr(service_module, "MAX_FILE_BYTES", 8_000_000)
    monkeypatch.setattr(service_module, "MAX_FILE_CHARS", 3)
    assert service.open_file("chars.markdown").read_only_reason == "too-many-chars"


def test_large_utf8_file_returns_only_the_fixed_interactive_excerpt(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    assert INTERACTIVE_FILE_CHARS == 200_000
    assert LARGE_FILE_EXCERPT_CHARS == 100_000
    root = tmp_path / "notes"
    root.mkdir()
    content = "α" * (INTERACTIVE_FILE_CHARS + 1)
    (root / "large.md").write_text(content, encoding="utf-8")
    service = FileNotesService(root, replica)

    opened = service.open_file("large.md")

    assert not opened.editable
    assert opened.read_only_reason == "interactive-limit"
    assert opened.is_excerpt
    assert opened.character_count == len(content)
    assert opened.body == content[:LARGE_FILE_EXCERPT_CHARS]
    assert len(opened.body) == LARGE_FILE_EXCERPT_CHARS
    assert opened.size == len(content.encode("utf-8"))


def test_large_file_exact_export_streams_disk_bytes_without_clobbering(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    source_bytes = ("frontmatter-safe\n" + "x" * 250_000).encode()
    source = root / "large.md"
    source.write_bytes(source_bytes)
    service = FileNotesService(root, replica)
    opened = service.open_file(source.name)
    monkeypatch.setattr(service_module, "EXACT_EXPORT_CHUNK_BYTES", 17)

    exported = service.export_exact_file(opened, "copy.md")

    assert exported.status == "ok"
    assert (root / "copy.md").read_bytes() == source_bytes
    assert exported.content_hash == _digest(source_bytes)
    assert service.session_changes[-1] == SessionChange("created", "copy.md")

    (root / "occupied.md").write_bytes(b"keep")
    occupied = service.export_exact_file(opened, "occupied.md")
    assert occupied.status == "exists"
    assert (root / "occupied.md").read_bytes() == b"keep"

    source.write_bytes(source_bytes + b"external")
    conflicted = service.export_exact_file(opened, "stale-copy.md")
    assert conflicted.status == "conflict"
    assert not (root / "stale-copy.md").exists()


@pytest.mark.parametrize("mib,method", [(8, "scan"), (16, "reconcile")])
def test_oversized_scan_has_a_fixed_python_memory_budget(
    tmp_path: Path, replica: FileNotesReplica, mib: int, method: str
) -> None:
    src = tmp_path / "large.md"
    block = b" " * (64 * 1024 - 1) + b"\n"
    with src.open("wb") as output:
        for _ in range(mib * 16):
            output.write(block)
        output.write("résumé searchmark\r\n".encode())
    service = FileNotesService(tmp_path, replica)
    tracemalloc.start()
    try:
        result = getattr(service, method)()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    # Include cold session/replica admission as well as the scan's buffers.
    assert peak < 4 * 1024 * 1024
    (entry,) = result.entries
    assert not result.replica_warning
    assert not entry.editable and entry.read_only_reason == "too-many-bytes"
    assert entry.content_hash == _digest(src.read_bytes())
    assert replica.search(service.root_key, "résumé searchmark") == [src.name]
    assert replica.get_bytes(service.root_key, src.name) == src.read_bytes()
    opened = service.open_file(src.name)
    assert opened.body == "" and not opened.is_excerpt
    assert service.export_exact_file(opened, "export.md").status == "ok"
    assert (tmp_path / "export.md").read_bytes() == src.read_bytes()


def test_oversized_file_keeps_exact_replica_and_can_delete_and_restore(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    large_path = root / "large.md"
    grows_path = root / "grows.md"
    large_path.write_bytes(b"12345")
    grows_path.write_bytes(b"old")
    monkeypatch.setattr(service_module, "MAX_FILE_BYTES", 4)
    service = FileNotesService(root, replica)

    scanned = service.scan()

    scanned_by_path = {entry.relative_path: entry for entry in scanned.entries}
    assert scanned_by_path["large.md"].read_only_reason == "too-many-bytes"
    assert replica.get_bytes(str(root.resolve()), "large.md") == b"12345"
    replica_by_path = {
        item.relative_path: item
        for item in replica.list_active_files(str(root.resolve()))
    }
    assert replica_by_path["large.md"].content_hash == _digest(b"12345")

    upsert_calls = 0
    real_upsert = replica.upsert_file_stream

    def record_upsert(*args: object, **kwargs: object) -> str:
        nonlocal upsert_calls
        upsert_calls += 1
        return real_upsert(*args, **kwargs)

    monkeypatch.setattr(replica, "upsert_file_stream", record_upsert)
    assert service.reconcile().modified == ()
    assert upsert_calls == 0

    assert replica.search(str(root.resolve()), "old") == ["grows.md"]
    grows_path.write_bytes(b"changed")
    reconciled = service.reconcile()
    assert reconciled.modified == ("grows.md",)
    assert upsert_calls == 1
    assert replica.get_bytes(str(root.resolve()), "grows.md") == b"changed"
    assert replica.search(str(root.resolve()), "old") == []

    opened = service.open_file("large.md")
    assert opened.content_hash == _digest(b"12345")
    deleted = service.delete_file("large.md", expected_hash=opened.content_hash)
    assert deleted.status == "ok"
    assert not large_path.exists()
    assert replica.get_restore_bytes(str(root.resolve()), "large.md") == b"12345"

    restored = service.restore_file("large.md")
    assert restored.status == "ok"
    assert large_path.read_bytes() == b"12345"


def test_reconcile_streams_an_oversized_pending_move(
    tmp_path: Path, replica: FileNotesReplica, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service_module, "MAX_FILE_BYTES", 4)
    (tmp_path / "old.md").write_bytes(b"previous content")
    service = FileNotesService(tmp_path, replica)
    service.scan()

    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError("busy")

    with monkeypatch.context() as patch:
        patch.setattr(replica, "move_file", unavailable)
        assert service.move_file("old.md", "new.md").replica_warning
    (tmp_path / "new.md").write_bytes(b"latest content")

    def unexpected_parse(*args, **kwargs):
        pytest.fail("A pending oversized file must use the streaming scan")

    monkeypatch.setattr(service_module, "_parse_opened", unexpected_parse)
    result = service.reconcile()
    assert not result.replica_warning
    assert replica.get_bytes(service.root_key, "old.md") is None
    assert replica.get_bytes(service.root_key, "new.md") == b"latest content"
    assert replica.search(service.root_key, "latest") == ["new.md"]


def test_save_conflict_and_protected_checkpoint_failure_never_write(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    path = root / "protected.md"
    path.write_text("original\n", encoding="utf-8")
    service = FileNotesService(root, replica)
    opened = service.open_file("protected.md")

    path.write_text("external\n", encoding="utf-8")
    assert service.save_file(opened, "draft\n", session_key="open-1").status == (
        "conflict"
    )
    assert path.read_text(encoding="utf-8") == "external\n"

    opened = service.open_file("protected.md")
    replica.protect(str(root.resolve()), "protected.md")

    def fail_checkpoint(*args: object, **kwargs: object) -> bool:
        raise RuntimeError("replica unavailable")

    monkeypatch.setattr(replica, "checkpoint", fail_checkpoint)
    result = service.save_file(opened, "must not write\n", session_key="open-2")

    assert result.status == "replica-error"
    assert path.read_text(encoding="utf-8") == "external\n"


def test_save_rechecks_hash_immediately_before_replace_and_cleans_temp(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    path = root / "race.md"
    path.write_text("baseline\n", encoding="utf-8")
    service = FileNotesService(root, replica)
    opened = service.open_file("race.md")
    real_mkstemp = service_module.tempfile.mkstemp

    def change_after_temp(*args: object, **kwargs: object) -> tuple[int, str]:
        fd, temp_path = real_mkstemp(*args, **kwargs)
        path.write_text("external race\n", encoding="utf-8")
        return fd, temp_path

    monkeypatch.setattr(service_module.tempfile, "mkstemp", change_after_temp)
    result = service.save_file(opened, "draft\n", session_key="open-race")

    assert result.status == "conflict"
    assert path.read_text(encoding="utf-8") == "external race\n"
    assert list(root.glob("*.tmp")) == []


def test_save_logs_temp_cleanup_failure(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    path = root / "race.md"
    path.write_text("baseline\n", encoding="utf-8")
    service = FileNotesService(root, replica)
    opened = service.open_file("race.md")
    real_mkstemp = service_module.tempfile.mkstemp
    real_unlink = service_module.os.unlink

    def change_after_temp(*args: object, **kwargs: object) -> tuple[int, str]:
        fd, temp_path = real_mkstemp(*args, **kwargs)
        path.write_text("external race\n", encoding="utf-8")
        return fd, temp_path

    def fail_temp_cleanup(
        target: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *args: object,
        **kwargs: object,
    ) -> None:
        if os.fspath(target).endswith(".tmp"):
            raise PermissionError("cleanup denied")
        real_unlink(target, *args, **kwargs)

    messages = io.StringIO()
    sink_id = logger.add(messages, format="{message}")
    try:
        monkeypatch.setattr(service_module.tempfile, "mkstemp", change_after_temp)
        monkeypatch.setattr(service_module.os, "unlink", fail_temp_cleanup)
        result = service.save_file(opened, "draft\n", session_key="open-race")
    finally:
        logger.remove(sink_id)

    assert result.status == "conflict"
    assert path.read_text(encoding="utf-8") == "external race\n"
    assert "Could not remove File Notes temporary file" in messages.getvalue()
    assert "cleanup denied" in messages.getvalue()


def test_create_is_exclusive_and_move_is_no_clobber_with_rollback(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    (root / "folder").mkdir(parents=True)
    service = FileNotesService(root, replica)

    assert service.create_file("source.md", "source").status == "ok"
    assert service.create_file("source.md", "replacement").status == "exists"
    (root / "folder" / "target.md").write_text("target", encoding="utf-8")
    assert service.move_file("source.md", "folder/target.md").status == "exists"
    assert (root / "source.md").read_text(encoding="utf-8") == "source"

    real_unlink = service_module.os.unlink

    def fail_source_unlink(
        path: str | os.PathLike[str], *args: object, **kwargs: object
    ) -> None:
        if Path(path) == root / "source.md":
            raise PermissionError("forced source failure")
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(service_module.os, "unlink", fail_source_unlink)
    result = service.move_file("source.md", "folder/moved.md")

    assert result.status == "error"
    assert (root / "source.md").exists()
    assert not (root / "folder" / "moved.md").exists()


def test_move_replaces_replica_path_without_tombstoning_source(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    root = tmp_path / "notes"
    (root / "folder").mkdir(parents=True)
    (root / "source.md").write_text("unique move content", encoding="utf-8")
    service = FileNotesService(root, replica)
    service.scan()

    result = service.move_file("source.md", "folder/moved.md")

    assert result.status == "ok"
    assert result.replica_warning is None
    assert not (root / "source.md").exists()
    assert (root / "folder" / "moved.md").read_text(encoding="utf-8") == (
        "unique move content"
    )
    assert [
        item.relative_path for item in replica.list_active_files(str(root.resolve()))
    ] == ["folder/moved.md"]
    assert replica.search(str(root.resolve()), "unique move") == ["folder/moved.md"]
    assert replica.list_deleted(str(root.resolve())) == []
    assert len(service.session_changes) == 1
    change = service.session_changes[0]
    assert change.action == "moved"
    assert change.relative_path == "source.md"
    assert change.destination_path == "folder/moved.md"


def test_recreated_source_path_is_tombstoned_after_a_later_external_delete(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    original = b"original move content"
    (root / "source.md").write_bytes(original)
    service = FileNotesService(root, replica)
    service.scan()

    assert service.move_file("source.md", "moved.md").status == "ok"
    assert service.create_file("source.md", "replacement").status == "ok"
    (root / "source.md").unlink()

    result = service.reconcile()

    root_key = str(root.resolve())
    assert result.deleted == ("source.md",)
    assert replica.list_deleted(root_key) == ["source.md"]
    assert replica.get_restore_bytes(root_key, "source.md") == b"replacement"
    assert replica.get_bytes(root_key, "moved.md") == original


def test_move_retains_source_replica_when_destination_refresh_fails(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    source = root / "source.md"
    source.write_bytes(b"last recovery copy")
    service = FileNotesService(root, replica)
    service.scan()
    real_move = replica.move_file

    def fail_move(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("forced replica failure")

    monkeypatch.setattr(replica, "move_file", fail_move)
    result = service.move_file("source.md", "moved.md")

    assert result.status == "ok"
    assert result.replica_warning is not None
    assert not source.exists()
    assert (root / "moved.md").read_bytes() == b"last recovery copy"
    root_key = str(root.resolve())
    assert replica.get_bytes(root_key, "source.md") == b"last recovery copy"
    assert replica.get_bytes(root_key, "moved.md") is None
    assert replica.list_deleted(root_key) == []

    failed_retry = service.reconcile()
    assert failed_retry.deleted == ()
    assert failed_retry.replica_warning is not None
    assert replica.list_deleted(root_key) == []
    assert replica.get_bytes(root_key, "source.md") == b"last recovery copy"

    monkeypatch.setattr(replica, "move_file", real_move)
    completed_retry = service.reconcile()
    assert completed_retry.created == ()
    assert completed_retry.deleted == ()
    assert replica.get_bytes(root_key, "source.md") is None
    assert replica.get_bytes(root_key, "moved.md") == b"last recovery copy"
    assert replica.list_deleted(root_key) == []


def test_reusing_source_after_failed_move_preserves_later_deletion(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "source.md").write_bytes(b"original")
    service = FileNotesService(root, replica)
    service.scan()
    real_move = replica.move_file

    def fail_move(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("forced replica failure")

    monkeypatch.setattr(replica, "move_file", fail_move)
    assert service.move_file("source.md", "moved.md").status == "ok"
    monkeypatch.setattr(replica, "move_file", real_move)
    assert service.create_file("source.md", "replacement").status == "ok"
    (root / "source.md").unlink()

    result = service.reconcile()

    root_key = str(root.resolve())
    assert result.deleted == ("source.md",)
    assert replica.list_deleted(root_key) == ["source.md"]
    assert replica.get_restore_bytes(root_key, "source.md") == b"replacement"
    assert replica.get_bytes(root_key, "moved.md") == b"original"


def test_reusing_source_materializes_destination_before_it_can_be_deleted(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "source.md").write_bytes(b"original")
    service = FileNotesService(root, replica)
    service.scan()
    real_move = replica.move_file

    def fail_move(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("forced replica failure")

    monkeypatch.setattr(replica, "move_file", fail_move)
    assert service.move_file("source.md", "moved.md").status == "ok"
    monkeypatch.setattr(replica, "move_file", real_move)
    created = service.create_file("source.md", "replacement")
    assert created.status == "ok"
    assert created.replica_warning is None
    (root / "moved.md").unlink()

    result = service.reconcile()

    root_key = str(root.resolve())
    assert result.deleted == ("moved.md",)
    assert replica.list_deleted(root_key) == ["moved.md"]
    assert replica.get_restore_bytes(root_key, "moved.md") == b"original"
    assert replica.get_bytes(root_key, "source.md") == b"replacement"


def test_deleted_destination_after_failed_move_uses_destination_tombstone(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    original = b"destination recovery bytes"
    (root / "source.md").write_bytes(original)
    service = FileNotesService(root, replica)
    service.scan()
    real_move = replica.move_file

    def fail_move(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("forced replica failure")

    monkeypatch.setattr(replica, "move_file", fail_move)
    assert service.move_file("source.md", "moved.md").status == "ok"
    monkeypatch.setattr(replica, "move_file", real_move)
    (root / "moved.md").unlink()

    result = service.reconcile()

    root_key = str(root.resolve())
    assert result.deleted == ("moved.md",)
    assert replica.list_deleted(root_key) == ["moved.md"]
    assert replica.get_bytes(root_key, "source.md") is None
    assert replica.get_restore_bytes(root_key, "moved.md") == original


def test_delete_rechecks_after_tombstone_and_restore_requires_absent_destination(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    path = root / "delete.md"
    original = b"exact deletion bytes\r\n"
    path.write_bytes(original)
    service = FileNotesService(root, replica)
    opened = service.open_file("delete.md")
    real_prepare = replica.prepare_deletion

    def change_after_prepare(*args: object, **kwargs: object) -> None:
        real_prepare(*args, **kwargs)
        path.write_bytes(b"external change")

    monkeypatch.setattr(replica, "prepare_deletion", change_after_prepare)
    result = service.delete_file("delete.md", expected_hash=opened.content_hash)

    assert result.status == "conflict"
    assert path.read_bytes() == b"external change"
    assert replica.list_deleted(str(root.resolve())) == []

    monkeypatch.setattr(replica, "prepare_deletion", real_prepare)
    opened = service.open_file("delete.md")
    assert (
        service.delete_file("delete.md", expected_hash=opened.content_hash).status
        == "ok"
    )
    assert not path.exists()
    path.write_bytes(b"occupied")
    assert service.restore_file("delete.md").status == "exists"
    assert path.read_bytes() == b"occupied"
    path.unlink()
    assert service.restore_file("delete.md").status == "ok"
    assert path.read_bytes() == b"external change"


def test_delete_clears_tombstone_when_unlink_fails(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    path = root / "keep.md"
    path.write_text("keep", encoding="utf-8")
    service = FileNotesService(root, replica)
    opened = service.open_file("keep.md")

    def fail_unlink(*args: object, **kwargs: object) -> None:
        raise PermissionError("forced")

    monkeypatch.setattr(service_module.os, "unlink", fail_unlink)
    result = service.delete_file("keep.md", expected_hash=opened.content_hash)

    assert result.status == "error"
    assert path.exists()
    assert replica.list_deleted(str(root.resolve())) == []


def test_delete_clears_tombstone_when_final_reread_becomes_non_regular(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    path = root / "changed-kind.md"
    path.write_text("keep", encoding="utf-8")
    service = FileNotesService(root, replica)
    opened = service.open_file("changed-kind.md")
    real_read = service_module._read_regular_file
    read_count = 0

    def fail_final_read(candidate: Path) -> tuple[bytes, os.stat_result]:
        nonlocal read_count
        read_count += 1
        if read_count == 2:
            raise ValueError("unsafe non-regular file")
        return real_read(candidate)

    monkeypatch.setattr(service_module, "_read_regular_file", fail_final_read)
    result = service.delete_file(
        "changed-kind.md",
        expected_hash=opened.content_hash,
    )

    assert result.status in {"conflict", "error"}
    assert path.exists()
    assert replica.list_deleted(str(root.resolve())) == []


def test_public_operations_and_session_changes_share_one_service_lock(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    path = root / "locked.md"
    path.write_text("locked", encoding="utf-8")
    service = FileNotesService(root, replica)
    opened = service.open_file("locked.md")
    prepared = Event()
    release_delete = Event()
    reconcile_entered = Event()
    real_prepare = replica.prepare_deletion
    real_list_active = replica.list_active_files

    def block_after_prepare(*args: object, **kwargs: object) -> None:
        real_prepare(*args, **kwargs)
        prepared.set()
        assert release_delete.wait(timeout=2)

    def record_reconcile_entry(*args: object, **kwargs: object) -> object:
        reconcile_entered.set()
        return real_list_active(*args, **kwargs)

    monkeypatch.setattr(replica, "prepare_deletion", block_after_prepare)
    monkeypatch.setattr(replica, "list_active_files", record_reconcile_entry)

    with ThreadPoolExecutor(max_workers=3) as executor:
        deletion = executor.submit(
            service.delete_file,
            "locked.md",
            expected_hash=opened.content_hash,
        )
        assert prepared.wait(timeout=1)
        reconciliation = executor.submit(service.reconcile)
        session_read = executor.submit(lambda: service.session_changes)
        try:
            assert not reconcile_entered.wait(timeout=0.1)
            assert not session_read.done()
        finally:
            release_delete.set()

        assert deletion.result(timeout=1).status == "ok"
        assert reconciliation.result(timeout=1).status == "ok"
        assert session_read.result(timeout=1)[-1].action == "deleted"

    assert replica.list_deleted(str(root.resolve())) == ["locked.md"]


def test_double_dot_filename_is_safe_for_file_mutations(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    service = FileNotesService(root, replica)

    created = service.create_file("meeting..draft.md", "draft")
    assert created.status == "ok"
    opened = service.open_file("meeting..draft.md")
    assert service.save_file(opened, "edited", session_key="double-dot").status == "ok"
    assert service.move_file("meeting..draft.md", "meeting..final.md").status == "ok"
    moved = service.open_file("meeting..final.md")
    assert (
        service.delete_file(
            "meeting..final.md",
            expected_hash=moved.content_hash,
        ).status
        == "ok"
    )
    assert service.restore_file("meeting..final.md").status == "ok"
    assert (root / "meeting..final.md").read_text(encoding="utf-8") == "edited"


@pytest.mark.skipif(os.name == "nt", reason="Backslash is a separator on Windows")
def test_paths_require_canonical_posix_spelling_but_allow_backslash_filename(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    root = tmp_path / "notes"
    (root / "folder").mkdir(parents=True)
    (root / "folder" / "note.md").write_text("note", encoding="utf-8")
    service = FileNotesService(root, replica)

    with pytest.raises(ValueError, match="canonical"):
        service.open_file("folder//note.md")
    assert service.create_file("./new.md", "nope").status == "unsafe"

    backslash_name = r"meeting\notes.md"
    assert service.create_file(backslash_name, "legal").status == "ok"
    opened = service.open_file(backslash_name)
    assert opened.body == "legal"


def test_reconcile_projects_external_changes_without_session_changes(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "modified.md").write_text("old", encoding="utf-8")
    (root / "deleted.md").write_text("gone", encoding="utf-8")
    owner, binding, service = _session_service(root, replica)
    assert not service.scan().offline
    real_open = service_module._open_regular_file
    reads: list[str] = []

    def count_reads(path: Path):
        reads.append(path.name)
        return real_open(path)

    monkeypatch.setattr(service_module, "_open_regular_file", count_reads)
    unchanged = service.reconcile()
    assert unchanged.created == unchanged.modified == unchanged.deleted == ()
    assert reads == []

    (root / "modified.md").write_text("new content", encoding="utf-8")
    (root / "deleted.md").unlink()
    (root / "created.txt").write_text("created", encoding="utf-8")
    result = service.reconcile()

    assert result.status == "ok"
    assert result.created == ("created.txt",)
    assert result.modified == ("modified.md",)
    assert result.deleted == ("deleted.md",)
    assert sorted(reads) == ["created.txt", "modified.md"]
    assert service.session_changes == ()
    assert owner.snapshot(binding).changes == ()
    assert replica.search(str(root.resolve()), "created") == ["created.txt"]
    assert replica.list_deleted(str(root.resolve())) == ["deleted.md"]


def test_reconcile_does_not_tombstone_a_present_file_when_its_read_fails(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    keep = root / "keep.md"
    gone = root / "gone.md"
    keep.write_text("old", encoding="utf-8")
    gone.write_text("gone", encoding="utf-8")
    service = FileNotesService(root, replica)
    service.scan()
    gone.unlink()
    keep.write_text("changed", encoding="utf-8")
    real_open = service_module._open_regular_file

    def fail_keep(path: Path):
        if path == keep:
            raise PermissionError("transient")
        return real_open(path)

    monkeypatch.setattr(service_module, "_open_regular_file", fail_keep)
    result = service.reconcile()

    assert result.deleted == ("gone.md",)
    assert replica.list_deleted(str(root.resolve())) == ["gone.md"]
    assert "keep.md" in {
        item.relative_path for item in replica.list_active_files(str(root.resolve()))
    }


def test_offline_reconcile_does_not_create_or_touch_replica(tmp_path: Path) -> None:
    class FailingReplica:
        def __getattr__(self, name: str) -> object:
            raise AssertionError(f"replica must not be touched: {name}")

    root = tmp_path / "missing"
    service = FileNotesService(root, FailingReplica())  # type: ignore[arg-type]

    result = service.reconcile()

    assert result.status == "offline"
    assert result.offline
    assert not root.exists()


def test_replica_failure_warns_but_allows_unprotected_save_and_blocks_delete(
    tmp_path: Path,
) -> None:
    class UnavailableReplica:
        def __getattr__(self, name: str) -> object:
            raise RuntimeError(f"{name} unavailable")

    root = tmp_path / "notes"
    root.mkdir()
    path = root / "note.md"
    path.write_text("old\n", encoding="utf-8")
    service = FileNotesService(root, UnavailableReplica())  # type: ignore[arg-type]
    opened = service.open_file("note.md")

    saved = service.save_file(opened, "new\n", session_key="open-1")

    assert saved.status == "ok"
    assert saved.replica_warning
    assert path.read_text(encoding="utf-8") == "new\n"
    assert service.delete_file("note.md", expected_hash=saved.content_hash).status == (
        "replica-error"
    )
    assert path.exists()


def test_close_waits_for_active_operation_before_closing_replica(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    (root / "note.md").write_text("body", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    service = FileNotesService(root, replica)
    scan_started = Event()
    release_scan = Event()
    real_walk = service._walk_candidates

    def delayed_walk(**kwargs):
        scan_started.set()
        release_scan.wait(5)
        return real_walk(**kwargs)

    monkeypatch.setattr(service, "_walk_candidates", delayed_walk)
    with ThreadPoolExecutor(max_workers=2) as executor:
        scan = executor.submit(service.scan)
        assert scan_started.wait(1)
        close = executor.submit(service.close)
        assert not close.done()
        release_scan.set()
        assert scan.result().status == "ok"
        close.result()

    with pytest.raises(sqlite3.ProgrammingError):
        replica.list_deleted(str(root.resolve()))


def _wide_tree(root: Path, directories: int, files_per_directory: int) -> int:
    """Create a tree and return how many entries a walk will report."""
    root.mkdir(parents=True, exist_ok=True)
    entries = directories
    for directory in range(directories):
        child = root / f"dir{directory:03d}"
        child.mkdir()
        for index in range(files_per_directory):
            (child / f"note{index:03d}.md").write_text("body", encoding="utf-8")
        entries += files_per_directory
    return entries


def test_scan_stops_between_directories_and_releases_the_lock(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    """task-32121: an abandoned scan must let go of the operation lock.

    Holding it to the end of an accidental home-directory scan is what
    wedged every later folder change for the rest of the session.
    """
    root = tmp_path / "notes"
    _wide_tree(root, directories=5, files_per_directory=2)
    service = FileNotesService(root, replica)

    with pytest.raises(ScanCancelled):
        service.scan(should_cancel=lambda: True)

    assert service._operation_lock.acquire(blocking=False)
    service._operation_lock.release()
    # Uncancelled, the same service still scans normally.
    assert len(service.scan().entries) == 10


def test_scan_reports_the_entries_it_has_walked(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    """task-32121: the busy row's count comes from here."""
    root = tmp_path / "notes"
    expected = _wide_tree(root, directories=3, files_per_directory=100)
    service = FileNotesService(root, replica)

    seen: list[int] = []
    result = service.scan(on_progress=seen.append)

    assert result.status == "ok"
    assert seen, "a scan of 300+ entries reported no progress at all"
    assert seen == sorted(seen)
    assert seen[-1] == expected
    assert max(seen) >= SCAN_PROGRESS_INTERVAL


def test_scan_stops_between_files_in_one_flat_directory(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """task-32121 (review): a flat folder is a single ``os.walk`` yield.

    Checking only between directories leaves the per-file metadata work --
    the slow half for a folder with thousands of files in it -- running
    with the operation lock held, so Cancel could not free the next folder
    change until the whole directory had been examined.
    """
    root = tmp_path / "flat"
    root.mkdir()
    for index in range(200):
        (root / f"note{index:03d}.md").write_text("body", encoding="utf-8")
    service = FileNotesService(root, replica)

    examined = 0
    original_is_symlink = service_module._is_symlink

    def counting_is_symlink(path: Path) -> bool:
        nonlocal examined
        examined += 1
        return original_is_symlink(path)

    monkeypatch.setattr(service_module, "_is_symlink", counting_is_symlink)

    checks = 0

    def should_cancel() -> bool:
        nonlocal checks
        checks += 1
        # The directory-level check passes, so the walk is already inside
        # the one directory when the user abandons the scan.
        return checks > 1

    with pytest.raises(ScanCancelled):
        service.scan(should_cancel=should_cancel)

    assert examined <= 1, f"the cancelled scan still examined {examined} of 200 files"
    assert service._operation_lock.acquire(blocking=False)
    service._operation_lock.release()


# --- task-32264: the editor hides frontmatter it is preserving --------------


def test_frontmatter_lines_counts_only_the_hidden_block(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    """The fact the editor needs to say what it is not showing."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "props.md").write_bytes(
        b"\xef\xbb\xbf---\ntitle: Exact\ntags: [a]\n---\nbody\n"
    )
    (root / "bom-only.md").write_bytes(b"\xef\xbb\xbfbody\n")
    (root / "plain.md").write_bytes(b"body\n")
    (root / "unclosed.md").write_bytes(b"---\ntitle: Open\nbody")
    service = FileNotesService(root, replica)

    assert service.open_file("props.md").frontmatter_lines == 4
    assert service.open_file("bom-only.md").frontmatter_lines == 0
    assert service.open_file("plain.md").frontmatter_lines == 0
    # An unterminated block is not frontmatter -- it stays in the body.
    assert service.open_file("unclosed.md").frontmatter_lines == 0


# --- task-34381: revisions read-path (history, verify, export, restore) -----


def _protected_history_service(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> tuple[Path, FileNotesService, bytes, bytes]:
    """One protected note with a pre-edit checkpoint and a delete revision."""
    root = tmp_path / "history-notes"
    root.mkdir()
    note = root / "important.md"
    checkpoint_bytes = b"checkpoint era bytes\n"
    deletion_bytes = b"final deleted bytes\n"
    note.write_bytes(checkpoint_bytes)
    service = FileNotesService(root, replica)
    assert service.protect_path("important.md").status == "ok"
    opened = service.open_file("important.md")
    assert (
        service.save_file(
            opened,
            "edited body\n",
            session_key="session-1",
        ).status
        == "ok"
    )
    # The protected save above committed checkpoint_bytes for session-1.
    note.write_bytes(deletion_bytes)
    current = service.open_file("important.md")
    assert (
        service.delete_file(
            "important.md",
            expected_hash=current.content_hash,
        ).status
        == "ok"
    )
    assert note.exists() is False
    return root, service, checkpoint_bytes, deletion_bytes


def test_revision_history_lists_bounded_most_recent_entries(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    root, service, checkpoint_bytes, deletion_bytes = _protected_history_service(
        tmp_path, replica
    )

    history = service.list_revision_history("important.md", limit=10)

    assert history.replica_warning is None
    kinds = [(entry.kind, entry.session_key) for entry in history.entries]
    # Newest first: the deletion snapshot, then the coalesced session checkpoint.
    assert kinds == [("delete", None), ("pre_edit", "session-1")]
    newest = history.entries[0]
    assert newest.content_hash == _digest(deletion_bytes)
    assert newest.size == len(deletion_bytes)
    oldest = history.entries[1]
    assert oldest.content_hash == _digest(checkpoint_bytes)
    assert (
        service.list_revision_history("important.md", limit=1).entries
        == history.entries[:1]
    )
    assert service.list_revision_history("absent.md").entries == ()
    # Without the replica there is no history to read, and that is reported.
    bare = FileNotesService(root, None)
    try:
        assert bare.list_revision_history("important.md").entries == ()
        assert bare.list_revision_history("important.md").replica_warning
    finally:
        bare.close()


def test_verify_revision_reports_match_mismatch_and_absence(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    _root, service, _checkpoint_bytes, _deletion_bytes = _protected_history_service(
        tmp_path, replica
    )

    verified = service.verify_revision(
        "important.md",
        kind="pre_edit",
        session_key="session-1",
    )
    assert verified.status == "ok"

    mismatch = service.verify_revision(
        "important.md",
        kind="pre_edit",
        session_key="absent",
    )
    assert mismatch.status == "missing"

    # A stored digest that no longer describes the bytes is the corruption
    # shape verify exists to name.
    replica._connection.execute(
        """
        UPDATE revisions SET content_hash = ?
        WHERE kind = 'pre_edit' AND session_key = 'session-1'
        """,
        (_digest(b"not the stored bytes"),),
    )
    corrupted = service.verify_revision(
        "important.md",
        kind="pre_edit",
        session_key="session-1",
    )
    assert corrupted.status == "conflict"
    assert "match" in (corrupted.message or "")


def test_export_revision_streams_exact_bytes_without_clobbering(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    root, service, checkpoint_bytes, _deletion_bytes = _protected_history_service(
        tmp_path, replica
    )

    exported = service.export_revision_file(
        "important.md",
        "recovered.md",
        kind="pre_edit",
        session_key="session-1",
    )

    assert exported.status == "ok"
    assert (root / "recovered.md").read_bytes() == checkpoint_bytes
    assert exported.content_hash == _digest(checkpoint_bytes)
    assert service.session_changes[-1] == SessionChange("created", "recovered.md")

    # Occupied destinations are refused, never replaced.
    (root / "occupied.md").write_bytes(b"keep me")
    occupied = service.export_revision_file(
        "important.md",
        "occupied.md",
        kind="pre_edit",
        session_key="session-1",
    )
    assert occupied.status == "exists"
    assert (root / "occupied.md").read_bytes() == b"keep me"

    absent_revision = service.export_revision_file(
        "important.md",
        "never.md",
        kind="pre_edit",
        session_key="absent",
    )
    assert absent_revision.status == "missing"
    assert not (root / "never.md").exists()


def test_restore_revision_writes_absent_paths_only_and_verifies_hash(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    root, service, checkpoint_bytes, _deletion_bytes = _protected_history_service(
        tmp_path, replica
    )

    restored = service.restore_revision(
        "important.md",
        "restored-copy.md",
        kind="pre_edit",
        session_key="session-1",
    )

    assert restored.status == "ok"
    assert (root / "restored-copy.md").read_bytes() == checkpoint_bytes
    assert restored.content_hash == _digest(checkpoint_bytes)
    assert service.session_changes[-1] == SessionChange(
        "restored",
        "restored-copy.md",
    )
    # The replica tracks the restored path as current content.
    root_key = str(root.resolve())
    assert replica.get_bytes(root_key, "restored-copy.md") == checkpoint_bytes

    occupied = service.restore_revision(
        "important.md",
        "restored-copy.md",
        kind="pre_edit",
        session_key="session-1",
    )
    assert occupied.status == "exists"
    assert "never replaces" in (occupied.message or "")
    assert (root / "restored-copy.md").read_bytes() == checkpoint_bytes


def test_revision_refusals_name_a_hash_that_no_longer_matches(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    _root, service, _checkpoint_bytes, _deletion_bytes = _protected_history_service(
        tmp_path, replica
    )
    replica._connection.execute(
        """
        UPDATE revisions SET content_hash = ?
        WHERE kind = 'pre_edit' AND session_key = 'session-1'
        """,
        (_digest(b"not the stored bytes"),),
    )

    exported = service.export_revision_file(
        "important.md",
        "export.md",
        kind="pre_edit",
        session_key="session-1",
    )
    assert exported.status == "conflict"
    assert "hash" in (exported.message or "").lower()
    assert not (_root / "export.md").exists()

    restored = service.restore_revision(
        "important.md",
        "restore.md",
        kind="pre_edit",
        session_key="session-1",
    )
    assert restored.status == "conflict"
    assert "hash" in (restored.message or "").lower()
    assert not (_root / "restore.md").exists()


def _redeleted_history_service(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> tuple[Path, FileNotesService, bytes, bytes]:
    """One note deleted, restored, and deleted again with new bytes.

    PR #3016 review finding 2's exact sequence: the second delete inserts a
    second NULL-session ``delete`` revision, and every identity-less
    lookup must serve THOSE bytes -- the first cycle's must stay reachable
    only through the history listing's revision id.
    """
    root = tmp_path / "redeleted-notes"
    root.mkdir()
    note = root / "cycled.md"
    first_bytes = b"the first deleted body\n"
    second_bytes = b"a different second deleted body\n"
    service = FileNotesService(root, replica)
    note.write_bytes(first_bytes)
    opened = service.open_file("cycled.md")
    assert (
        service.delete_file("cycled.md", expected_hash=opened.content_hash).status
        == "ok"
    )
    assert service.restore_file("cycled.md").status == "ok"
    note.write_bytes(second_bytes)
    current = service.open_file("cycled.md")
    assert (
        service.delete_file("cycled.md", expected_hash=current.content_hash).status
        == "ok"
    )
    return root, service, first_bytes, second_bytes


def test_deleted_copy_export_writes_the_current_tombstones_bytes(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    """The Export-deleted-copy fallback never serves a stale deletion."""
    root, service, first_bytes, second_bytes = _redeleted_history_service(
        tmp_path, replica
    )

    exported = service.export_revision_file(
        "cycled.md",
        "recovered.md",
        kind="delete",
        session_key=None,
    )

    assert exported.status == "ok"
    assert (root / "recovered.md").read_bytes() == second_bytes
    assert exported.content_hash == _digest(second_bytes)
    # The tombstone itself holds the same second-cycle bytes.
    assert replica.get_restore_bytes(service.root_key, "cycled.md") == second_bytes
    assert first_bytes != second_bytes


def test_history_revision_ids_select_each_deletion_exactly(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    """Each listed History entry can act on exactly its own deletion row."""
    _root, service, first_bytes, second_bytes = _redeleted_history_service(
        tmp_path, replica
    )

    entries = service.list_revision_history("cycled.md", limit=10).entries
    deletions = [entry for entry in entries if entry.kind == "delete"]
    assert len(deletions) == 2
    assert deletions[0].revision_id != deletions[1].revision_id
    older_id = deletions[1].revision_id

    verified = service.verify_revision(
        "cycled.md",
        kind="delete",
        session_key=None,
        revision_id=older_id,
    )
    assert verified.status == "ok"

    exported = service.export_revision_file(
        "cycled.md",
        "first-cycle.md",
        kind="delete",
        session_key=None,
        revision_id=older_id,
    )
    assert exported.status == "ok"
    assert (_root / "first-cycle.md").read_bytes() == first_bytes

    restored = service.restore_revision(
        "cycled.md",
        "second-cycle.md",
        kind="delete",
        session_key=None,
        revision_id=deletions[0].revision_id,
    )
    assert restored.status == "ok"
    assert (_root / "second-cycle.md").read_bytes() == second_bytes


def test_revision_history_limit_is_clamped_to_the_shared_ceiling(
    tmp_path: Path,
    replica: FileNotesReplica,
) -> None:
    """PR #3016 review finding 3: the service cannot request the world."""
    from tldw_chatbook.Notes.file_notes_service import REVISION_HISTORY_MAX_LIMIT

    root = tmp_path / "clamped-notes"
    root.mkdir()
    (root / "busy.md").write_text("body\n", encoding="utf-8")
    service = FileNotesService(root, replica)
    service.protect_path("busy.md")
    for index in range(REVISION_HISTORY_MAX_LIMIT + 50):
        replica.checkpoint(
            service.root_key,
            "busy.md",
            f"body {index}".encode(),
            content_hash=_digest(f"body {index}".encode()),
            session_key=f"session-{index:04d}",
        )

    history = service.list_revision_history("busy.md", limit=1_000_000)

    assert len(history.entries) == REVISION_HISTORY_MAX_LIMIT


def test_revision_export_reports_durability_warning_after_publishing(
    tmp_path: Path,
    replica: FileNotesReplica,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #3016 review finding 9: a failed parent fsync is post-publication.

    The link has already published verified bytes when the folder fsync
    fails, so the export must be recorded and reported as published-with-a-
    warning -- never as an error that leaves an unrecorded file and a retry
    that can only return ``exists``.
    """
    root, service, checkpoint_bytes, _deletion_bytes = _protected_history_service(
        tmp_path, replica
    )

    def failing_fsync(directory: object) -> None:
        raise OSError("directory fsync refused")

    monkeypatch.setattr(service_module, "fsync_parent_directory", failing_fsync)

    exported = service.export_revision_file(
        "important.md",
        "unconfirmed.md",
        kind="pre_edit",
        session_key="session-1",
    )

    assert exported.status == "ok"
    assert (root / "unconfirmed.md").read_bytes() == checkpoint_bytes
    assert exported.replica_warning is not None
    assert "fsync" in exported.replica_warning
    # The published destination is recorded exactly like a clean export.
    assert service.session_changes[-1] == SessionChange("created", "unconfirmed.md")

    # A retry against the same destination names the real state: it exists.
    monkeypatch.undo()
    retry = service.export_revision_file(
        "important.md",
        "unconfirmed.md",
        kind="pre_edit",
        session_key="session-1",
    )
    assert retry.status == "exists"
    assert (root / "unconfirmed.md").read_bytes() == checkpoint_bytes
