"""Representation-safe filesystem primitives for lasting Database Notes sync."""

from __future__ import annotations

import hashlib
import os
import stat
import sys
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from tldw_chatbook.Notes.note_import_windows_fs import (
    OS_WINDOWS_FILESYSTEM,
    WindowsReadOnlyFilesystem,
    discover_import_sources,
    read_discovered_source,
)
from tldw_chatbook.Notes.note_import_plan_models import ImportBounds
from tldw_chatbook.Notes.notes_sync_models import (
    NotesSyncFileIdentity,
    NotesSyncFileObservation,
    NotesSyncSerializationProfile,
)
from tldw_chatbook.Notes.sync_paths import (
    PinnedSyncRoot,
    SafeSyncBytes,
    SafeSyncFileIdentity,
    SyncPathError,
    SyncPathPartialError,
    guarded_rename_available,
)

_UTF8_BOM = b"\xef\xbb\xbf"

#: TASK-34000.16: the reasons ``PosixNotesSyncFilesystem.observe`` raises that
#: are about ONE file's own bytes, metadata or shape. A root walk records these
#: per file and plans the rest of the folder. Not in the set, by decision (fix
#: round 1): ``missing_target`` (the file vanished mid-walk; the runtime
#: ignores it), and the ``read_bytes`` reasons that say the FOLDER moved under
#: the walk -- ``cross_device``, ``target_identity_changed``,
#: ``missing_parent``, ``parent_identity_changed``, ``non_directory_parent``
#: (and ``root_identity_changed``) -- which stay root-level refusals: a plan
#: built over a folder that is no longer the folder would read every unseen
#: bound file as deleted.
FILE_GATE_REASON_CODES: frozenset[str] = frozenset(
    {
        "unsupported_encoding",
        "mixed_newlines",
        "unsupported_newline",
        "unsupported_metadata",
        "max_file_bytes_exceeded",
        "non_regular",
        "multiple_links",
        "link_or_reparse",
        "target_changed_during_read",
        "operation_failed",
        "nested_unsafe_name",
    }
)


def _windows_stable_identity_digest(identity: Any) -> str:
    payload = f"{identity.device}\0{identity.inode}"
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


class NotesSyncFilesystemError(OSError):
    """A bounded lasting-sync filesystem refusal."""

    def __init__(self, reason_code: str):
        self.reason_code = reason_code
        super().__init__(reason_code)


class NotesSyncFilesystemPartialError(NotesSyncFilesystemError):
    """A committed mutation requires durable cleanup or review."""

    def __init__(
        self,
        reason_code: str,
        cleanup_handle: "NotesSyncPrivateCleanupHandle",
    ):
        self.cleanup_handle = cleanup_handle
        super().__init__(reason_code)


@dataclass(frozen=True, slots=True, repr=False)
class NotesSyncPrivateCleanupHandle:
    """Owner-private authority needed to journal a partial filesystem result."""

    private_relative_path: str | None
    cleanup_kind: str | None = None
    private_identity: SafeSyncFileIdentity | None = None

    def __repr__(self) -> str:
        return "NotesSyncPrivateCleanupHandle(<private>)"


@dataclass(frozen=True, slots=True, repr=False)
class NotesSyncFileSnapshot:
    """Private exact-byte and logical-text observation used by review/apply."""

    observation: NotesSyncFileObservation
    text: str
    raw_bytes: bytes
    reviewed_state: SafeSyncBytes
    representation_digest: str
    recovery_bytes: bytes | None = None

    def __repr__(self) -> str:
        return "NotesSyncFileSnapshot(<private>)"


def _canonical_directory(path: Path | str) -> Path:
    selected = Path(path)
    try:
        lexical = selected.lstat()
        canonical = selected.resolve(strict=True)
    except OSError:
        raise NotesSyncFilesystemError("root_unavailable") from None
    if not selected.is_dir():
        raise NotesSyncFilesystemError("root_not_directory")
    if os.path.islink(selected) or getattr(lexical, "st_reparse_tag", 0):
        raise NotesSyncFilesystemError("root_link_or_reparse")
    return canonical


def _overlaps(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


def validate_sync_root_admission(
    candidate: Path | str,
    *,
    sync_roots: Iterable[Path | str] = (),
    file_notes_roots: Iterable[Path | str] = (),
    private_paths: Iterable[Path | str] = (),
) -> Path:
    """Return one canonical root after rejecting every owned overlap."""

    canonical = _canonical_directory(candidate)
    for roots, reason in (
        (sync_roots, "root_overlap"),
        (file_notes_roots, "file_notes_overlap"),
        (private_paths, "private_path_overlap"),
    ):
        for other in roots:
            try:
                other_canonical = Path(other).resolve(strict=True)
            except OSError:
                raise NotesSyncFilesystemError("comparison_root_unavailable") from None
            if _overlaps(canonical, other_canonical):
                raise NotesSyncFilesystemError(reason)
    return canonical


def _parse_supported_text(payload: bytes) -> tuple[str, bool, str, bool]:
    bom = payload.startswith(_UTF8_BOM)
    encoded = payload[len(_UTF8_BOM) :] if bom else payload
    try:
        text = encoded.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise NotesSyncFilesystemError("unsupported_encoding") from None

    without_crlf = text.replace("\r\n", "")
    has_crlf = "\r\n" in text
    has_lf = "\n" in without_crlf
    has_cr = "\r" in without_crlf
    if has_cr and (has_crlf or has_lf):
        raise NotesSyncFilesystemError("mixed_newlines")
    if has_cr:
        raise NotesSyncFilesystemError("unsupported_newline")
    if has_crlf and has_lf:
        raise NotesSyncFilesystemError("mixed_newlines")
    newline = "crlf" if has_crlf else "lf"
    logical = text.replace("\r\n", "\n")
    final_newline = logical.endswith("\n")
    return logical, bom, newline, final_newline


def represented_text(text: str, profile: NotesSyncSerializationProfile) -> str:
    """Return the logical text a file holds once ``text`` is written under ``profile``.

    TASK-34000.2: this is what ``observe(...).text`` reads back after
    :meth:`PosixNotesSyncFilesystem.serialize` writes ``text``. A note and its
    file are in step when this equals the file's text -- NOT when the raw note
    equals it. The profile keeps the file's own final-newline convention, so a
    note typed past its last newline (Ctrl+End, then a word) is written as
    ``"...word\\n"`` while the note itself still reads ``"...word"``.
    Comparing the raw note with the file therefore failed for every correctly
    written file and fenced the whole sync folder at ``postcondition_failed``.

    Args:
        text: Note-side content, with any newline spelling.
        profile: The file representation the write applies.

    Returns:
        The LF-normalized text with the profile's final-newline rule applied.

    Raises:
        TypeError: If ``text`` is not a string.
    """

    if type(text) is not str:
        raise TypeError("text must be a string.")
    logical = text.replace("\r\n", "\n").replace("\r", "\n")
    if profile.final_newline and not logical.endswith("\n"):
        logical += "\n"
    elif not profile.final_newline:
        logical = logical.rstrip("\n")
    return logical


def proven_profile(
    observed: NotesSyncSerializationProfile,
    text: str,
    recorded: NotesSyncSerializationProfile | None,
) -> NotesSyncSerializationProfile:
    """Return the profile an observation proves: a text with no line ending keeps the recorded newline.

    TASK-34000.48: ``_parse_supported_text`` has to report ``lf`` or ``crlf``
    and a text that contains no line ending at all gives it nothing to go on,
    so such a file reads as ``lf`` whatever convention it was written under.
    A CRLF file whose note shrank to one newline-less line was therefore
    re-observed as ``lf`` right after its own correct write and refused at
    ``replacement_postcondition_failed``; committing that observation would
    instead have flipped the file's recorded convention on its next
    multi-line write. The one rule, applied at every comparison and commit:
    an observation whose logical text contains no ``"\\n"`` proves nothing
    about ``newline`` and inherits the recorded one. ``final_newline``,
    ``utf8_bom`` and ``mode`` are always determinate from the bytes and the
    metadata and are never carried, so a genuine BOM or mode difference on
    such a file (FAT32/SMB volumes report one mode for everything) is still
    a representation change.

    Args:
        observed: The profile the bytes on disk parse to.
        text: The observation's logical (LF-normalized) text.
        recorded: The convention recorded for the file -- the binding's, the
            journal's, the reviewed snapshot's or a create's candidate --
            or ``None`` when nothing is recorded (a discovered candidate).

    Returns:
        ``observed`` with ``newline`` taken from ``recorded`` when ``text``
        has no line ending; ``observed`` unchanged otherwise.
    """

    if recorded is None or "\n" in text or observed.newline == recorded.newline:
        return observed
    return NotesSyncSerializationProfile(
        utf8_bom=observed.utf8_bom,
        newline=recorded.newline,
        final_newline=observed.final_newline,
        mode=observed.mode,
    )


def _requested_write_profile(
    expected: NotesSyncFileSnapshot,
    profile: NotesSyncSerializationProfile | None,
) -> NotesSyncSerializationProfile:
    """Return the profile a ``replace`` writes under.

    With no profile asked for, the reviewed state's own parse -- the
    pre-TASK-34000.48 behaviour, byte for byte. A requested profile must be
    one the reviewed state proves: the same BOM, final-newline rule and mode,
    and the same newline unless the reviewed text carries no line ending.

    Raises:
        TypeError: If ``profile`` is not a profile.
        NotesSyncFilesystemError: ``replacement_profile_unproven`` otherwise;
            nothing has been written.
    """

    if profile is None:
        return expected.observation.serialization
    if type(profile) is not NotesSyncSerializationProfile:
        raise TypeError("profile must be a NotesSyncSerializationProfile.")
    if proven_profile(expected.observation.serialization, expected.text, profile) != profile:
        raise NotesSyncFilesystemError("replacement_profile_unproven")
    return profile


def represented_digest(text: str, profile: NotesSyncSerializationProfile) -> str:
    """Return the content digest a file would carry after writing ``text``.

    The binding keeps ONE content digest as the baseline for both sides
    (``notes_sync_runtime.observe_root``); a note is compared against it in
    this form, so a note and the file it was written to share one digest.

    Args:
        text: Note-side content.
        profile: The file representation the binding records.

    Returns:
        The SHA-256 of :func:`represented_text`, as the file side computes it.
    """

    return hashlib.sha256(represented_text(text, profile).encode("utf-8")).hexdigest()


class PosixNotesSyncFilesystem:
    """Writable POSIX adapter composed from one descriptor-pinned root."""

    def __init__(
        self,
        selected_root: Path | str,
        *,
        max_file_bytes: int = 10 * 1024 * 1024,
        identity_claimed: Callable[[int, int], bool] | None = None,
    ):
        """Compose the adapter over one pinned root.

        Args:
            selected_root: The sync root directory.
            max_file_bytes: The largest file an observation reads.
            identity_claimed: Whether ``(device, inode)`` is recorded by an
                active binding (TASK-34789). A file this adapter writes or
                creates avoids such an inode number; the check is advisory,
                and ``PinnedSyncRoot._create_temporary`` lists what gets
                through. ``None`` (a read-only use, a harness without a
                store) asks nothing.
        """

        if not self.supports_writes():
            raise NotesSyncFilesystemError("writable_adapter_unavailable")
        if type(max_file_bytes) is not int or max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be a positive integer.")
        self.canonical_root = _canonical_directory(selected_root)
        self._max_file_bytes = max_file_bytes
        self._root = PinnedSyncRoot(
            self.canonical_root, identity_claimed=identity_claimed
        )

    @staticmethod
    def supports_writes(*, platform: str | None = None) -> bool:
        """Return whether guarded replacement is available on this platform."""

        selected = sys.platform if platform is None else platform
        return os.name == "posix" and guarded_rename_available(platform=selected)

    def __enter__(self) -> "PosixNotesSyncFilesystem":
        self._root.__enter__()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._root.__exit__(exc_type, exc, traceback)

    @staticmethod
    def _metadata_issue(snapshot: SafeSyncBytes) -> str | None:
        if snapshot.flags or snapshot.has_extended_acl:
            return "unsupported_metadata"
        # TASK-32244: this gate stands in for "sync can replace this file".
        # It used to demand `owner_group == os.getegid()`, which refuses every
        # file carrying any other group the caller belongs to -- and every file
        # under a directory with a foreign setgid group -- even though the
        # caller owns it and can write it. Ask ownership, then the bits.
        # It stays an OWNERSHIP gate (`d2f5901467`): a file belonging to
        # another local user is refused however permissive its mode is. Mode
        # bits are the weakest proxy there anyway -- replacement is a rename
        # governed by the directory, not by the file.
        if snapshot.owner_user == os.geteuid():
            writable = bool(snapshot.mode & stat.S_IWUSR)
        elif snapshot.owner_group in os.getgroups():
            writable = bool(snapshot.mode & stat.S_IWGRP)
        else:
            return "unsupported_metadata"
        return None if writable else "unsupported_metadata"

    def observe(
        self,
        relative_path: Path | str,
        *,
        require_writable: bool = True,
    ) -> NotesSyncFileSnapshot:
        """Capture exact representation and stable identity without mutation."""

        try:
            reviewed = self._root.read_bytes(
                relative_path,
                max_bytes=self._max_file_bytes,
            )
        except SyncPathError as exc:
            raise NotesSyncFilesystemError(exc.reason) from None
        metadata_issue = self._metadata_issue(reviewed)
        if require_writable and metadata_issue is not None:
            raise NotesSyncFilesystemError(metadata_issue)
        text, bom, newline, final_newline = _parse_supported_text(reviewed.content)
        observation = NotesSyncFileObservation(
            relative_path=reviewed.relative_path.as_posix(),
            identity=NotesSyncFileIdentity(
                device=reviewed.identity.device,
                inode=reviewed.identity.inode,
                link_count=reviewed.identity.link_count,
            ),
            content_digest=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            size_bytes=len(reviewed.content),
            serialization=NotesSyncSerializationProfile(
                utf8_bom=bom,
                newline=newline,
                final_newline=final_newline,
                mode=reviewed.mode,
            ),
        )
        return NotesSyncFileSnapshot(
            observation=observation,
            text=text,
            raw_bytes=reviewed.content,
            reviewed_state=reviewed,
            representation_digest=hashlib.sha256(reviewed.content).hexdigest(),
        )

    @staticmethod
    def serialize(text: str, profile: NotesSyncSerializationProfile) -> bytes:
        """Apply one captured profile after normalizing note-side newlines."""

        logical = represented_text(text, profile)
        represented = (
            logical.replace("\n", "\r\n") if profile.newline == "crlf" else logical
        )
        encoded = represented.encode("utf-8")
        return (_UTF8_BOM + encoded) if profile.utf8_bom else encoded

    def replace(
        self,
        relative_path: Path | str,
        text: str,
        *,
        expected: NotesSyncFileSnapshot,
        profile: NotesSyncSerializationProfile | None = None,
    ) -> NotesSyncFileSnapshot:
        """Replace only the exact state presented for review.

        Args:
            relative_path: The file, relative to the root.
            text: The note text to write.
            expected: The exact reviewed state the replacement is conditional on.
            profile: The representation to write under; defaults to the one
                ``expected`` parses to. TASK-34000.48: the executor passes the
                RECORDED profile here because a reviewed file whose text has
                no line ending parses to ``lf`` whatever its convention, and a
                multi-line write under that parse would flip a CRLF file. Only
                a profile the reviewed state proves is accepted: the same BOM,
                final-newline rule and mode, and the same newline unless the
                reviewed text carries no line ending.

        Raises:
            NotesSyncFilesystemError: ``replacement_profile_unproven`` when
                ``profile`` is not one ``expected`` can carry; nothing is
                written.
        """

        if type(expected) is not NotesSyncFileSnapshot:
            raise TypeError("expected must be a NotesSyncFileSnapshot.")
        metadata_issue = self._metadata_issue(expected.reviewed_state)
        if metadata_issue is not None:
            raise NotesSyncFilesystemError(metadata_issue)
        profile = _requested_write_profile(expected, profile)
        payload = self.serialize(text, profile)
        try:
            self._root.replace_bytes(
                relative_path,
                payload,
                expected=expected.reviewed_state,
                mode=profile.mode,
            )
        except SyncPathPartialError as exc:
            raise NotesSyncFilesystemPartialError(
                exc.reason,
                NotesSyncPrivateCleanupHandle(
                    self._cleanup_relative_path(relative_path, exc.cleanup_leaf),
                    exc.reason,
                    exc.cleanup_identity,
                ),
            ) from None
        except SyncPathError as exc:
            raise NotesSyncFilesystemError(exc.reason) from None
        try:
            observed = self.observe(relative_path)
        except NotesSyncFilesystemError:
            raise NotesSyncFilesystemPartialError(
                "replacement_postcondition_failed",
                NotesSyncPrivateCleanupHandle(
                    Path(relative_path).as_posix(),
                    "replacement_postcondition_failed",
                ),
            ) from None
        # TASK-34000.48: the bytes ARE the comparison; a newline-free result
        # proves nothing about ``newline`` and inherits the profile written.
        if (
            observed.raw_bytes != payload
            or proven_profile(observed.observation.serialization, observed.text, profile)
            != profile
        ):
            raise NotesSyncFilesystemPartialError(
                "replacement_postcondition_failed",
                NotesSyncPrivateCleanupHandle(
                    Path(relative_path).as_posix(),
                    "replacement_postcondition_failed",
                ),
            )
        return NotesSyncFileSnapshot(
            observation=observed.observation,
            text=observed.text,
            raw_bytes=observed.raw_bytes,
            reviewed_state=observed.reviewed_state,
            representation_digest=observed.representation_digest,
            recovery_bytes=expected.raw_bytes,
        )

    def create(
        self,
        relative_path: Path | str,
        text: str,
        *,
        profile: NotesSyncSerializationProfile,
    ) -> NotesSyncFileSnapshot:
        """Create one absent file through guarded no-replace authority."""

        if type(profile) is not NotesSyncSerializationProfile:
            raise TypeError("profile must be a NotesSyncSerializationProfile.")
        payload = self.serialize(text, profile)
        try:
            self._root.replace_bytes(
                relative_path,
                payload,
                expected=None,
                mode=profile.mode,
            )
        except SyncPathPartialError as exc:
            raise NotesSyncFilesystemPartialError(
                exc.reason,
                NotesSyncPrivateCleanupHandle(
                    self._cleanup_relative_path(relative_path, exc.cleanup_leaf),
                    exc.reason,
                    exc.cleanup_identity,
                ),
            ) from None
        except SyncPathError as exc:
            raise NotesSyncFilesystemError(exc.reason) from None
        try:
            observed = self.observe(relative_path)
        except NotesSyncFilesystemError:
            raise NotesSyncFilesystemPartialError(
                "replacement_postcondition_failed",
                NotesSyncPrivateCleanupHandle(
                    Path(relative_path).as_posix(),
                    "replacement_postcondition_failed",
                ),
            ) from None
        if (
            observed.raw_bytes != payload
            or proven_profile(observed.observation.serialization, observed.text, profile)
            != profile
        ):
            raise NotesSyncFilesystemPartialError(
                "replacement_postcondition_failed",
                NotesSyncPrivateCleanupHandle(
                    Path(relative_path).as_posix(),
                    "replacement_postcondition_failed",
                ),
            )
        return observed

    def delete(self, *, expected: NotesSyncFileSnapshot) -> None:
        """Remove one exact reviewed file through a guarded private quarantine."""

        if type(expected) is not NotesSyncFileSnapshot:
            raise TypeError("expected must be a NotesSyncFileSnapshot.")
        metadata_issue = self._metadata_issue(expected.reviewed_state)
        if metadata_issue is not None:
            raise NotesSyncFilesystemError(metadata_issue)
        source = expected.reviewed_state.relative_path
        quarantine = source.parent / f".{source.name}.tmp-{uuid.uuid4().hex}"
        try:
            moved = self._root.move_file(
                source,
                quarantine,
                expected=expected.reviewed_state,
            )
        except SyncPathPartialError as exc:
            raise NotesSyncFilesystemPartialError(
                exc.reason,
                NotesSyncPrivateCleanupHandle(
                    self._cleanup_relative_path(quarantine, exc.cleanup_leaf),
                    exc.reason,
                    exc.cleanup_identity,
                ),
            ) from None
        except SyncPathError as exc:
            raise NotesSyncFilesystemError(exc.reason) from None
        try:
            self._root.cleanup_private_file(
                quarantine,
                expected_identity=moved.identity,
            )
        except SyncPathPartialError as exc:
            raise NotesSyncFilesystemPartialError(
                exc.reason,
                NotesSyncPrivateCleanupHandle(
                    self._cleanup_relative_path(quarantine, exc.cleanup_leaf),
                    exc.reason,
                    exc.cleanup_identity or moved.identity,
                ),
            ) from None
        except SyncPathError:
            raise NotesSyncFilesystemPartialError(
                "replacement_cleanup_pending",
                NotesSyncPrivateCleanupHandle(
                    quarantine.as_posix(),
                    "replacement_cleanup_pending",
                    moved.identity,
                ),
            ) from None
        try:
            self.observe(source)
        except NotesSyncFilesystemError as exc:
            if exc.reason_code == "missing_target":
                return
            raise NotesSyncFilesystemPartialError(
                "deletion_postcondition_failed",
                NotesSyncPrivateCleanupHandle(None),
            ) from None
        raise NotesSyncFilesystemPartialError(
            "deletion_postcondition_failed",
            NotesSyncPrivateCleanupHandle(None),
        )

    @staticmethod
    def _cleanup_relative_path(
        target_path: Path | str,
        cleanup_leaf: str | None,
    ) -> str | None:
        if cleanup_leaf is None:
            return None
        cleanup = Path(cleanup_leaf)
        target = Path(target_path)
        if len(cleanup.parts) == 1 and cleanup.name != target.name:
            cleanup = target.parent / cleanup
        return cleanup.as_posix()

    def resolve_cleanup(self, handle: NotesSyncPrivateCleanupHandle) -> None:
        """Remove only a displaced private replacement after durable admission."""

        if type(handle) is not NotesSyncPrivateCleanupHandle:
            raise TypeError("handle must be a NotesSyncPrivateCleanupHandle.")
        if (
            handle.cleanup_kind != "replacement_cleanup_pending"
            or handle.private_relative_path is None
            or handle.private_identity is None
        ):
            raise NotesSyncFilesystemError("cleanup_requires_review")
        try:
            self._root.cleanup_private_file(
                handle.private_relative_path,
                expected_identity=handle.private_identity,
            )
        except SyncPathPartialError as exc:
            raise NotesSyncFilesystemPartialError(
                exc.reason,
                NotesSyncPrivateCleanupHandle(
                    self._cleanup_relative_path(
                        handle.private_relative_path,
                        exc.cleanup_leaf,
                    ),
                    exc.reason,
                    exc.cleanup_identity,
                ),
            ) from None
        except SyncPathError as exc:
            raise NotesSyncFilesystemError(exc.reason) from None

    def move(
        self,
        destination_path: Path | str,
        *,
        expected: NotesSyncFileSnapshot,
    ) -> NotesSyncFileSnapshot:
        """Move one exact reviewed file without copy/delete fallback."""

        if type(expected) is not NotesSyncFileSnapshot:
            raise TypeError("expected must be a NotesSyncFileSnapshot.")
        metadata_issue = self._metadata_issue(expected.reviewed_state)
        if metadata_issue is not None:
            raise NotesSyncFilesystemError(metadata_issue)
        try:
            self._root.move_file(
                expected.reviewed_state.relative_path,
                destination_path,
                expected=expected.reviewed_state,
            )
        except SyncPathPartialError as exc:
            raise NotesSyncFilesystemPartialError(
                exc.reason,
                NotesSyncPrivateCleanupHandle(
                    self._cleanup_relative_path(destination_path, exc.cleanup_leaf),
                    exc.reason,
                    exc.cleanup_identity,
                ),
            ) from None
        except SyncPathError as exc:
            raise NotesSyncFilesystemError(exc.reason) from None
        try:
            moved = self.observe(destination_path)
        except NotesSyncFilesystemError:
            raise NotesSyncFilesystemPartialError(
                "move_postcondition_failed",
                NotesSyncPrivateCleanupHandle(
                    Path(destination_path).as_posix(),
                    "move_postcondition_failed",
                ),
            ) from None
        reviewed = expected.observation.serialization
        if (
            moved.raw_bytes != expected.raw_bytes
            or moved.observation.identity != expected.observation.identity
            or proven_profile(moved.observation.serialization, moved.text, reviewed)
            != reviewed
        ):
            raise NotesSyncFilesystemPartialError(
                "move_postcondition_failed",
                NotesSyncPrivateCleanupHandle(
                    Path(destination_path).as_posix(),
                    "move_postcondition_failed",
                ),
            )
        return moved


@dataclass(frozen=True, slots=True, repr=False)
class WindowsNotesSyncObservation:
    """Private observation produced by the existing native Windows reader."""

    relative_path: str
    text: str
    content_digest: str
    representation_digest: str
    stable_identity_digest: str
    freshness_digest: str
    size_bytes: int
    serialization: NotesSyncSerializationProfile

    def __repr__(self) -> str:
        return "WindowsNotesSyncObservation(<private>)"


class WindowsNotesSyncObservationFilesystem:
    """Native no-reparse Windows observation without write authority."""

    def __init__(
        self,
        selected_root: Path | str,
        *,
        bounds: ImportBounds,
        filesystem: WindowsReadOnlyFilesystem = OS_WINDOWS_FILESYSTEM,
    ) -> None:
        self._root = filesystem.absolute(Path(selected_root))
        self._bounds = bounds
        self._filesystem = filesystem

    @staticmethod
    def supports_writes() -> bool:
        return False

    def observe(self) -> tuple[WindowsNotesSyncObservation, ...]:
        """Discover and read through the existing native read-only adapter."""

        discovery = discover_import_sources(
            [self._root],
            self._bounds,
            filesystem=self._filesystem,
        )
        observations: list[WindowsNotesSyncObservation] = []
        identities: set[str] = set()
        for candidate in discovery.candidates:
            if candidate.source.source_path.suffix.lower() not in {
                ".md",
                ".markdown",
                ".txt",
            }:
                continue
            payload = read_discovered_source(
                candidate,
                self._bounds,
                filesystem=self._filesystem,
            )
            text, bom, newline, final_newline = _parse_supported_text(payload)
            relative = candidate.source.source_path.relative_to(self._root).as_posix()
            stable_identity_digest = _windows_stable_identity_digest(candidate.identity)
            if stable_identity_digest in identities:
                raise NotesSyncFilesystemError("duplicate_stable_identity")
            identities.add(stable_identity_digest)
            freshness_payload = "\0".join(
                str(value)
                for value in (
                    candidate.identity.mode,
                    candidate.identity.size,
                    candidate.identity.modified_ns,
                    candidate.identity.changed_ns,
                    hashlib.sha256(payload).hexdigest(),
                )
            )
            observations.append(
                WindowsNotesSyncObservation(
                    relative_path=relative,
                    text=text,
                    content_digest=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    representation_digest=hashlib.sha256(payload).hexdigest(),
                    stable_identity_digest=stable_identity_digest,
                    freshness_digest=hashlib.sha256(
                        freshness_payload.encode("ascii")
                    ).hexdigest(),
                    size_bytes=candidate.size_bytes,
                    serialization=NotesSyncSerializationProfile(
                        utf8_bom=bom,
                        newline=newline,
                        final_newline=final_newline,
                        mode=candidate.identity.mode & 0o7777,
                    ),
                )
            )
        return tuple(observations)


__all__ = [
    "NotesSyncFileSnapshot",
    "NotesSyncFilesystemError",
    "NotesSyncFilesystemPartialError",
    "NotesSyncPrivateCleanupHandle",
    "PosixNotesSyncFilesystem",
    "WindowsNotesSyncObservationFilesystem",
    "WindowsNotesSyncObservation",
    "proven_profile",
    "represented_digest",
    "represented_text",
    "validate_sync_root_admission",
]
