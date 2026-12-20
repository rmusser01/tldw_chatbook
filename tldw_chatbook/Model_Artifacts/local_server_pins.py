"""Durable local-server claims for one exact managed artifact closure."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from tldw_chatbook.Backup_Recovery.bootstrap import _read
from tldw_chatbook.Backup_Recovery.native_files import pinned_directory
from tldw_chatbook.Backup_Recovery.profile_paths import (
    MODEL_SERVER_CLAIMS_DIRECTORY as CLAIMS_DIRECTORY,
)
from tldw_chatbook.Utils.local_process_pins import ProcessPin, canonical_uuid4
from tldw_chatbook.Utils.private_paths import (
    PrivateFileWritePrecondition,
    atomic_private_write_bytes,
    secure_private_directory,
    unlink_private_file,
)

from .leases import ArtifactLeaseKey, ArtifactOperationLease, LeaseMode
from .service import (
    ArtifactInUseError,
    ArtifactRef,
    ArtifactStateError,
    _parse_reference,
)

_MAX_CLAIMS = 64
_MAX_CLAIM_BYTES = 8 * 1024
_PIN_LOCK = ArtifactLeaseKey("!local-server-claims", "1", "writer")
_TEMP_NAME = re.compile(r"\.[a-f0-9-]{36}\.json\.[a-f0-9]{16}\.tmp\Z")


@dataclass(frozen=True)
class _Claim:
    process: ProcessPin
    references: tuple[ArtifactRef, ...]

    def encode(self) -> bytes:
        encoded = json.dumps(
            {
                "version": 1,
                "process": self.process.model_dump(mode="json"),
                "references": [reference.to_dict() for reference in self.references],
            },
            separators=(",", ":"),
        ).encode("utf-8")
        if len(encoded) > _MAX_CLAIM_BYTES:
            raise ArtifactStateError("model_local_server_claim_too_large")
        return encoded


def _decode(parent: int, name: str) -> _Claim:
    if not name.endswith(".json"):
        raise ValueError("invalid_model_claim_name")
    claim_id = canonical_uuid4(name.removesuffix(".json"))
    raw = _read(parent, name, max_bytes=_MAX_CLAIM_BYTES)
    if set(raw) != {"version", "process", "references"}:
        raise ValueError("invalid_model_claim")
    process = ProcessPin.model_validate(raw["process"])
    references = raw["references"]
    if type(references) is not list or not references or claim_id != process.claim_id:
        raise ValueError("invalid_model_claim")
    closure = tuple(_parse_reference(ref, "model pin") for ref in references)
    if closure != tuple(sorted(set(closure))):
        raise ValueError("invalid_model_claim")
    return _Claim(process, closure)


@contextmanager
def _claims_directory(directory: Path) -> Iterator[int]:
    with pinned_directory(directory) as parent:
        info = os.fstat(parent)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise OSError("model_claim_directory_not_private")
        yield parent


def _claims(directory: Path) -> Iterator[tuple[str, _Claim]]:
    try:
        directory.lstat()
    except FileNotFoundError:
        return
    try:
        with _claims_directory(directory) as parent, os.scandir(parent) as entries:
            for index, entry in enumerate(entries):
                if index >= _MAX_CLAIMS * 2:
                    raise ValueError("too_many_model_claim_files")
                # A failed atomic write may leave an unpublished temporary file.
                # The previously committed marker remains authoritative.
                if _TEMP_NAME.fullmatch(entry.name):
                    continue
                try:
                    claim = _decode(parent, entry.name)
                except FileNotFoundError:
                    continue  # An owning launcher can retire its exact claim.
                yield entry.name, claim
    except (OSError, ValueError, RecursionError):
        raise ArtifactStateError("model_local_server_claim_unavailable") from None


def _lock(lock_root: Path, timeout: float) -> ArtifactOperationLease:
    return ArtifactOperationLease(
        lock_root, _PIN_LOCK, LeaseMode.EXCLUSIVE, timeout_seconds=timeout
    )


def _spawn_intent(marker: ProcessPin) -> dict[str, object]:
    return marker.model_dump(exclude={"child_pid", "child_birth"})


class LocalServerArtifactPin:
    """Retain one path-free artifact claim beyond the app's OS lease lifetime."""

    def __init__(self, lock_root: Path, claim: _Claim, timeout: float) -> None:
        self._root = lock_root
        self._claim = claim
        self._timeout = timeout
        self._path = lock_root / CLAIMS_DIRECTORY / f"{claim.process.claim_id}.json"
        self._closed = False

    def record_child(self, marker: ProcessPin) -> None:
        """Update the exact write-ahead record with the spawned child's identity."""
        if type(marker) is not ProcessPin:
            raise ArtifactStateError("model_local_server_claim_changed")
        marker = ProcessPin.model_validate(marker.model_dump())
        with (
            _lock(self._root, self._timeout),
            _claims_directory(self._path.parent) as parent,
        ):
            initial = self._claim.process
            if (
                self._closed
                or marker.child_pid is None
                or _spawn_intent(marker) != _spawn_intent(initial)
                or (initial.child_pid is not None and marker != initial)
                or _decode(parent, self._path.name) != self._claim
            ):
                raise ArtifactStateError("model_local_server_claim_changed")
            updated = _Claim(marker, self._claim.references)
            identity = os.stat(self._path.name, dir_fd=parent, follow_symlinks=False)
            atomic_private_write_bytes(
                self._path,
                updated.encode(),
                target_precondition=PrivateFileWritePrecondition(
                    (identity.st_dev, identity.st_ino)
                ),
            )
            self._claim = updated

    def close(self) -> None:
        """Retire the exact record after the owner proves no child is left."""
        if self._closed:
            return
        # The launch still owns the artifact lease. Cleanup must also work
        # while maintenance has paused new admissions and is waiting for it.
        with _claims_directory(self._path.parent) as parent:
            try:
                stored = _decode(parent, self._path.name)
            except FileNotFoundError:
                self._closed = True
                return
            # A failed update can report failure after renaming the child record.
            if stored.references != self._claim.references or _spawn_intent(
                stored.process
            ) != _spawn_intent(self._claim.process):
                raise ArtifactStateError("model_local_server_claim_changed")
            unlink_private_file(self._path)
            self._closed = True


def publish_claim(
    lock_root: Path,
    references: tuple[ArtifactRef, ...],
    marker: ProcessPin,
    timeout: float,
) -> LocalServerArtifactPin:
    """Publish one complete write-ahead claim while the caller holds shared leases."""
    if type(marker) is not ProcessPin or marker.child_pid is not None:
        raise ArtifactStateError("model_local_server_claim_invalid")
    marker = ProcessPin.model_validate(marker.model_dump())
    if marker.owner_pid != os.getpid():
        raise ArtifactStateError("model_local_server_claim_invalid")
    claim = _Claim(marker, tuple(sorted(references)))
    encoded = claim.encode()
    directory = lock_root / CLAIMS_DIRECTORY
    with _lock(lock_root, timeout):
        if not secure_private_directory(
            directory, create=True, application_owned=True
        ).verified_private:
            raise ArtifactStateError("model_local_server_claim_unavailable")
        with pinned_directory(lock_root) as parent:
            os.fsync(parent)
        count = 0
        for name, current in _claims(directory):
            if current.process.can_retire():
                unlink_private_file(directory / name)
            else:
                count += 1
        if count >= _MAX_CLAIMS:
            raise ArtifactStateError("model_local_server_claim_limit")
        atomic_private_write_bytes(
            directory / f"{marker.claim_id}.json",
            encoded,
            target_precondition=PrivateFileWritePrecondition.missing(),
        )
    return LocalServerArtifactPin(lock_root, claim, timeout)


def is_pinned(lock_root: Path, reference: ArtifactRef, timeout: float) -> bool:
    """Inspect the exact model identity under the caller's target-exclusive lease."""
    directory = lock_root / CLAIMS_DIRECTORY
    try:
        directory.lstat()
    except FileNotFoundError:
        return False
    with _lock(lock_root, timeout):
        return any(
            reference in claim.references and not claim.process.can_retire()
            for _, claim in _claims(directory)
        )


def has_retained_claims(lock_root: Path, timeout: float) -> bool:
    """Check for a live or uncertain model-backed local server."""
    directory = lock_root / CLAIMS_DIRECTORY
    try:
        directory.lstat()
    except FileNotFoundError:
        return False
    with _lock(lock_root, timeout):
        return any(not claim.process.can_retire() for _, claim in _claims(directory))


def require_idle_for_replacement(paths: Iterable[Path]) -> None:
    """Check affected model stores under native exclusive maintenance admission."""
    model_roots: dict[Path, list[Path]] = {}
    for path in paths:
        managed = next(
            (
                parent
                for parent in (path, *path.parents)
                if parent.name == "managed" and parent.parent.name == "models"
            ),
            None,
        )
        if managed is None and path.name == "models":
            managed = path / "managed"
        if managed is not None:
            model_roots.setdefault(managed, []).append(path)

    for root, affected in model_roots.items():
        directory = root / "locks" / CLAIMS_DIRECTORY
        if any(path.is_relative_to(directory) for path in affected):
            raise ArtifactStateError("model_local_server_claim_device_local")
        for _, claim in _claims(directory):
            if claim.process.can_retire():
                continue
            protected = (
                directory,
                *(
                    root / "artifacts" / ref.artifact_id / ref.revision / ref.variant
                    for ref in claim.references
                ),
            )
            if any(
                left.is_relative_to(right) or right.is_relative_to(left)
                for left in affected
                for right in protected
            ):
                raise ArtifactInUseError("model_local_server_artifact_in_use")
