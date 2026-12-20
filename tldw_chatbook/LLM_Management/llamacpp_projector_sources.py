"""Exact managed and external projector choices for llama.cpp."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from tldw_chatbook.Model_Artifacts import (
    ArtifactDescriptor,
    ArtifactError,
    ArtifactFormat,
    ArtifactRef,
    ArtifactRole,
    InstalledArtifact,
    ModelArtifactService,
    ProvenanceClass,
)
from tldw_chatbook.Model_Artifacts.gguf_admission import (
    GGUFError,
    GGUFSourceChangedError,
    GGUFSourceIdentity,
    OpenedLocalGGUF,
    inspect_projector_structure,
    open_local_gguf,
)
from tldw_chatbook.Model_Artifacts.service import (
    ManagedProjectorPathError,
    projector_manifest_file,
)

if TYPE_CHECKING:
    from tldw_chatbook.LLM_Management.snapshot_models import FileIdentity

_HASH_CHUNK_BYTES = 1024 * 1024
_CHANGED = "The selected projector changed. Choose it again or clear the projector."
_UNAVAILABLE = "The projector GGUF is unavailable or invalid."
_MANAGED_PATH = "Choose a managed projector through the managed picker."


class ProjectorSourceError(GGUFError):
    """A path-private projector source failure."""


class ProjectorMode(StrEnum):
    """The explicit authority for a llama.cpp companion."""

    UNSET = "unset"
    MANAGED = "managed"
    EXTERNAL = "external"


@dataclass(frozen=True, slots=True)
class ProjectorSelection:
    """One exact projector choice used by the current launch draft."""

    mode: ProjectorMode
    managed_ref: ArtifactRef | None = None
    external_path: Path | None = field(default=None, repr=False)
    external_stamp: GGUFSourceIdentity | None = field(default=None, repr=False)
    managed_stamp: GGUFSourceIdentity | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Require the complete source identity for the chosen mode."""
        if type(self.mode) is not ProjectorMode:
            raise TypeError("mode must be a ProjectorMode")
        if self.mode is ProjectorMode.MANAGED:
            valid = (
                type(self.managed_ref) is ArtifactRef
                and self.external_path is None
                and self.external_stamp is None
                and (
                    self.managed_stamp is None
                    or type(self.managed_stamp) is GGUFSourceIdentity
                )
            )
        elif self.mode is ProjectorMode.EXTERNAL:
            valid = (
                self.managed_ref is None
                and isinstance(self.external_path, Path)
                and type(self.external_stamp) is GGUFSourceIdentity
                and self.managed_stamp is None
            )
        else:
            valid = (
                self.managed_ref is None
                and self.external_path is None
                and self.external_stamp is None
                and self.managed_stamp is None
            )
        if not valid:
            raise ValueError(
                "Projector selection has incomplete or conflicting source authority."
            )


_Evidence = Literal["bundle", "same_revision", "manual"]


@dataclass(frozen=True, slots=True)
class ManagedProjectorChoice:
    """One path-private label and its exact pairing evidence."""

    reference: ArtifactRef
    label: str
    evidence: _Evidence


def projector_choices(
    model: ArtifactDescriptor | None,
    installed: Iterable[InstalledArtifact],
) -> tuple[ManagedProjectorChoice, ...]:
    """Project healthy, explicitly tagged companions without selecting one."""
    from tldw_chatbook.Model_Artifacts.remote_huggingface import (
        pinned_repository_identity,
    )

    reviewed_model = (
        model
        if model is not None
        and model.role is ArtifactRole.ROOT
        and model.format is ArtifactFormat.GGUF
        else None
    )
    reviewed_bundle = (
        frozenset(reviewed_model.dependencies)
        if reviewed_model is not None
        and ProvenanceClass.CHATBOOK_CURATED in reviewed_model.provenance
        else frozenset()
    )
    model_repository = (
        pinned_repository_identity(reviewed_model)
        if reviewed_model is not None
        else None
    )
    choices: list[ManagedProjectorChoice] = []
    for item in installed:
        descriptor = item.descriptor
        if (
            descriptor is None
            or item.error is not None
            or projector_manifest_file(descriptor) is None
        ):
            continue
        evidence: _Evidence = "manual"
        if descriptor.reference in reviewed_bundle:
            evidence = "bundle"
        elif (
            model_repository is not None
            and ProvenanceClass.INTEGRITY_VERIFIED in descriptor.provenance
            and pinned_repository_identity(descriptor) == model_repository
        ):
            evidence = "same_revision"
        choices.append(
            ManagedProjectorChoice(
                descriptor.reference, _projector_label(descriptor), evidence
            )
        )
    priority = {"bundle": 0, "same_revision": 1, "manual": 2}
    return tuple(
        sorted(choices, key=lambda item: (priority[item.evidence], item.reference))
    )


def _projector_label(descriptor: ArtifactDescriptor) -> str:
    title = descriptor.model_id
    if not title.isprintable() or "/" in title or "\\" in title:
        title = "Projector GGUF"
    token = hashlib.sha256(
        descriptor.reference.lease_key().canonical_identity.encode("ascii")
    ).hexdigest()[:12]
    if ProvenanceClass.LOCAL_INTEGRITY_RECORDED in descriptor.provenance:
        provenance = "local integrity recorded"
    elif ProvenanceClass.INTEGRITY_VERIFIED in descriptor.provenance:
        provenance = "integrity verified"
    else:
        provenance = "Chatbook curated"
    return f"{title[:96]} · {token} · {provenance}"


def _canonical_observation(opened: OpenedLocalGGUF) -> Path:
    """Resolve the parent spelling and prove it still reaches the open node."""
    # The no-follow open already checked the selected leaf. Check the
    # resolved name too, so a redirected ancestor cannot supply another node.
    canonical = opened.path.resolve(strict=True)
    with open_local_gguf(canonical) as resolved:
        if resolved.identity != opened.identity:
            raise ProjectorSourceError(_CHANGED)
    return canonical


def observe_external_projector(
    path: Path, service: ModelArtifactService
) -> ProjectorSelection:
    """Inspect the selected header and capture a session-local descriptor stamp."""
    try:
        service.refuse_managed_projector_path(path)
        with open_local_gguf(path) as opened:
            inspect_projector_structure(
                opened.handle, file_size=opened.identity.size_bytes
            )
            canonical = _canonical_observation(opened)
            service.refuse_managed_projector_path(canonical)
            return ProjectorSelection(
                ProjectorMode.EXTERNAL,
                external_path=canonical,
                external_stamp=opened.identity,
            )
    except ProjectorSourceError:
        raise
    except ManagedProjectorPathError:
        raise ProjectorSourceError(_MANAGED_PATH) from None
    except GGUFSourceChangedError:
        raise ProjectorSourceError(_CHANGED) from None
    except (ArtifactError, OSError, RuntimeError, GGUFError):
        raise ProjectorSourceError(_UNAVAILABLE) from None


def inspect_projector(
    path: Path,
    *,
    expected_stamp: GGUFSourceIdentity | None = None,
    expected_sha256: str | None = None,
    expected_size_bytes: int | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> FileIdentity:
    """Verify one exact bounded projector from the open regular file."""
    from tldw_chatbook.LLM_Management.snapshot_models import FileIdentity

    def check_cancelled() -> None:
        if cancelled():
            raise ProjectorSourceError("Projector preparation cancelled.")

    check_cancelled()
    try:
        with open_local_gguf(path) as opened:
            observed = opened.identity
            if expected_stamp is not None and observed != expected_stamp:
                raise ProjectorSourceError(_CHANGED)
            if (
                expected_size_bytes is not None
                and observed.size_bytes != expected_size_bytes
            ):
                raise ProjectorSourceError(_UNAVAILABLE)
            inspect_projector_structure(opened.handle, file_size=observed.size_bytes)
            opened.handle.seek(0)
            digest = hashlib.sha256()
            remaining = observed.size_bytes
            while remaining:
                check_cancelled()
                chunk = opened.handle.read(min(remaining, _HASH_CHUNK_BYTES))
                if not chunk:
                    raise ProjectorSourceError(_CHANGED)
                digest.update(chunk)
                remaining -= len(chunk)
            check_cancelled()
            sha256 = digest.hexdigest()
            if expected_sha256 is not None and sha256 != expected_sha256:
                raise ProjectorSourceError(
                    "The managed projector failed its digest check."
                )
            canonical = _canonical_observation(opened)
            return FileIdentity(
                canonical,
                observed.device,
                observed.inode,
                observed.size_bytes,
                observed.modified_ns,
                observed.changed_ns,
                sha256,
            )
    except ProjectorSourceError:
        raise
    except GGUFSourceChangedError:
        raise ProjectorSourceError(_CHANGED) from None
    except (OSError, RuntimeError, GGUFError):
        raise ProjectorSourceError(_UNAVAILABLE) from None


def projector_identity_is_current(identity: FileIdentity) -> bool:
    """Check the admitted stamp again without hashing or following the leaf."""
    try:
        with open_local_gguf(identity.path) as opened:
            stamp = opened.identity
            return (
                opened.path.resolve(strict=True) == identity.path
                and stamp.device == identity.device
                and stamp.inode == identity.inode
                and stamp.size_bytes == identity.size_bytes
                and stamp.modified_ns == identity.mtime_ns
                and stamp.changed_ns == identity.ctime_ns
            )
    except (OSError, RuntimeError, GGUFError):
        return False
