"""Pinned managed speech-model artifacts and their managed-first resolution.

TASK-33621.110.1 (ADR-369). Console dictation's local providers used to fetch
their models through each library's own Hugging Face call: no pinned
revision, no byte progress, no artifact ownership. This module declares the
exact upstream files Chatbook manages for those providers, in the same
format-neutral descriptor shape every other managed model uses
(``Model_Artifacts.service.ArtifactDescriptor``), and resolves an installed
copy for a provider/model pair.

Only exact pins resolve. A model name with no pin, or a pin that is not
installed, resolves to ``None`` and its caller keeps the library's own
download (owner decision 2026-11-30: off-manifest names keep the legacy
download).

IMPORT BOUNDARY: worker-side STT code imports this module, so it imports only
the synchronous ``Model_Artifacts.service``/``store`` layer at module scope,
like ``Local_Ingestion.parakeet_v2_artifact``. It never imports the
network-capable acquisition layer, a model runtime, or app configuration at
module scope (``Tests/Model_Artifacts/test_credentials_and_boundaries.py``).
"""

from __future__ import annotations

import asyncio
import threading
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from tldw_chatbook.Model_Artifacts.leases import ArtifactLeaseError
from tldw_chatbook.Model_Artifacts.service import (
    ArtifactDescriptor,
    ArtifactError,
    ArtifactFile,
    ArtifactFormat,
    ArtifactRef,
    ArtifactRole,
    LeasedArtifactHandle,
    ModelArtifactService,
    ProvenanceClass,
)
from tldw_chatbook.Model_Artifacts.store import managed_model_artifact_root

PARAKEET_MLX_PROVIDER = "parakeet-mlx"
#: The library default ``transcription.parakeet_model`` falls back to.
PARAKEET_MLX_DEFAULT_MODEL = "mlx-community/parakeet-tdt-0.6b-v2"

_CC_BY_4_URL = "https://creativecommons.org/licenses/by/4.0/"


@dataclass(frozen=True)
class SpeechModelPin:
    """One exact upstream speech model Chatbook can manage.

    Attributes:
        provider: Local STT provider id that loads this model.
        model_id: The model name that provider is configured with.
        artifact_id: Managed-store identity (lowercase portable component).
        variant: Stored weight precision, the artifact reference variant.
        repository: Upstream Hugging Face repository.
        revision: Immutable 40-hex upstream commit.
        model_family: Display family.
        files: Every payload file with its exact size and SHA-256.
        license_id: SPDX-style licence id.
        license_url: Licence text URL.
        usage_notice: Attribution and provenance text shown with the model.
        runtime_name: Library that loads the files.
        runtime_version_constraint: Library versions the loader was checked on.
        supported_os: Operating systems the runtime exists for.
        supported_architectures: Machine architectures the runtime exists for.
    """

    provider: str
    model_id: str
    artifact_id: str
    variant: str
    repository: str
    revision: str
    model_family: str
    files: tuple[ArtifactFile, ...]
    license_id: str
    license_url: str
    usage_notice: str
    runtime_name: str
    runtime_version_constraint: str
    supported_os: tuple[str, ...]
    supported_architectures: tuple[str, ...]


def _parakeet_mlx_notice(base_model: str) -> str:
    return (
        f"MLX conversion by mlx-community of NVIDIA's {base_model} "
        f"(https://huggingface.co/{base_model}), licensed CC-BY-4.0. "
        "Pinned to one upstream commit and verified against recorded "
        "sizes and SHA-256 digests before install."
    )


# Read 2026-11-29 from the Hugging Face tree API at each pinned commit.
# model.safetensors is LFS-tracked, so its SHA-256 is the repository's own
# ``lfs.oid``. config.json is a plain git blob: it was downloaded at the
# pinned commit, its git blob SHA-1 matched the tree ``oid``, and its SHA-256
# was computed from those bytes. Both repositories store F32 weights.
_PINS: tuple[SpeechModelPin, ...] = (
    SpeechModelPin(
        provider=PARAKEET_MLX_PROVIDER,
        model_id=PARAKEET_MLX_DEFAULT_MODEL,
        artifact_id="parakeet-mlx-tdt-0.6b-v2",
        variant="f32",
        repository="mlx-community/parakeet-tdt-0.6b-v2",
        revision="8ae155301e23d820d82aa60d24817c900e69e487",
        model_family="parakeet-tdt",
        files=(
            ArtifactFile(
                "config.json",
                36176,
                "9bd323e60afe2615c983a5d9fc3a2c0470df2a03edf90c0f861bd59509d07264",
            ),
            ArtifactFile(
                "model.safetensors",
                2471559904,
                "b958c37a6baa6874a279108755c8f2818e27bf647d72d54800a234a421341dfe",
            ),
        ),
        license_id="CC-BY-4.0",
        license_url=_CC_BY_4_URL,
        usage_notice=_parakeet_mlx_notice("nvidia/parakeet-tdt-0.6b-v2"),
        runtime_name="parakeet-mlx",
        runtime_version_constraint="~=0.5.2",
        supported_os=("darwin",),
        supported_architectures=("arm64",),
    ),
    # The smallest parakeet-mlx model (459 MB), for live checks.
    SpeechModelPin(
        provider=PARAKEET_MLX_PROVIDER,
        model_id="mlx-community/parakeet-tdt_ctc-110m",
        artifact_id="parakeet-mlx-tdt-ctc-110m",
        variant="f32",
        repository="mlx-community/parakeet-tdt_ctc-110m",
        revision="d62547387c356a1ab6bb3d85d98b2103f655282e",
        model_family="parakeet-tdt-ctc",
        files=(
            ArtifactFile(
                "config.json",
                55801,
                "3e9a616ccc63fda490ca28b62ba5f480502a72a7812f0a46208f3c58785d3e27",
            ),
            ArtifactFile(
                "model.safetensors",
                458634828,
                "a2e0e3cdbc2e64ff166ef4be21566810a83dd7138903e0724c8c05e0dd4c26ee",
            ),
        ),
        license_id="CC-BY-4.0",
        license_url=_CC_BY_4_URL,
        usage_notice=_parakeet_mlx_notice("nvidia/parakeet-tdt_ctc-110m"),
        runtime_name="parakeet-mlx",
        runtime_version_constraint="~=0.5.2",
        supported_os=("darwin",),
        supported_architectures=("arm64",),
    ),
)


def speech_model_pins() -> tuple[SpeechModelPin, ...]:
    """Return every pinned managed speech model.

    Returns:
        The pins, read from the module table at call time.
    """

    return _PINS


def speech_model_pin(provider: str, model: str | None) -> SpeechModelPin | None:
    """Return the exact pin for a provider/model pair, if one exists.

    Args:
        provider: Local STT provider id.
        model: Model name the provider is configured with.

    Returns:
        The matching pin, or ``None`` for an off-manifest name.
    """

    for pin in _PINS:
        if pin.provider == provider and pin.model_id == model:
            return pin
    return None


def speech_model_reference(pin: SpeechModelPin) -> ArtifactRef:
    """Return the immutable managed-store reference for one pin.

    Args:
        pin: The pinned speech model.

    Returns:
        Its artifact id, upstream commit and weight variant.
    """

    return ArtifactRef(pin.artifact_id, pin.revision, pin.variant)


def _source_url(repository: str, revision: str, filename: str) -> str:
    return f"https://huggingface.co/{repository}/resolve/{revision}/{filename}"


def speech_model_descriptor(pin: SpeechModelPin) -> ArtifactDescriptor:
    """Build the validated managed descriptor for one pin.

    Provenance is ``(CHATBOOK_CURATED, LOCAL_INTEGRITY_RECORDED)``: the
    repository supplies a SHA-256 only for its LFS files, and config.json's
    digest was computed locally, so the artifact as a whole does not claim
    independent verification (ADR-025). Every file is still verified against
    its pinned size and digest before the install becomes usable.

    Args:
        pin: The pinned speech model.

    Returns:
        The immutable descriptor.
    """

    return ArtifactDescriptor(
        reference=speech_model_reference(pin),
        model_id=pin.model_id,
        role=ArtifactRole.ROOT,
        format=ArtifactFormat.MLX,
        consumer="stt",
        model_family=pin.model_family,
        upstream_repository=pin.repository,
        upstream_revision=pin.revision,
        source_url=_source_url(pin.repository, pin.revision, pin.files[0].path),
        precision=pin.variant,
        expected_installed_bytes=sum(item.size_bytes for item in pin.files),
        license_id=pin.license_id,
        license_url=pin.license_url,
        usage_notice=pin.usage_notice,
        runtime_name=pin.runtime_name,
        runtime_version_constraint=pin.runtime_version_constraint,
        supported_os=pin.supported_os,
        supported_architectures=pin.supported_architectures,
        provenance=(
            ProvenanceClass.CHATBOOK_CURATED,
            ProvenanceClass.LOCAL_INTEGRITY_RECORDED,
        ),
        files=pin.files,
    )


def speech_model_source_map() -> dict[ArtifactRef, dict[str, str]]:
    """Return credential-free per-file download URLs for every pin.

    Returns:
        ``{reference: {filename: url}}`` at each pin's exact commit.
    """

    return {
        speech_model_reference(pin): {
            item.path: _source_url(pin.repository, pin.revision, item.path)
            for item in pin.files
        }
        for pin in _PINS
    }


def speech_curated_entries() -> tuple[tuple[ArtifactDescriptor, dict[str, str]], ...]:
    """Return ``(descriptor, sources)`` for registration in the curated registry.

    Returns:
        One entry per pin, in declaration order.
    """

    sources = speech_model_source_map()
    return tuple(
        (speech_model_descriptor(pin), sources[speech_model_reference(pin)])
        for pin in _PINS
    )


class SpeechModelCatalog:
    """Acquisition catalog over the pinned speech models.

    Structurally satisfies ``Model_Artifacts.acquisition.ArtifactCatalog``
    without importing it (see the module docstring).
    """

    def descriptor(self, ref: ArtifactRef) -> ArtifactDescriptor:
        """Return the descriptor for an exact pinned reference.

        Args:
            ref: The artifact reference to look up.

        Returns:
            The pinned descriptor.

        Raises:
            KeyError: ``ref`` is not a pinned speech model.
        """

        for pin in _PINS:
            if speech_model_reference(pin) == ref:
                return speech_model_descriptor(pin)
        raise KeyError(ref)


def configured_speech_model(provider: str, model: str | None) -> str | None:
    """Return the model name a provider would load for ``model``.

    ``None`` means "the provider's configured default", which for
    parakeet-mlx is ``transcription.parakeet_model`` -- the same key and
    fallback the transcription backend reads.

    Args:
        provider: Local STT provider id.
        model: Explicit model name, or ``None``.

    Returns:
        The effective model name, or ``None`` when the provider has no
        configured default here.
    """

    if model:
        return model
    if provider != PARAKEET_MLX_PROVIDER:
        return None
    from tldw_chatbook.config import get_cli_setting

    return (
        get_cli_setting("transcription.parakeet_model", PARAKEET_MLX_DEFAULT_MODEL)
        or PARAKEET_MLX_DEFAULT_MODEL
    )


def _managed_service(service: ModelArtifactService | None) -> ModelArtifactService:
    return (
        service
        if service is not None
        else ModelArtifactService(managed_model_artifact_root())
    )


def active_managed_speech_dir(
    provider: str,
    model: str | None,
    *,
    service: ModelArtifactService | None = None,
) -> Path | None:
    """Return the ready, active managed directory for an exact pin, if any.

    Synchronous and local-only: it reads the managed inventory and never
    downloads. An unreadable store counts as "nothing managed yet", since
    every caller keeps the library download as its fallback.

    Args:
        provider: Local STT provider id.
        model: Model name the provider is configured with.
        service: Optional store to inspect (tests); defaults to the
            profile's managed store.

    Returns:
        The installed directory, or ``None``.
    """

    pin = speech_model_pin(provider, model)
    if pin is None:
        return None
    expected = speech_model_reference(pin)
    try:
        for item in _managed_service(service).list_installed():
            if (
                item.descriptor is not None
                and item.ready
                and item.active
                and item.descriptor.reference == expected
            ):
                return item.path
    except (ArtifactError, TypeError, ValueError, OSError):
        return None
    return None


def local_parakeet_mlx_dir(model: str) -> Path | None:
    """Return a complete local copy of a Parakeet MLX model, if there is one.

    Never downloads and never contacts the hub.

    Args:
        model: Repository name or local folder.

    Returns:
        The folder itself, its managed install, or its Hugging Face cache
        snapshot; ``None`` when no copy holds both the config and the weights.
    """

    model = (model or "").strip()
    if not model:
        return None
    files = ("config.json", "model.safetensors")
    if all((Path(model) / name).is_file() for name in files):
        return Path(model)
    managed = active_managed_speech_dir(PARAKEET_MLX_PROVIDER, model)
    if managed is not None:
        return managed
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = [try_to_load_from_cache(model, name) for name in files]
    except (ImportError, ValueError):
        # No hub library, or not a repository name (a folder without the files).
        return None
    if all(isinstance(path, str) for path in cached):
        parents = {Path(path).parent for path in cached}
        if len(parents) == 1:
            return next(iter(parents))
    return None


#: Shown when an installed pin's files cannot be leased right now. Once a pin
#: is installed its loads never fall back to a library download (2026-11-30).
MANAGED_SPEECH_MODEL_BUSY = (
    "The speech model is busy (being deleted or checked). Try again in a moment."
)


class ManagedSpeechModelBusy(RuntimeError):
    """An installed pinned speech model cannot be leased at the moment."""

    def __init__(self) -> None:
        super().__init__(MANAGED_SPEECH_MODEL_BUSY)


@dataclass
class ManagedSpeechModelLease:
    """A shared artifact lease over one installed speech model.

    Attributes:
        reference: The leased artifact.
        model_id: The pinned model name the files belong to.
        path: Its installed directory, valid while the lease is held.
    """

    reference: ArtifactRef
    model_id: str
    path: Path
    _leased: LeasedArtifactHandle | None
    _finalizer: weakref.finalize | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        # Safety net: a holder dropped without close() still releases the
        # lease and its store operation, which Backup's pause waits on.
        if self._leased is not None:
            self._finalizer = weakref.finalize(self, self._leased.close)

    def close(self) -> None:
        """Release the lease idempotently.

        The handle and its finalizer are dropped only after the release
        succeeds, so a failed release can be retried (or run at collection).
        """

        leased = self._leased
        if leased is None:
            return
        leased.close()
        self._leased = None
        if self._finalizer is not None:
            self._finalizer.detach()


#: Refusal reasons a resident holder can report (shown with the Backup refusal).
SPEECH_TRANSCRIPTION_RUNNING = (
    "A transcription is still running; run Backup after it finishes."
)
SPEECH_MODEL_LOADING = "A speech model is still loading; run Backup after it loads."
SPEECH_STREAM_OPEN = "A speech stream is still open; run Backup after it ends."


class SpeechModelHold:
    """One capture session's claim that a holder's resident model is in use.

    While any claim is held the holder reports its label as the reason Backup
    must wait, instead of dropping the model.
    """

    def __init__(
        self,
        holds: list[str],
        lock: Any,
        label: str,
        *,
        on_release: Callable[[], None] | None = None,
    ) -> None:
        self._holds: list[str] | None = holds
        self._lock, self._label, self._on_release = lock, label, on_release
        with lock:
            holds.append(label)

    def release(self) -> None:
        """Release the claim idempotently, then run ``on_release`` once."""

        with self._lock:
            if self._holds is None:
                return
            self._holds.remove(self._label)
            self._holds = None
            if self._on_release is not None:
                self._on_release()


class ResidentSpeechModelHolder(Protocol):
    """An owner that may keep a leased speech model resident."""

    def release_idle_managed_speech_model(self, timeout: float) -> str | None:
        """Drop an idle resident managed model and its lease.

        Returns:
            ``None`` once nothing managed is resident, or the reason the
            holder is busy (transcribing, capturing or loading), in which
            case nothing is dropped.
        """


class ResidentSpeechModels:
    """Backup/Restore participant for resident managed speech models.

    A resident model keeps its artifact lease (ADR-025), and a held lease keeps
    a store operation open that Backup's local pause waits on. On pause it
    drops only idle holders' models and leases, never one a holder is still
    transcribing or capturing with: those are waited for until the drain's
    deadline, and then the drain refuses with the holder's own reason
    (``refusal``, code ``speech_model_in_use``) instead of dropping the model.
    Loads refuse until resume; the next load after resume leases again.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._holders: weakref.WeakSet[ResidentSpeechModelHolder] = weakref.WeakSet()
        self._paused = False
        #: The busy holder's reason when the last drain refused.
        self.refusal: str | None = None

    def register(self, holder: ResidentSpeechModelHolder) -> None:
        """Track one holder weakly, so the registry never keeps it alive."""

        with self._lock:
            self._holders.add(holder)

    @property
    def paused(self) -> bool:
        """Whether Backup or Restore has closed admission."""

        return self._paused

    def _maintenance_close_admission(self) -> None:
        self._paused = True
        self.refusal = None

    async def _maintenance_drain(self, deadline: float) -> bool:
        from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

        while True:
            with self._lock:
                holders = tuple(self._holders)
            busy = None
            for holder in holders:
                timeout = min(0.25, max(0.0, deadline - time.monotonic()))
                reason = await asyncio.to_thread(
                    holder.release_idle_managed_speech_model, timeout
                )
                busy = busy or reason
            if busy is None:
                return True
            if time.monotonic() >= deadline:
                self.refusal = busy
                refusal = RecoveryRequired("speech_model_in_use")
                # Fixed app-owned copy naming the holder; str() stays the code.
                refusal.detail = busy
                raise refusal
            await asyncio.sleep(0.05)

    def _maintenance_resume(self) -> None:
        self._paused = False


resident_speech_models = ResidentSpeechModels()


def _raise_busy_if_paused_storage(error: RuntimeError) -> None:
    """Report a store read refused by Backup or Restore as a busy model.

    Inside Backup's storage pause the store refuses its reads with
    ``RecoveryRequired("storage_locally_paused")``. A holder no producer
    fences (a Meeting, a Dictation window) can load then; it must see the
    busy message, never that code and never a hub download.

    Raises:
        ManagedSpeechModelBusy: ``error`` is that refusal, or any recovery
            refusal while the speech participant is paused.
    """

    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

    if isinstance(error, RecoveryRequired) and (
        resident_speech_models.paused or error.args == ("storage_locally_paused",)
    ):
        raise ManagedSpeechModelBusy() from None


def lease_managed_speech_model(
    provider: str,
    model: str | None,
    *,
    service: ModelArtifactService | None = None,
) -> ManagedSpeechModelLease | None:
    """Lease an installed pinned speech model for as long as it is resident.

    The shared lease blocks deletion of the artifact until ``close()``
    (ADR-025: a resident model holds its artifact lease for its whole
    lifetime).

    Args:
        provider: Local STT provider id.
        model: Model name the provider is configured with.
        service: Optional store (tests); defaults to the profile's store.

    Returns:
        The held lease and its directory, or ``None`` when the model is
        off-manifest or not installed (the caller keeps the library download).

    Raises:
        ManagedSpeechModelBusy: The pin is installed but cannot be leased now
            (being deleted, checked, or paused for Backup or Restore). It
            never falls back to a library download.
    """

    pin = speech_model_pin(provider, model)
    if pin is None:
        return None
    try:
        core = _managed_service(service)
        installed = active_managed_speech_dir(provider, model, service=core)
    except (ArtifactError, TypeError, ValueError, OSError):
        return None
    except RuntimeError as error:
        _raise_busy_if_paused_storage(error)
        raise
    if installed is None:
        return None
    if resident_speech_models.paused:
        raise ManagedSpeechModelBusy()
    reference = speech_model_reference(pin)
    try:
        leased = core.acquire(reference)
    except (ArtifactError, ArtifactLeaseError, OSError):
        raise ManagedSpeechModelBusy() from None
    except RuntimeError as error:
        _raise_busy_if_paused_storage(error)
        raise
    try:
        handle = leased.handle
        path = dict(handle.paths).get(reference)
    except BaseException:
        leased.close()
        raise
    if handle.root != reference or path is None:
        leased.close()
        raise ManagedSpeechModelBusy()
    return ManagedSpeechModelLease(reference, pin.model_id, path, leased)


__all__ = [
    "PARAKEET_MLX_DEFAULT_MODEL",
    "PARAKEET_MLX_PROVIDER",
    "MANAGED_SPEECH_MODEL_BUSY",
    "ManagedSpeechModelBusy",
    "ManagedSpeechModelLease",
    "ResidentSpeechModels",
    "SPEECH_MODEL_LOADING",
    "SPEECH_STREAM_OPEN",
    "SPEECH_TRANSCRIPTION_RUNNING",
    "SpeechModelHold",
    "resident_speech_models",
    "SpeechModelCatalog",
    "SpeechModelPin",
    "active_managed_speech_dir",
    "configured_speech_model",
    "lease_managed_speech_model",
    "speech_curated_entries",
    "speech_model_descriptor",
    "speech_model_pin",
    "speech_model_pins",
    "speech_model_reference",
    "speech_model_source_map",
]
