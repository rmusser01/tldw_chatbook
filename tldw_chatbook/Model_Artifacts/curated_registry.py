"""Application-curated model descriptors and their download sources.

The registry structurally satisfies the acquisition catalog protocol without
loading the network-capable acquisition layer into worker processes.
"""

from __future__ import annotations

import platform
from collections.abc import Mapping
from typing import TYPE_CHECKING

from .service import ArtifactDescriptor, ArtifactRef

if TYPE_CHECKING:
    from .acquisition import ArtifactCatalog  # noqa: F401


#: A descriptor that names this value runs on any platform.
_ANY_PLATFORM = "unassigned"
_OS_ALIASES = (
    {"darwin", "macos"},
    {"windows", "win32"},
)
_MACHINE_ALIASES = (
    {"arm64", "aarch64"},
    {"x86-64", "x86_64", "amd64", "x64"},
)


def _platform_target() -> tuple[str, str]:
    """Return this host's ``(platform.system(), platform.machine())``."""
    return platform.system(), platform.machine()


def descriptor_supports_platform(
    descriptor: ArtifactDescriptor,
    *,
    system: str | None = None,
    machine: str | None = None,
) -> bool:
    """Return whether a curated model runs on a host (TASK-33621.110.1, G9).

    Descriptors spell platforms several ways (``darwin``/``macos``,
    ``x86-64``/``x86_64``); each host value is matched with its aliases, and
    ``unassigned`` means any platform.

    Args:
        descriptor: The curated descriptor.
        system: Host OS name as ``platform.system()`` reports it; defaults to
            this host.
        machine: Host architecture as ``platform.machine()`` reports it;
            defaults to this host.

    Returns:
        True when both the OS and the architecture are supported.
    """
    if system is None or machine is None:
        host_system, host_machine = _platform_target()
        system = host_system if system is None else system
        machine = host_machine if machine is None else machine
    system = system.casefold()
    machine = machine.casefold()
    systems = next((group for group in _OS_ALIASES if system in group), {system})
    machines = next(
        (group for group in _MACHINE_ALIASES if machine in group), {machine}
    )

    def admits(declared: tuple[str, ...], names: set[str]) -> bool:
        return _ANY_PLATFORM in declared or bool(names.intersection(declared))

    return admits(descriptor.supported_os, systems) and admits(
        descriptor.supported_architectures, machines
    )


class CuratedRegistry:
    """Ordered catalog of model descriptors curated by the application."""

    def __init__(self) -> None:
        self._descriptors: dict[ArtifactRef, ArtifactDescriptor] = {}
        self._sources: dict[ArtifactRef, dict[str, str]] = {}

    def register(
        self,
        descriptor: ArtifactDescriptor,
        *,
        sources: Mapping[str, str],
    ) -> None:
        """Register one curated model and its credential-free file sources.

        Args:
            descriptor: Immutable model descriptor.
            sources: Relative file paths mapped to download URLs.
        """
        self._descriptors[descriptor.reference] = descriptor
        self._sources[descriptor.reference] = dict(sources)

    def list(self) -> tuple[ArtifactDescriptor, ...]:
        """Return registered descriptors in registration order.

        Returns:
            The registered descriptors.
        """
        return tuple(self._descriptors.values())

    def descriptor(self, ref: ArtifactRef) -> ArtifactDescriptor:
        """Return the descriptor for an exact reference.

        Args:
            ref: Exact model reference.

        Returns:
            The registered descriptor.

        Raises:
            KeyError: If ``ref`` is not registered.
        """
        return self._descriptors[ref]

    def sources(self, ref: ArtifactRef) -> dict[str, str]:
        """Return a copy of the file-source map for an exact reference.

        Args:
            ref: Exact model reference.

        Returns:
            Relative file paths mapped to download URLs.

        Raises:
            KeyError: If ``ref`` is not registered.
        """
        return dict(self._sources[ref])


_REGISTRY: CuratedRegistry | None = None


def curated_registry() -> CuratedRegistry:
    """Return the shared registry with the built-in models registered once.

    Returns:
        The process-wide curated registry.
    """
    global _REGISTRY
    if _REGISTRY is None:
        registry = CuratedRegistry()
        from tldw_chatbook.Local_Ingestion.parakeet_v2_artifact import (
            PARAKEET_PRECISIONS,
            parakeet_descriptor,
            parakeet_reference,
            parakeet_source_map,
            parakeet_vad_descriptor,
            parakeet_vad_reference,
        )
        from tldw_chatbook.Local_Ingestion.stt_batch_routing import (
            PARAKEET_V2_MODEL,
            PARAKEET_V3_MODEL,
        )

        source_map = parakeet_source_map()
        for model in (PARAKEET_V2_MODEL, PARAKEET_V3_MODEL):
            for precision in PARAKEET_PRECISIONS:
                reference = parakeet_reference(model, precision)
                registry.register(
                    parakeet_descriptor(model, precision),
                    sources=source_map[reference],
                )
        vad_reference = parakeet_vad_reference()
        registry.register(
            parakeet_vad_descriptor(),
            sources=source_map[vad_reference],
        )
        from tldw_chatbook.TTS.audio_cpp_artifact_catalog import (
            audio_cpp_curated_entries,
        )

        for descriptor, sources in audio_cpp_curated_entries():
            registry.register(descriptor, sources=sources)
        from tldw_chatbook.TTS.omnivoice_artifact_catalog import (
            omnivoice_onnx_descriptor,
            omnivoice_onnx_reference,
            omnivoice_onnx_source_map,
        )

        registry.register(
            omnivoice_onnx_descriptor(),
            sources=omnivoice_onnx_source_map()[omnivoice_onnx_reference()],
        )
        # TASK-33621.110.1: pinned local speech models (parakeet-mlx).
        from tldw_chatbook.STT.speech_model_artifacts import speech_curated_entries

        for descriptor, sources in speech_curated_entries():
            registry.register(descriptor, sources=sources)
        _REGISTRY = registry
    return _REGISTRY
