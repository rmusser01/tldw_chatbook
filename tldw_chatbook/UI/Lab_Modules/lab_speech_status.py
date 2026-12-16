"""Local speech dependency status, as displayable copy.

Deliberately pure, mirroring :mod:`lab_server_status`: it accepts or probes a
dependency snapshot and returns strings, so the Speech mode's status chip is
testable without mounting ``STTSWindow`` -- which is a 5,900-line widget that
builds a TTS playground on compose.

The logic lived as four private methods on ``STTSWindow`` and was rendered
inside its sidebar. Speech's sidebar moved into the Lab frame's rail, so the
status had to move with it; extracting rather than reaching across let the
screen compose the chip *before* the deferred body exists, which is the whole
reason the body mount is deferred.
"""

from __future__ import annotations

from importlib.util import find_spec

from tldw_chatbook.UI.destination_recovery import optional_dependency_recovery_state
from tldw_chatbook.UI.Speech.speech_runtime_status import (
    SpeechLocalDependencyAvailability,
)

#: Stable selector the recovery state reports against, unchanged from when
#: this rendered inside the sidebar.
SPEECH_CAPABILITY_SELECTOR = "speech-capability-status"

#: The most recent probe result, reused by ``refresh=False`` calls.
_last_snapshot: SpeechLocalDependencyAvailability | None = None
_last_snapshot_entry: tuple[bool, SpeechLocalDependencyAvailability] | None = None

_LOCAL_CAPABILITIES = (
    ("Local transcription", "stt", "transcription_faster_whisper"),
    ("Local Kokoro", "kokoro", "local_tts"),
    ("Local Chatterbox", "chatterbox", "chatterbox"),
    ("Local Higgs", "higgs", "higgs_tts"),
    ("Local OmniVoice", "omnivoice", "omnivoice_tts"),
)


def speech_dependencies_available(
    dependencies: SpeechLocalDependencyAvailability | None = None,
) -> bool:
    """Report whether every independently presented local capability is ready.

    Returns:
        True only when all four local capabilities are present.
    """
    dependencies = dependencies or speech_local_dependency_availability(refresh=True)
    return all(
        getattr(dependencies, attribute)
        for _label, attribute, _extra in _LOCAL_CAPABILITIES
    )


def speech_local_dependency_availability(
    *,
    refresh: bool = False,
    kokoro_use_onnx: bool = True,
) -> SpeechLocalDependencyAvailability:
    """Return independent local dependency facts without provider inference.

    Args:
        refresh: Re-run the non-importing local module-presence probes. When
            False, reuse the last probe's snapshot (probing if none exists or
            if ``kokoro_use_onnx`` changed).
        kokoro_use_onnx: Which Kokoro runtime ``kokoro`` reports: ``kokoro_onnx``
            (the default), or the PyTorch ``kokoro`` package when ``False``.
            Callers that know the engine's ``[app_tts] KOKORO_USE_ONNX`` switch
            pass it; this module reads no config.

    Returns:
        A four-capability snapshot. External provider readiness is deliberately
        absent because local imports cannot prove it.
    """

    # TASK-25704: without ``refresh`` this used to return the raw
    # ``DEPENDENCIES_AVAILABLE`` flags, which start False and stay False until
    # a checker runs -- so installed backends read as missing. It now reuses
    # the last probe instead, probing once if there is none.
    global _last_snapshot, _last_snapshot_entry
    use_onnx = bool(kokoro_use_onnx)
    snapshot = _last_snapshot
    entry = _last_snapshot_entry
    if (
        not refresh
        and snapshot is not None
        and entry is not None
        and entry[0] is use_onnx
        and entry[1] is snapshot
    ):
        return snapshot
    snapshot = SpeechLocalDependencyAvailability(
        stt=any(
            _speech_dependency_installed(module_name)
            for module_name in (
                "nemo_toolkit",
                "faster_whisper",
                "lightning_whisper_mlx",
                "parakeet_mlx",
            )
        ),
        kokoro=_speech_dependency_installed(
            "kokoro_onnx" if use_onnx else "kokoro"
        ),
        chatterbox=_speech_dependency_installed("chatterbox"),
        higgs=_speech_dependency_installed("boson_multimodal"),
        omnivoice=_speech_dependency_installed("onnxruntime")
        and _speech_dependency_installed("tokenizers"),
    )
    _last_snapshot = snapshot
    _last_snapshot_entry = (use_onnx, snapshot)
    return snapshot


def _speech_dependency_installed(module_name: str) -> bool:
    """Check module presence without importing or initializing a runtime."""

    try:
        return find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def speech_dependency_recovery_state(
    dependencies: SpeechLocalDependencyAvailability | None = None,
):
    """Build the recovery state describing what is missing and how to fix it.

    Returns:
        The shared optional-dependency recovery state, naming only the
        dependency groups that are actually absent.
    """
    dependencies = dependencies or speech_local_dependency_availability(refresh=True)
    missing_capabilities = [
        (label, extra)
        for label, attribute, extra in _LOCAL_CAPABILITIES
        if not getattr(dependencies, attribute)
    ]
    missing_dependencies = [extra for _label, extra in missing_capabilities]
    extras = ",".join(missing_dependencies)

    return optional_dependency_recovery_state(
        unavailable_what=", ".join(label for label, _extra in missing_capabilities),
        missing_dependencies=tuple(missing_dependencies),
        install_target=f'pip install "tldw_chatbook[{extras}]"',
        stable_selector=SPEECH_CAPABILITY_SELECTOR,
        recovery_action="Settings > Speech",
    )


def speech_capability_text(
    dependencies: SpeechLocalDependencyAvailability | None = None,
) -> str:
    """Return the one-line capability status for the Speech status chip.

    Re-checks the dependency probes first, so a user who installs the extras
    and returns to the screen sees the change rather than a cached "missing".

    Returns:
        ``"Local speech: ready"``, or the recovery state's visible copy.
    """
    dependencies = dependencies or speech_local_dependency_availability(refresh=True)
    ready_count = sum(
        getattr(dependencies, attribute)
        for _label, attribute, _extra in _LOCAL_CAPABILITIES
    )
    return f"Remote TTS | Local {ready_count}/{len(_LOCAL_CAPABILITIES)}"


def _speech_capability_lines(
    dependencies: SpeechLocalDependencyAvailability | None = None,
) -> tuple[str, ...]:
    """Return one exact status and recovery extra per local capability."""

    dependencies = dependencies or speech_local_dependency_availability(refresh=True)
    lines = ["OpenAI-compatible speech: available when configured"]
    for label, attribute, extra in _LOCAL_CAPABILITIES:
        if getattr(dependencies, attribute):
            lines.append(f"{label}: ready")
        else:
            lines.append(f'{label}: missing - pip install "tldw_chatbook[{extra}]"')
    return tuple(lines)


def speech_capability_detail(
    dependencies: SpeechLocalDependencyAvailability | None = None,
) -> str:
    """Return independent remote and local capability facts for the inspector.

    The inspector keeps all exact install commands visible without crowding
    the rail's one-line summary or hiding recovery behind pointer interaction.

    Returns:
        One remote availability line followed by all four local capabilities.
    """
    return "\n".join(_speech_capability_lines(dependencies))


def speech_capability_tooltip(
    dependencies: SpeechLocalDependencyAvailability | None = None,
) -> str:
    """Return install guidance for the capability chip's tooltip.

    Returns:
        The same capability-specific guidance in a compact single line.
    """
    return " ".join(_speech_capability_lines(dependencies))
