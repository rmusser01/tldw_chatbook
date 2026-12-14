"""TASK-25704: render paths must not read unprobed ``DEPENDENCIES_AVAILABLE`` flags.

Every key in ``optional_deps.DEPENDENCIES_AVAILABLE`` starts ``False`` and,
under the default lazy mode, stays ``False`` until something runs that key's
checker -- which nothing does automatically. A reader that treats the pristine
``False`` as "not installed" therefore reports an installed feature as missing
(TASK-24704: the Console Inspect rail said "RAG: Unavailable" with the extras
installed).

Each test below pins the registry to that pristine all-``False`` state and
makes the import system report the packages as present (``find_spec`` only;
nothing is imported), then checks that the reader reports what is installed,
not what nobody probed.
"""

from __future__ import annotations

import importlib.util

import pytest

from tldw_chatbook.Library import ingest_capabilities
from tldw_chatbook.UI.Lab_Modules import lab_speech_status
from tldw_chatbook.Utils import widget_helpers
from tldw_chatbook.Utils.optional_deps import DEPENDENCIES_AVAILABLE

_REAL_FIND_SPEC = importlib.util.find_spec


@pytest.fixture
def pristine_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every registry key at its unprobed ``False`` default for this test."""
    for key in list(DEPENDENCIES_AVAILABLE):
        monkeypatch.setitem(DEPENDENCIES_AVAILABLE, key, False)


def _fake_find_spec(monkeypatch: pytest.MonkeyPatch, *, present, absent=()) -> None:
    """Report ``present`` as installed and ``absent`` as missing; defer the rest."""
    present = frozenset(present)
    absent = frozenset(absent)

    def find_spec(name, *args, **kwargs):
        if name in present:
            return object()
        if name in absent:
            return None
        return _REAL_FIND_SPEC(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


class _MountRecorder:
    """Stands in for the parent widget; keeps what the alert mounts."""

    def __init__(self) -> None:
        self.mounted: list[object] = []

    def mount(self, widget: object) -> None:
        self.mounted.append(widget)


def test_speech_snapshot_without_refresh_reports_installed_backends(
    monkeypatch: pytest.MonkeyPatch, pristine_registry: None
) -> None:
    """The default call shape used to return the raw, unprobed registry."""
    monkeypatch.setattr(lab_speech_status, "find_spec", lambda _name: object())
    monkeypatch.setattr(lab_speech_status, "_last_snapshot", None, raising=False)

    snapshot = lab_speech_status.speech_local_dependency_availability()

    assert snapshot.stt
    assert snapshot.kokoro
    assert snapshot.chatterbox
    assert snapshot.higgs
    assert snapshot.omnivoice


def test_speech_snapshot_without_refresh_reuses_the_last_probe(
    monkeypatch: pytest.MonkeyPatch, pristine_registry: None
) -> None:
    """``refresh=False`` is the cached form of the probe, not a registry read."""
    monkeypatch.setattr(lab_speech_status, "_last_snapshot", None, raising=False)
    monkeypatch.setattr(lab_speech_status, "find_spec", lambda _name: object())
    probed = lab_speech_status.speech_local_dependency_availability(refresh=True)

    monkeypatch.setattr(lab_speech_status, "find_spec", lambda _name: None)

    assert lab_speech_status.speech_local_dependency_availability() == probed
    assert not lab_speech_status.speech_local_dependency_availability(
        refresh=True
    ).kokoro


def test_speech_snapshot_without_refresh_tracks_kokoro_runtime_and_legacy_resets(
    monkeypatch: pytest.MonkeyPatch, pristine_registry: None
) -> None:
    """Flipping ``kokoro_use_onnx`` re-probes even with ``refresh=False`` and resists ``_last_snapshot``-only resets."""
    probes: list[str] = []

    def fake_find_spec(name: str) -> object | None:
        probes.append(name)
        return object() if name == "kokoro_onnx" else None

    monkeypatch.setattr(lab_speech_status, "_last_snapshot", None, raising=False)
    monkeypatch.setattr(lab_speech_status, "_last_snapshot_entry", None, raising=False)
    monkeypatch.setattr(lab_speech_status, "find_spec", fake_find_spec)

    onnx_snap = lab_speech_status.speech_local_dependency_availability(
        refresh=False, kokoro_use_onnx=True
    )
    assert onnx_snap.kokoro is True
    count_after_onnx = len(probes)

    # Same runtime reuses the cached snapshot without re-probing.
    assert (
        lab_speech_status.speech_local_dependency_availability(
            refresh=False, kokoro_use_onnx=True
        )
        is onnx_snap
    )
    assert len(probes) == count_after_onnx

    # Switching to PyTorch re-probes for "kokoro" instead of returning onnx_snap.
    torch_snap = lab_speech_status.speech_local_dependency_availability(
        refresh=False, kokoro_use_onnx=False
    )
    assert torch_snap.kokoro is False
    assert len(probes) > count_after_onnx

    # Simulate a legacy test that monkeypatched only _last_snapshot=None and
    # restored _last_snapshot back to onnx_snap while _last_snapshot_entry still
    # points to (False, torch_snap): identity mismatch must force a re-probe.
    lab_speech_status._last_snapshot = onnx_snap
    reprobed_torch = lab_speech_status.speech_local_dependency_availability(
        refresh=False, kokoro_use_onnx=False
    )
    assert reprobed_torch.kokoro is False
    assert reprobed_torch is not onnx_snap

    # Switching back to ONNX re-probes for "kokoro_onnx".
    back_to_onnx = lab_speech_status.speech_local_dependency_availability(
        refresh=False, kokoro_use_onnx=True
    )
    assert back_to_onnx.kokoro is True


def test_embeddings_alert_names_only_the_package_that_is_missing(
    monkeypatch: pytest.MonkeyPatch, pristine_registry: None
) -> None:
    _fake_find_spec(
        monkeypatch,
        present=("torch", "transformers", "numpy", "sentence_transformers"),
        absent=("chromadb",),
    )
    parent = _MountRecorder()

    widget_helpers.alert_embeddings_not_available(parent)

    (dialog,) = parent.mounted
    assert dialog.missing_deps == ["chromadb"]


def test_audio_alert_names_only_the_package_that_is_missing(
    monkeypatch: pytest.MonkeyPatch, pristine_registry: None
) -> None:
    _fake_find_spec(monkeypatch, present=("soundfile",), absent=("faster_whisper",))
    parent = _MountRecorder()

    widget_helpers.alert_audio_not_available(parent)

    (dialog,) = parent.mounted
    assert dialog.missing_deps == ["faster-whisper"]


@pytest.mark.parametrize(
    ("feature_key", "modules"),
    [
        # An umbrella that ingest_capabilities mirrors.
        ("pdf_processing", ("pymupdf",)),
        # An extra whose PyPI names map to import names.
        (
            "embeddings_rag",
            ("torch", "transformers", "sentence_transformers", "chromadb"),
        ),
        # A key that is itself an import name.
        ("yt_dlp", ("yt_dlp",)),
    ],
)
def test_check_feature_availability_probes_an_unprobed_flag(
    monkeypatch: pytest.MonkeyPatch,
    pristine_registry: None,
    feature_key: str,
    modules: tuple[str, ...],
) -> None:
    """The key classes its docstring says it resolves (umbrella flags only an
    optional_deps checker defines are a documented limit, not covered here)."""
    _fake_find_spec(monkeypatch, present=modules)
    ingest_capabilities.reset_installed_probe_cache()
    try:
        assert widget_helpers.check_feature_availability(feature_key) is True
    finally:
        ingest_capabilities.reset_installed_probe_cache()
