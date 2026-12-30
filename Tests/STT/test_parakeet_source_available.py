"""`parakeet_source_available`: presence-only walk of `resolve()`'s source order.

TASK-45163. Console dictation asks this before choosing `parakeet-onnx` over
the shipped `faster-whisper` default, so it must agree with
`ParakeetSourceService.resolve()` on WHICH source counts, while doing none of
resolve()'s verification, migration or config writes.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tldw_chatbook.Local_Ingestion.stt_batch_routing import (
    PARAKEET_V2_MODEL,
    PARAKEET_V3_MODEL,
)
from tldw_chatbook.STT import parakeet_sources
from tldw_chatbook.STT.parakeet_external import (
    ExternalParakeetErrorCode,
    ExternalParakeetVerificationError,
    ExternalParakeetVerifier,
)
from tldw_chatbook.STT.parakeet_sources import ParakeetSourceKey

pytestmark = pytest.mark.unit


def parakeet_source_available(key, **kwargs) -> bool:
    """The real probe with the VAD present and any existing folder complete.

    These cases are about WHICH source counts; the file, VAD and bundle checks
    have their own tests below.
    """
    kwargs.setdefault("vad_ready", lambda: True)
    kwargs.setdefault("has_files", lambda folder, _key: folder.is_dir())
    kwargs.setdefault("installed_bundle", lambda: False)
    return parakeet_sources.parakeet_source_available(key, **kwargs)


class _Settings:
    """A `get_cli_setting`-shaped reader over a dict, recording every key read."""

    def __init__(self, values: dict[str, object]) -> None:
        self.values = values
        self.reads: list[tuple[str, str]] = []

    def __call__(self, section: str, key: str, default: object) -> object:
        self.reads.append((section, key))
        return self.values.get(f"{section}.{key}", default)


class _Managed:
    """An `active_managed_parakeet_dir`-shaped lookup over a set of roots."""

    def __init__(self, active: dict[tuple[str, str], Path] | None = None) -> None:
        self.active = active or {}
        self.calls: list[tuple[str, str]] = []

    def __call__(self, model: str, precision: str) -> Path | None:
        self.calls.append((model, precision))
        return self.active.get((model, precision))


def _record(key: ParakeetSourceKey, **fields: str) -> dict[str, dict[str, str]]:
    return {
        key.value: {
            "model_id": key.model_id,
            "precision": key.precision,
            **fields,
        }
    }


def test_nothing_installed_is_not_available() -> None:
    managed = _Managed()

    assert not parakeet_source_available(
        ParakeetSourceKey.V2_INT8,
        read_setting=_Settings({}),
        active_managed=managed,
    )
    assert managed.calls == [(PARAKEET_V2_MODEL, "int8")]


def test_an_active_managed_install_is_available(tmp_path: Path) -> None:
    managed = _Managed({(PARAKEET_V2_MODEL, "int8"): tmp_path})

    assert parakeet_source_available(
        ParakeetSourceKey.V2_INT8,
        read_setting=_Settings({}),
        active_managed=managed,
    )


def test_a_managed_install_of_another_precision_does_not_count(tmp_path: Path) -> None:
    managed = _Managed({(PARAKEET_V2_MODEL, "f32"): tmp_path})

    assert not parakeet_source_available(
        ParakeetSourceKey.V2_INT8,
        read_setting=_Settings({}),
        active_managed=managed,
    )


def test_a_saved_external_folder_that_exists_is_available(tmp_path: Path) -> None:
    key = ParakeetSourceKey.V2_INT8
    settings = _Settings(
        {
            "transcription.parakeet_external_sources": _record(
                key, directory=str(tmp_path), preferred_source="external"
            )
        }
    )
    managed = _Managed()

    assert parakeet_source_available(key, read_setting=settings, active_managed=managed)
    # resolve() never consults the managed store for an external preference.
    assert managed.calls == []


def test_a_saved_external_folder_that_is_gone_is_not_available(tmp_path: Path) -> None:
    key = ParakeetSourceKey.V2_INT8
    gone = tmp_path / "moved-away"
    settings = _Settings(
        {
            "transcription.parakeet_external_sources": _record(
                key, directory=str(gone), preferred_source="external"
            )
        }
    )
    # An active managed root must not rescue it: resolve() does not fall back
    # from an explicit external preference either.
    managed = _Managed({(PARAKEET_V2_MODEL, "int8"): tmp_path})

    assert not parakeet_source_available(
        key, read_setting=settings, active_managed=managed
    )


def test_a_managed_preference_needs_the_active_managed_root(tmp_path: Path) -> None:
    key = ParakeetSourceKey.V2_INT8
    settings = _Settings(
        {
            "transcription.parakeet_external_sources": _record(
                key, directory=str(tmp_path), preferred_source="managed"
            ),
            # A legacy folder must not count while a preference exists.
            "transcription.parakeet_onnx_model_dir": str(tmp_path),
        }
    )

    assert not parakeet_source_available(
        key, read_setting=settings, active_managed=_Managed()
    )
    assert parakeet_source_available(
        key,
        read_setting=settings,
        active_managed=_Managed({(PARAKEET_V2_MODEL, "int8"): tmp_path}),
    )


def test_the_legacy_folder_counts_only_for_v2_int8(tmp_path: Path) -> None:
    settings = _Settings({"transcription.parakeet_onnx_model_dir": str(tmp_path)})

    assert parakeet_source_available(
        ParakeetSourceKey.V2_INT8, read_setting=settings, active_managed=_Managed()
    )
    assert not parakeet_source_available(
        ParakeetSourceKey.V2_F32, read_setting=settings, active_managed=_Managed()
    )
    assert not parakeet_source_available(
        ParakeetSourceKey.V3_INT8, read_setting=settings, active_managed=_Managed()
    )


@pytest.mark.parametrize("legacy", ["", "   ", None, 7])
def test_a_blank_or_malformed_legacy_setting_is_not_available(legacy: object) -> None:
    settings = _Settings({"transcription.parakeet_onnx_model_dir": legacy})

    assert not parakeet_source_available(
        ParakeetSourceKey.V2_INT8, read_setting=settings, active_managed=_Managed()
    )


def test_a_legacy_folder_that_is_gone_is_not_available(tmp_path: Path) -> None:
    settings = _Settings(
        {"transcription.parakeet_onnx_model_dir": str(tmp_path / "gone")}
    )

    assert not parakeet_source_available(
        ParakeetSourceKey.V2_INT8, read_setting=settings, active_managed=_Managed()
    )


def test_a_v3_preference_is_looked_up_under_its_own_key(tmp_path: Path) -> None:
    key = ParakeetSourceKey.V3_INT8
    settings = _Settings(
        {
            "transcription.parakeet_external_sources": _record(
                key, directory=str(tmp_path), preferred_source="external"
            )
        }
    )

    assert parakeet_source_available(
        key, read_setting=settings, active_managed=_Managed()
    )
    assert not parakeet_source_available(
        ParakeetSourceKey.V2_INT8, read_setting=settings, active_managed=_Managed()
    )
    assert key.model_id == PARAKEET_V3_MODEL


def test_it_only_reads_the_two_source_settings(tmp_path: Path) -> None:
    """Write-free: the only config traffic is reading resolve()'s two keys."""

    settings = _Settings({"transcription.parakeet_onnx_model_dir": str(tmp_path)})

    parakeet_source_available(
        ParakeetSourceKey.V2_INT8, read_setting=settings, active_managed=_Managed()
    )

    assert set(settings.reads) == {
        ("transcription", "parakeet_external_sources"),
        ("transcription", "parakeet_onnx_model_dir"),
    }


def test_a_non_key_is_rejected() -> None:
    with pytest.raises(TypeError):
        parakeet_source_available(
            "v2_int8",  # type: ignore[arg-type]
            read_setting=_Settings({}),
            active_managed=_Managed(),
        )


# --- a source that could not load must not count -----------------------------


def _external(folder: Path) -> _Settings:
    return _Settings(
        {
            "transcription.parakeet_external_sources": _record(
                ParakeetSourceKey.V2_INT8,
                directory=str(folder),
                preferred_source="external",
            )
        }
    )


def _legacy(folder: Path) -> _Settings:
    return _Settings({"transcription.parakeet_onnx_model_dir": str(folder)})


def _write_declared_files(folder: Path, key: ParakeetSourceKey) -> list[Path]:
    """Sparse files with the published names and sizes (nothing reads them)."""
    paths = []
    for declared in parakeet_sources.parakeet_descriptor(
        key.model_id, key.precision
    ).files:
        path = folder / declared.path
        with path.open("wb") as handle:
            handle.truncate(declared.size_bytes)
        paths.append(path)
    return paths


@pytest.mark.parametrize("settings", [_external, _legacy])
def test_a_folder_counts_only_with_every_file_at_its_size(tmp_path, settings) -> None:
    def available() -> bool:
        return parakeet_source_available(
            ParakeetSourceKey.V2_INT8,
            read_setting=settings(tmp_path),
            active_managed=_Managed(),
            has_files=parakeet_sources._has_declared_files,
        )

    assert not available()
    paths = _write_declared_files(tmp_path, ParakeetSourceKey.V2_INT8)
    assert available()
    with paths[0].open("ab") as handle:
        handle.write(b"x")
    assert not available()
    paths[0].unlink()
    assert not available()


@pytest.mark.parametrize("route", ["direct", "link", "dotdot"])
def test_a_folder_counts_only_by_a_path_the_loader_accepts(tmp_path, route) -> None:
    """The verifier refuses a folder reached through a link, a junction or ``..``."""
    real = tmp_path / "real"
    (tmp_path / "other").mkdir()
    real.mkdir()
    _write_declared_files(real, ParakeetSourceKey.V2_INT8)
    folder = {
        "direct": real,
        "link": tmp_path / "link",
        "dotdot": tmp_path / "other" / ".." / "real",
    }[route]
    if route == "link":
        if sys.platform == "win32":  # a junction needs no special rights
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(folder), str(real)],
                check=True,
                capture_output=True,
            )
        else:
            folder.symlink_to(real, target_is_directory=True)

    available = parakeet_source_available(
        ParakeetSourceKey.V2_INT8,
        read_setting=_external(folder),
        active_managed=_Managed(),
        has_files=parakeet_sources._has_declared_files,
    )

    # The loader's own answer: past the path rules it stops at the (sparse) digest.
    verifier = ExternalParakeetVerifier()
    try:
        with pytest.raises(ExternalParakeetVerificationError) as refusal:
            verifier.verify(
                parakeet_sources.parakeet_descriptor(PARAKEET_V2_MODEL, "int8"),
                folder,
            )
    finally:
        verifier.close()
    loader_accepts = refusal.value.code is ExternalParakeetErrorCode.CORRUPT
    assert available is loader_accepts is (route == "direct")


def test_every_managed_or_folder_source_needs_the_vad(tmp_path) -> None:
    managed = _Managed({(PARAKEET_V2_MODEL, "int8"): tmp_path})
    for settings, store in (
        (_external(tmp_path), _Managed()),
        (_legacy(tmp_path), _Managed()),
        (_Settings({}), managed),
    ):
        assert not parakeet_source_available(
            ParakeetSourceKey.V2_INT8,
            read_setting=settings,
            active_managed=store,
            vad_ready=lambda: False,
        )


@pytest.mark.parametrize("ready", [False, True])
def test_the_vad_is_checked_unless_a_caller_says_otherwise(
    tmp_path, monkeypatch, ready
) -> None:
    """Console dictation passes no check of its own."""
    monkeypatch.setattr(parakeet_sources, "_managed_vad_ready", lambda: ready)
    available = parakeet_source_available(
        ParakeetSourceKey.V2_INT8,
        read_setting=_external(tmp_path),
        active_managed=_Managed(),
        vad_ready=None,
    )
    assert available is ready


def test_the_real_vad_check_reads_an_empty_store_as_missing(tmp_path) -> None:
    from tldw_chatbook.Model_Artifacts.service import ModelArtifactService

    assert not parakeet_sources._managed_vad_ready(ModelArtifactService(tmp_path))


def test_the_first_installers_bundle_counts_without_a_vad(tmp_path, monkeypatch) -> None:
    """resolve()'s last source: installed before the managed store existed."""
    from tldw_chatbook.Local_Ingestion import parakeet_v2_installer as installer
    from tldw_chatbook.STT import parakeet_dispatch

    def available(settings: _Settings, key=ParakeetSourceKey.V2_INT8) -> bool:
        return parakeet_source_available(
            key,
            read_setting=settings,
            active_managed=_Managed(),
            vad_ready=lambda: False,
            installed_bundle=None,
        )

    monkeypatch.setattr(parakeet_sources, "parakeet_v2_install_dir", lambda: tmp_path)
    assert not available(_Settings({}))
    _write_declared_files(tmp_path, ParakeetSourceKey.V2_INT8)
    assert not available(_Settings({})), "no receipt: not the installer's bundle"
    (tmp_path / installer.VERIFICATION_RECEIPT).write_text(
        '{"repository": "%s", "revision": "%s"}'
        % (installer.PARAKEET_V2_REPOSITORY, installer.PARAKEET_V2_REVISION),
        encoding="utf-8",
    )
    assert available(_Settings({}))
    assert not available(_Settings({}), ParakeetSourceKey.V2_F32)
    # resolve() fails on a bad configured folder; it never reaches the bundle.
    assert not available(_legacy(tmp_path / "gone"))

    # The loader finds the same bundle (its digest check stubbed: sparse files).
    monkeypatch.setattr(parakeet_dispatch, "parakeet_v2_install_dir", lambda: tmp_path)
    monkeypatch.setattr(
        parakeet_dispatch, "verify_parakeet_v2_bundle", installer.parakeet_v2_bundle_present
    )
    monkeypatch.setattr(parakeet_dispatch, "active_managed_parakeet_dir", lambda *a, **k: None)
    dispatch = parakeet_sources.ParakeetSourceService(
        read_setting=_Settings({}), active_managed=_Managed()
    ).resolve(ParakeetSourceKey.V2_INT8)
    assert dispatch.option_updates["transcription_model_dir"] == str(tmp_path)
    assert not installer.verify_parakeet_v2_bundle(tmp_path), "digests still checked"
