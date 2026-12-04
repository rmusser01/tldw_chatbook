"""`parakeet_source_available`: presence-only walk of `resolve()`'s source order.

TASK-45163. Console dictation asks this before choosing `parakeet-onnx` over
the shipped `faster-whisper` default, so it must agree with
`ParakeetSourceService.resolve()` on WHICH source counts, while doing none of
resolve()'s verification, migration or config writes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tldw_chatbook.Local_Ingestion.stt_batch_routing import (
    PARAKEET_V2_MODEL,
    PARAKEET_V3_MODEL,
)
from tldw_chatbook.STT.parakeet_sources import (
    ParakeetSourceKey,
    parakeet_source_available,
)

pytestmark = pytest.mark.unit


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
