"""TASK-33621.110.1: pinned managed parakeet-mlx speech-model manifests.

Covers ``tldw_chatbook.STT.speech_model_artifacts``: the exact pins (checked
against values read from the Hugging Face tree API for the pinned commits,
recorded here independently of the module), their curated registration and
Apple-Silicon-only platform filter, and an end-to-end managed install served
by the loopback fixture server and then found by
``active_managed_speech_dir``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from urllib.parse import urlparse

import pytest

from tldw_chatbook.Model_Artifacts import curated_registry as registry_module
from tldw_chatbook.Model_Artifacts.service import (
    ArtifactDescriptor,
    ArtifactFile,
    ArtifactFormat,
    ArtifactRole,
    ModelArtifactService,
    ProvenanceClass,
)
from tldw_chatbook.STT import speech_model_artifacts as speech

from Tests.Model_Artifacts.fixture_http import FixtureArtifactServer

# Only the two install tests open sockets, and only to the in-process
# loopback fixture server: they carry `loopback_network`, everything else here
# keeps the full egress guard.
_LOOPBACK_ONLY = pytest.mark.loopback_network

_DEFAULT_MODEL = "mlx-community/parakeet-tdt-0.6b-v2"
_SMALL_MODEL = "mlx-community/parakeet-tdt_ctc-110m"

# Read 2026-11-29 from https://huggingface.co/api/models/<repo>/tree/<commit>.
# model.safetensors is LFS-tracked: its SHA-256 is the tree's ``lfs.oid``.
# config.json is a plain git blob: it was downloaded at the pinned commit into
# a scratch directory, its git blob SHA-1 matched the tree's ``oid``, and the
# SHA-256 below was computed from those verified bytes.
_EXPECTED_PINS = {
    _DEFAULT_MODEL: (
        "8ae155301e23d820d82aa60d24817c900e69e487",
        {
            "config.json": (
                36176,
                "9bd323e60afe2615c983a5d9fc3a2c0470df2a03edf90c0f861bd59509d07264",
            ),
            "model.safetensors": (
                2471559904,
                "b958c37a6baa6874a279108755c8f2818e27bf647d72d54800a234a421341dfe",
            ),
        },
    ),
    _SMALL_MODEL: (
        "d62547387c356a1ab6bb3d85d98b2103f655282e",
        {
            "config.json": (
                55801,
                "3e9a616ccc63fda490ca28b62ba5f480502a72a7812f0a46208f3c58785d3e27",
            ),
            "model.safetensors": (
                458634828,
                "a2e0e3cdbc2e64ff166ef4be21566810a83dd7138903e0724c8c05e0dd4c26ee",
            ),
        },
    ),
}


def _parakeet_mlx_pins() -> dict[str, speech.SpeechModelPin]:
    return {
        pin.model_id: pin
        for pin in speech.speech_model_pins()
        if pin.provider == speech.PARAKEET_MLX_PROVIDER
    }


def test_parakeet_mlx_pins_match_the_upstream_tree_exactly() -> None:
    pins = _parakeet_mlx_pins()

    assert set(pins) == set(_EXPECTED_PINS)
    for model, (revision, files) in _EXPECTED_PINS.items():
        descriptor = speech.speech_model_descriptor(pins[model])
        assert re.fullmatch(r"[0-9a-f]{40}", descriptor.upstream_revision)
        assert descriptor.upstream_revision == revision
        assert descriptor.reference.revision == revision
        assert descriptor.upstream_repository == model
        assert descriptor.model_id == model
        assert {
            item.path: (item.size_bytes, item.sha256) for item in descriptor.files
        } == files
        assert descriptor.expected_installed_bytes == sum(
            size for size, _digest in files.values()
        )
        assert descriptor.role is ArtifactRole.ROOT
        assert descriptor.format is ArtifactFormat.MLX
        assert descriptor.consumer == "stt"
        assert descriptor.runtime_name == "parakeet-mlx"
        assert descriptor.dependencies == ()


def test_parakeet_mlx_pins_record_licence_platform_and_provenance() -> None:
    for pin in _parakeet_mlx_pins().values():
        descriptor = speech.speech_model_descriptor(pin)
        assert descriptor.license_id == "CC-BY-4.0"
        assert descriptor.license_url == "https://creativecommons.org/licenses/by/4.0/"
        # CC-BY-4.0 attribution: the notice names the original NVIDIA model.
        assert "CC-BY-4.0" in descriptor.usage_notice
        assert "nvidia/" in descriptor.usage_notice
        assert descriptor.supported_os == ("darwin",)
        assert descriptor.supported_architectures == ("arm64",)
        # config.json's digest was computed locally (git blob), so the
        # artifact as a whole may not claim repository-supplied integrity.
        assert descriptor.provenance == (
            ProvenanceClass.CHATBOOK_CURATED,
            ProvenanceClass.LOCAL_INTEGRITY_RECORDED,
        )


def test_parakeet_mlx_sources_are_pinned_resolve_urls_for_every_file() -> None:
    sources = speech.speech_model_source_map()
    for model, (revision, files) in _EXPECTED_PINS.items():
        descriptor = speech.speech_model_descriptor(_parakeet_mlx_pins()[model])
        assert sources[descriptor.reference] == {
            name: f"https://huggingface.co/{model}/resolve/{revision}/{name}"
            for name in files
        }
        assert descriptor.source_url in sources[descriptor.reference].values()


def test_parakeet_mlx_descriptors_survive_the_installed_manifest_round_trip() -> None:
    # An installed artifact's manifest stores the descriptor; the MLX format
    # must parse back or the managed install would be unreadable.
    for pin in _parakeet_mlx_pins().values():
        descriptor = speech.speech_model_descriptor(pin)
        assert ArtifactDescriptor.from_dict(descriptor.to_dict()) == descriptor
        assert speech.SpeechModelCatalog().descriptor(descriptor.reference) == (
            descriptor
        )


def test_manifest_module_loads_no_model_runtime_or_network_layer() -> None:
    """Importing the pins must not load a model runtime or the downloader."""

    script = textwrap.dedent(
        """
        import json, sys
        import tldw_chatbook
        before = set(sys.modules)
        import tldw_chatbook.STT.speech_model_artifacts
        print(json.dumps(sorted(set(sys.modules) - before)))
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr
    added = set(json.loads(completed.stdout.strip().splitlines()[-1]))

    assert "tldw_chatbook.STT.speech_model_artifacts" in added
    forbidden = (
        "mlx",
        "parakeet_mlx",
        "huggingface_hub",
        "httpx",
        "tldw_chatbook.Model_Artifacts.acquisition",
        "tldw_chatbook.Model_Artifacts.fetch",
        "tldw_chatbook.Local_Ingestion.transcription_service",
    )
    leaked = {
        name
        for name in forbidden
        for module in added
        if module == name or module.startswith(f"{name}.")
    }
    assert leaked == set()


def test_off_manifest_names_have_no_pin_and_no_managed_directory(
    tmp_path: Path,
) -> None:
    core = ModelArtifactService(tmp_path / "managed")

    assert speech.speech_model_pin("parakeet-mlx", "someone/other-parakeet") is None
    assert speech.speech_model_pin("faster-whisper", _DEFAULT_MODEL) is None
    assert (
        speech.active_managed_speech_dir(
            "parakeet-mlx", "someone/other-parakeet", service=core
        )
        is None
    )
    # A pinned name that is simply not installed yet.
    assert (
        speech.active_managed_speech_dir("parakeet-mlx", _DEFAULT_MODEL, service=core)
        is None
    )


def test_curated_registry_offers_every_speech_pin_with_its_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(registry_module, "_REGISTRY", None)
    registry = registry_module.curated_registry()

    for pin in _parakeet_mlx_pins().values():
        descriptor = speech.speech_model_descriptor(pin)
        assert registry.descriptor(descriptor.reference) == descriptor
        assert (
            registry.sources(descriptor.reference)
            == (speech.speech_model_source_map()[descriptor.reference])
        )


@pytest.mark.parametrize(
    ("system", "machine", "shown"),
    [
        ("Darwin", "arm64", True),
        ("Darwin", "x86_64", False),
        ("Linux", "x86_64", False),
        ("Linux", "aarch64", False),
        ("Windows", "AMD64", False),
    ],
)
def test_parakeet_mlx_entries_are_offered_only_on_apple_silicon(
    system: str, machine: str, shown: bool
) -> None:
    for pin in _parakeet_mlx_pins().values():
        descriptor = speech.speech_model_descriptor(pin)
        assert (
            registry_module.descriptor_supports_platform(
                descriptor, system=system, machine=machine
            )
            is shown
        )


@pytest.mark.parametrize(
    ("supported_os", "supported_architectures", "system", "machine"),
    [
        # Existing curated entries keep appearing where they did before.
        (("linux", "darwin", "windows"), ("x86-64", "arm64"), "Linux", "x86_64"),
        (("linux", "darwin", "windows"), ("x86-64", "arm64"), "Windows", "AMD64"),
        (("linux", "darwin", "windows"), ("x86-64", "arm64"), "Darwin", "arm64"),
        (("linux", "macos", "windows"), ("x86-64", "arm64"), "Darwin", "arm64"),
        (("unassigned",), ("unassigned",), "Linux", "aarch64"),
        (("unassigned",), ("unassigned",), "Darwin", "arm64"),
    ],
)
def test_platform_filter_keeps_entries_that_already_appear(
    supported_os: tuple[str, ...],
    supported_architectures: tuple[str, ...],
    system: str,
    machine: str,
) -> None:
    descriptor = dataclasses.replace(
        speech.speech_model_descriptor(_parakeet_mlx_pins()[_SMALL_MODEL]),
        supported_os=supported_os,
        supported_architectures=supported_architectures,
    )

    assert registry_module.descriptor_supports_platform(
        descriptor, system=system, machine=machine
    )


def _tiny_pin(
    monkeypatch: pytest.MonkeyPatch, model: str, payloads: dict[str, bytes]
) -> speech.SpeechModelPin:
    """Swap one pin's files for tiny payloads under the real file names."""

    pins = list(speech._PINS)
    index = next(i for i, pin in enumerate(pins) if pin.model_id == model)
    pins[index] = dataclasses.replace(
        pins[index],
        files=tuple(
            ArtifactFile(name, len(body), hashlib.sha256(body).hexdigest())
            for name, body in payloads.items()
        ),
    )
    monkeypatch.setattr(speech, "_PINS", tuple(pins))
    return pins[index]


def _trusted(srv: FixtureArtifactServer) -> frozenset[str]:
    return frozenset({urlparse(srv.url("/")).hostname})


@_LOOPBACK_ONLY
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_fixture_install_is_found_by_the_managed_speech_resolver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Install through the real acquisition service, then resolve it.

    Keeps the bootstrap profile for the same reason as the Parakeet v2
    localhost install test: preflight's egress policy reads the guarded
    config loader, and this test fakes neither.
    """

    from tldw_chatbook.Model_Artifacts.acquisition import ArtifactAcquisitionService

    payloads = {
        "config.json": b'{"target": "tiny"}',
        "model.safetensors": b"tiny-safetensors-bytes",
    }
    pin = _tiny_pin(monkeypatch, _DEFAULT_MODEL, payloads)
    reference = speech.speech_model_reference(pin)

    with FixtureArtifactServer() as srv:
        monkeypatch.setattr(
            speech,
            "_source_url",
            lambda repository, revision, filename: srv.url(f"/{filename}"),
        )
        for name, body in payloads.items():
            srv.serve(f"/{name}", body, etag=f'"{name}"', support_range=True)
        core = ModelArtifactService(tmp_path / "managed")
        assert (
            speech.active_managed_speech_dir(
                "parakeet-mlx", _DEFAULT_MODEL, service=core
            )
            is None
        )
        acquisition = ArtifactAcquisitionService(
            core,
            free_bytes_probe=lambda _path: 10**12,
            trusted_origins=_trusted(srv),
        )
        report = await acquisition.preflight(
            reference,
            speech.SpeechModelCatalog(),
            sources=speech.speech_model_source_map(),
        )
        assert report.gating_errors == ()
        assert report.download_bytes == sum(len(body) for body in payloads.values())
        await acquisition.provision(
            reference,
            report.grant(),
            speech.SpeechModelCatalog(),
            sources=speech.speech_model_source_map(),
        )
        served = {path for path, hits in srv.requests.items() if hits}

    assert served == {f"/{name}" for name in payloads}
    found = speech.active_managed_speech_dir(
        "parakeet-mlx", _DEFAULT_MODEL, service=core
    )
    assert found == core.artifact_path(reference)
    for name, body in payloads.items():
        assert (found / name).read_bytes() == body
    # Only the exact pin resolves: the other pinned model is still absent.
    assert (
        speech.active_managed_speech_dir("parakeet-mlx", _SMALL_MODEL, service=core)
        is None
    )


@_LOOPBACK_ONLY
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_a_tampered_pin_file_is_refused_and_never_resolves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One flipped byte in the served weights: no install, nothing resolves."""

    from tldw_chatbook.Model_Artifacts.acquisition import ArtifactAcquisitionService
    from tldw_chatbook.Model_Artifacts.service import ArtifactError

    payloads = {
        "config.json": b'{"target": "tiny"}',
        "model.safetensors": b"tiny-safetensors-bytes",
    }
    pin = _tiny_pin(monkeypatch, _DEFAULT_MODEL, payloads)
    reference = speech.speech_model_reference(pin)
    tampered = bytearray(payloads["model.safetensors"])
    tampered[0] ^= 0x01

    with FixtureArtifactServer() as srv:
        monkeypatch.setattr(
            speech,
            "_source_url",
            lambda repository, revision, filename: srv.url(f"/{filename}"),
        )
        srv.serve("/config.json", payloads["config.json"], etag='"c"')
        srv.serve("/model.safetensors", bytes(tampered), etag='"m"')
        core = ModelArtifactService(tmp_path / "managed")
        acquisition = ArtifactAcquisitionService(
            core,
            free_bytes_probe=lambda _path: 10**12,
            trusted_origins=_trusted(srv),
        )
        report = await acquisition.preflight(
            reference,
            speech.SpeechModelCatalog(),
            sources=speech.speech_model_source_map(),
        )
        with pytest.raises(ArtifactError):
            await acquisition.provision(
                reference,
                report.grant(),
                speech.SpeechModelCatalog(),
                sources=speech.speech_model_source_map(),
            )

    assert (
        speech.active_managed_speech_dir("parakeet-mlx", _DEFAULT_MODEL, service=core)
        is None
    )
    assert not core.artifact_path(reference).exists()


def test_tests_without_the_fixture_server_keep_the_full_egress_guard(
    request: pytest.FixtureRequest,
) -> None:
    """No module-wide network opt-out: a stray hub request stays blocked."""

    assert request.node.get_closest_marker("allow_network") is None
    assert request.node.get_closest_marker("loopback_network") is None
