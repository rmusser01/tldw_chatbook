"""Fit controls through the ordinary Lab route and the pinned native launch."""

from __future__ import annotations

import asyncio
import hashlib
import os
import platform
import shutil
import socket
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest
from textual.widgets import Button, DataTable, Input, Select, Static

from Tests.LLM_Management.test_snapshot_live import configure_live_profile
from Tests.Model_Artifacts.gguf_test_helpers import make_gguf
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_llm_gguf_source_modes import _deterministic_models_mount
from Tests.app_module_patches import set_app_global
from tldw_chatbook.Constants import TAB_LLM
from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
    llm_management_events,
    server_lifecycle,
)
from tldw_chatbook.LLM_Management import llamacpp_runtime_install
from tldw_chatbook.LLM_Management.llamacpp_fit import FitCapability, REVIEWED_FIT_BUILD
from tldw_chatbook.LLM_Management.llamacpp_launch_preview import (
    LlamaCppLaunchValidationError,
    RuntimeLaunchDraft,
)
from tldw_chatbook.LLM_Management.llamacpp_runtime_bundle import load_release_pins
from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import ProbeEvidence
from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
    RuntimeRef,
    RuntimeRepository,
    RuntimeView,
)
from tldw_chatbook.Model_Artifacts import ModelArtifactService
from tldw_chatbook.Model_Artifacts.machine_memory import (
    GIB,
    AcceleratorMemoryObservation,
    AcceleratorSource,
    AcceleratorState,
    MachineMemorySnapshot,
    MemoryKind,
    ProbeReason,
    SystemMemoryState,
)
from tldw_chatbook.UI import LLM_Management_Window as lab
from tldw_chatbook.UI.LLM_Management import llamacpp_setup_view
from tldw_chatbook.UI.LLM_Management.llamacpp_fit_controls import _memory_text
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

pytestmark = pytest.mark.bootstrap_profile
_MODEL_SHA = "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d"


def _release():
    return next(
        pin for pin in load_release_pins() if pin.pin_id == "b13144-macos-arm64-cpu"
    )


async def _until(predicate, expected: str, *, seconds: int = 30):
    try:
        async with asyncio.timeout(seconds):
            while not (result := predicate()):  # noqa: ASYNC110 - mounted process evidence
                await asyncio.sleep(0.05)
            return result
    except TimeoutError:
        pytest.fail(f"Timed out waiting for {expected}", pytrace=False)


async def _open_lab(app):
    await _until(lambda: app._ui_ready, "initial app screen")
    await app.handle_screen_navigation(NavigateToScreen(TAB_LLM))
    window = await _until(
        lambda: next(iter(app.screen.query(lab.LLMManagementWindow)), None), "Lab route"
    )
    fit = await _until(
        lambda: next(iter(window.query("#llamacpp-fit")), None), "launch fit panel"
    )
    await _until(
        lambda: (
            fit.is_mounted and all(item.display for item in fit.ancestors_with_self)
        ),
        "visible launch fit panel",
    )
    setup = window.query_one(llamacpp_setup_view.LlamaCppSetupView)
    return window, setup, fit


def _text(widget, selector):
    return str(widget.query_one(selector, Static).renderable)


@pytest.mark.parametrize("pool", ["unified", "dedicated", "unknown_pressure"])
def test_fit_memory_view_keeps_pools_distinct(pool):
    unified = pool == "unified"
    unknown = pool == "unknown_pressure"
    devices = (
        (
            AcceleratorMemoryObservation(
                "apple", "Apple GPU", None, True, AcceleratorSource.APPLE_UNIFIED
            ),
        )
        if unified
        else tuple(
            AcceleratorMemoryObservation(
                "nvidia", name, size * GIB, False, AcceleratorSource.NVIDIA_SMI
            )
            for name, size in (("NVIDIA device 1", 6), ("NVIDIA device 2", 9))
        )
    )
    snapshot = MachineMemorySnapshot(
        platform="darwin" if unified else "linux",
        architecture="arm64" if unified else "x86_64",
        system_state=SystemMemoryState.PARTIAL
        if unknown
        else SystemMemoryState.OBSERVED,
        accelerator_state=AcceleratorState.OBSERVED,
        total_bytes=32 * GIB,
        available_bytes=None if unknown else 2 * GIB,
        memory_kind=MemoryKind.UNIFIED if unified else MemoryKind.SYSTEM,
        accelerators=devices,
        system_reason=ProbeReason.MEMORY_UNAVAILABLE if unknown else None,
        accelerator_reason=None,
    )
    text = _memory_text(snapshot, 3 * GIB)
    assert text.count("Installed host RAM") == 1
    assert "Advisory host working budget after reserve" in text
    if unified:
        assert "unified pool" in text
        assert "dedicated memory" not in text
        assert "Apple GPU" not in text
    else:
        assert text.count("dedicated memory") == 2
        assert text.count("runtime device mapping unknown") == 2
    assert ("Consider a smaller context" in text) is not unknown
    if unknown:
        assert "Available host RAM at refresh  Unknown" in text


@pytest.mark.asyncio
async def test_lab_fit_requires_checked_runtime_and_current_model(
    tmp_path, monkeypatch
):
    _deterministic_models_mount.__wrapped__(monkeypatch)
    models = tuple(tmp_path / f"test-model-{number}.gguf" for number in range(2))
    for source in models:
        source.write_bytes(make_gguf(architecture="llama"))
    service = ModelArtifactService(tmp_path / "models")
    monkeypatch.setattr(lab, "managed_service", lambda: service)
    monkeypatch.setattr(
        llamacpp_setup_view,
        "RuntimeRepository",
        lambda: RuntimeRepository(tmp_path / "runtimes"),
    )
    app = _build_test_app()
    async with app.run_test(size=(100, 32)) as pilot:
        window, setup, fit = await _open_lab(app)
        window.query_one("#llamacpp-gguf-source-mode", Select).value = "external"
        path = window.query_one("#llamacpp-model-path", Input)
        path.value = str(models[0])
        fit.collapsed = False
        summary = "#llamacpp-fit-selection"
        mode = fit.query_one("#llamacpp-fit-mode", Select)
        await _until(
            lambda: models[0].name in _text(fit, summary), "external model selection"
        )
        await _until(
            lambda: "bytes across 1" in _text(fit, summary),
            "bounded model payload label",
        )
        assert not mode.display and window.llamacpp_fit_draft() is None
        assert "--fit" not in window.llamacpp_launch_options().additional_args

        release = _release()
        ref = RuntimeRef(runtime_id=str(uuid4()), fingerprint=release.fingerprint)
        flags = (
            "--fit",
            "--fit-ctx",
            "--fit-target",
            "--device",
            "--list-devices",
            "--no-mmproj",
        )
        record = RuntimeView(
            ref, "executable", REVIEWED_FIT_BUILD, flags, release_tag=release.tag
        )
        proof = FitCapability(
            ref, REVIEWED_FIT_BUILD, "--fit", "--fit-target", "--fit-ctx", ("MTL0",)
        )
        runtime = RuntimeLaunchDraft(
            record,
            ProbeEvidence(ref, REVIEWED_FIT_BUILD, flags, devices=("MTL0",), fit=proof),
            "MTL0",
        )
        controls = setup.runtime_controls()
        monkeypatch.setattr(controls, "launch_draft", lambda: runtime)
        setup.launch_draft_changed()
        await _until(
            lambda: mode.display and "fit" in mode._legal_values,
            "checked fitter control",
        )
        mode.focus()
        mode.scroll_visible(animate=False, immediate=True, force=True)
        await _until(lambda: mode.has_focus, "fit keyboard focus")
        await pilot.press("enter", "down", "down", "enter")
        await _until(lambda: mode.value == "fit", "Fit on next Start choice")
        minimum = fit.query_one("#llamacpp-fit-minimum-context", Input)
        headroom = fit.query_one("#llamacpp-fit-headroom", Input)
        minimum.value, headroom.value = "512", "1024"
        options = window.llamacpp_launch_options()
        assert "--fit on" in options.preview
        assert "--fit-ctx 512" in options.preview
        assert "--fit-target 1024" in options.preview
        assert mode.value == "fit", "Preview consumed the one-shot request"
        assert str(models[0].parent) not in _text(fit, summary)

        path.value = str(models[1])
        with pytest.raises(LlamaCppLaunchValidationError, match="selection changed"):
            window.llamacpp_fit_draft()
        await _until(
            lambda: mode.value == "default" and models[1].name in _text(fit, summary),
            "source change cleared the one-shot choice",
        )
        assert "--fit" not in window.llamacpp_launch_options().additional_args
        mode.value = "manual"
        await _until(
            lambda: window.llamacpp_fit_draft() is not None, "one-shot Manual mode"
        )
        assert "--fit off" in window.llamacpp_launch_options().preview

        other = RuntimeRef(runtime_id=str(uuid4()), fingerprint="a" * 64)
        runtime = RuntimeLaunchDraft(RuntimeView(other, "registered", None, None))
        setup.launch_draft_changed()
        await _until(lambda: not mode.display, "runtime swap revoked old fit evidence")
        assert mode.value == "default" and window.llamacpp_fit_draft() is None


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _native_asset(name: str) -> Path:
    value = os.environ.get(name, "").strip()
    if not value:
        pytest.fail(f"Set {name} for the native fit gate", pytrace=False)
    return Path(value).resolve(strict=True)


def _free_port() -> str:
    with socket.socket() as candidate:
        candidate.bind(("127.0.0.1", 0))
        return str(candidate.getsockname()[1])


@pytest.mark.asyncio
@pytest.mark.loopback_network
@pytest.mark.timeout(240)
@pytest.mark.skipif(
    os.environ.get("CHATBOOK_TEST_LLAMA_FIT_LIVE") != "1",
    reason="opt in with CHATBOOK_TEST_LLAMA_FIT_LIVE=1",
)
async def test_native_lab_fit_and_snapshot_eligibility(tmp_path, monkeypatch):
    """Start through the Lab with real model, fitter, owned HTTP and snapshots."""
    import httpx
    from tldw_chatbook.LLM_Management import llamacpp_runtime_probe

    # Native Metal cold-start can exceed the normal check deadline under
    # Textual's mounted test runner. Keep the probe's real subprocess, bounded
    # output, pinning and cancellation, with a larger harness-only deadline.
    monkeypatch.setattr(llamacpp_runtime_probe, "_PROBE_SECONDS", 15.0)
    monkeypatch.setattr(llamacpp_runtime_probe, "_TOTAL_SECONDS", 45.0)

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        pytest.fail("The native fitter gate requires macOS arm64", pytrace=False)
    release = _release()
    archive = _native_asset("CHATBOOK_TEST_LLAMA_RELEASE_ARCHIVE")
    source = _native_asset("CHATBOOK_TEST_LLAMA_MODEL")
    device = os.environ.get("CHATBOOK_TEST_LLAMA_DEVICE", "MTL0")
    assert _sha256(archive) == release.archive_sha256
    assert _sha256(source) == _MODEL_SHA

    async def local_archive(pin, destination, cancel, on_bytes):
        assert pin == release and not cancel.is_set()
        await asyncio.to_thread(shutil.copyfile, archive, destination)
        on_bytes(pin.archive_size)

    monkeypatch.setattr(
        llamacpp_runtime_install, "download_pinned_release", local_archive
    )
    repository = RuntimeRepository(tmp_path / "runtimes")
    runtime_ref = await asyncio.to_thread(
        llamacpp_runtime_install.RuntimeInstaller(repository).install_release,
        release.pin_id,
        Event(),
        lambda *_: None,
    )
    assert runtime_ref.fingerprint == release.fingerprint
    await asyncio.to_thread(
        repository.select_next,
        runtime_ref,
        expected_revision=repository.load().revision,
    )
    monkeypatch.setattr(llamacpp_setup_view, "RuntimeRepository", lambda: repository)
    models = ModelArtifactService(tmp_path / "models")
    model = await asyncio.to_thread(models.import_local_gguf, source)
    await asyncio.to_thread(models.activate, model.reference)
    monkeypatch.setattr(lab, "managed_service", lambda: models)
    monkeypatch.setattr(llm_management_events, "managed_service", lambda: models)
    await configure_live_profile()
    _deterministic_models_mount.__wrapped__(monkeypatch)
    data_root = tmp_path / "lab-data"
    data_root.mkdir(mode=0o700)
    set_app_global(monkeypatch, "get_user_data_dir", lambda: data_root)
    app = _build_test_app(user_data_dir=data_root)
    service = app.llamacpp_snapshot_service
    old_defaults = dict(app.app_config.get("api_settings", {}).get("llama_cpp", {}))

    async with app.run_test(size=(128, 40)):
        window, setup, fit = await _open_lab(app)
        controls = setup.runtime_controls()
        await _until(
            lambda: (
                controls.available_revision is not None
                and controls.association_catalog.selected == runtime_ref
            ),
            "selected reviewed runtime",
        )
        selected_model = window.query_one("#llamacpp-gguf-managed-select", Select)
        await _until(lambda: not selected_model.disabled, "managed model inventory")
        window.query_one("#llamacpp-gguf-source-mode", Select).value = "managed"
        selected_model.value = model.reference
        await _until(
            lambda: window._selected_llamacpp_managed_ref() == model.reference,
            "exact managed model",
        )
        for name, value in {
            "parallel": "1",
            "threads": "2",
            "flash-attention": "off",
            "cache-type-k": "f16",
            "cache-type-v": "f16",
            "batch-size": "64",
            "ubatch-size": "64",
        }.items():
            window.query_one(f"#llamacpp-{name}", Input).value = value
        fit.collapsed = False
        window.query_one("#llamacpp-runtime-picker").collapsed = False
        check = window.query_one("#llamacpp-runtime-check", Button)
        await _until(lambda: not check.disabled, "Check executable")
        check.press()
        device_control = window.query_one("#llamacpp-device-select", Select)
        await _until(
            lambda: (
                not device_control.disabled and device in device_control._legal_values
            ),
            "checked Metal device. "
            + _text(window, "#llamacpp-runtime-status")
            + " · "
            + _text(window, "#llamacpp-device-status"),
        )
        device_control.value = device
        await _until(
            lambda: controls.launch_draft().device == device, "exact Metal device"
        )
        mode = window.query_one("#llamacpp-fit-mode", Select)
        start = window.query_one("#llamacpp-start-server-button", Button)
        stop = window.query_one("#llamacpp-stop-server-button", Button)
        before_profiles = await asyncio.to_thread(setup.repository.load)
        await _until(
            lambda: mode.display and "fit" in mode._legal_values,
            "native Fit on next Start",
        )
        children = []

        async def begin(*, fitting: bool):
            port = _free_port()
            port_control = window.query_one("#llamacpp-port", Input)
            revision = fit._revision
            port_control.value = port
            await _until(lambda: fit._revision != revision, "port edit applied")
            mode.value = "fit" if fitting else "manual"
            if fitting:
                window.query_one("#llamacpp-fit-minimum-context", Input).value = "512"
                window.query_one("#llamacpp-fit-headroom", Input).value = "1024"
            await _until(lambda: not start.disabled, "enabled Start")
            options = window.llamacpp_launch_options()
            assert ("--fit on" if fitting else "--fit off") in options.preview
            assert window.llamacpp_fit_draft().mode == ("fit" if fitting else "manual")
            start.press()
            claim = await _until(
                lambda: server_lifecycle.current_server_claim(app, "llamacpp"),
                "owned launch",
            )
            child = await _until(
                lambda: server_lifecycle.server_process(app, "llamacpp"), "exact child"
            )
            children.append(child)
            target = await _until(
                lambda: setup.owner.snapshot().target,
                "verified serving endpoint",
                seconds=45,
            )
            assert (
                target.base_url == f"http://127.0.0.1:{port}"
                and claim._runtime_ref == runtime_ref
            )
            assert mode.value == "default" and window.llamacpp_fit_draft() is None
            return claim, target

        async def shut_down():
            if server_lifecycle.current_server_claim(app, "llamacpp") is not None:
                stop.press()
                await _until(
                    lambda: (
                        server_lifecycle.current_server_claim(app, "llamacpp") is None
                    ),
                    "claim and leases cleared by Stop",
                )
            assert all(child.poll() is not None for child in children)

        try:
            claim, target = await begin(fitting=True)
            await _until(
                lambda: (
                    "Native fit result  succeeded"
                    in _text(fit, "#llamacpp-fit-effective")
                ),
                "owned effective fit result",
            )
            requested = _text(fit, "#llamacpp-fit-requested")
            effective = _text(fit, "#llamacpp-fit-effective")
            assert "Total context  Runtime chooses" in requested
            assert "Total context  2,048" in effective
            assert (
                "Context per slot  2,048" in effective
                and "Parallel slots  1" in effective
            )
            assert "GPU layers  6" in effective and f"Device  {device}" in effective
            assert claim._diagnostics.startup_facts().fit_result == "succeeded"

            async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
                response = await client.post(
                    target.base_url + "/completion",
                    json={
                        "prompt": "The gardener planted basil and",
                        "n_predict": 8,
                        "id_slot": 0,
                        "cache_prompt": True,
                    },
                )
                response.raise_for_status()
                assert response.json()["tokens_predicted"] > 0

            refresh = window.query_one("#snapshot-refresh", Button)

            async def settled_snapshots():
                refresh.press()
                await asyncio.sleep(0.3)
                view = service.view()
                return (
                    view
                    if view.status == "idle"
                    or (view.status == "unavailable" and view.disabled_reason)
                    else None
                )

            async with asyncio.timeout(15):
                while (view := await settled_snapshots()) is None:
                    pass
            save = window.query_one("#snapshot-save", Button)
            restore = window.query_one("#snapshot-restore", Button)
            print(
                f"Pinned b13144; native Metal fit succeeded. Snapshot state {view.status}; {view.disabled_reason or 'compatibility verified'}."
            )
            if view.status == "idle":
                slots = window.query_one("#snapshot-slots", DataTable)
                slots.move_cursor(row=0)
                await _until(lambda: not save.disabled, "Save on verified idle slot")
                save.press()
                await _until(
                    lambda: len(service.view().catalog.records) == 1,
                    "saved native slot snapshot",
                )
                records = window.query_one("#snapshot-records", DataTable)
                records.move_cursor(row=0)
                await _until(
                    lambda: not restore.disabled, "Restore with matching compatibility"
                )
                observed_restore = False

                def observe_restore():
                    nonlocal observed_restore
                    observed_restore |= service.view().operation_id is not None

                unsubscribe = service.subscribe(observe_restore)
                try:
                    restore.press()
                    confirm = await _until(
                        lambda: next(iter(app.screen.query("#confirm-button")), None),
                        "Restore confirmation",
                    )
                    confirm.press()
                    await _until(
                        lambda: observed_restore and service.view().status == "idle",
                        "completed native Restore",
                    )
                finally:
                    unsubscribe()
                assert service.view().message is None
                assert set(dict(service.view().snapshot_compatibility).values()) == {
                    "matching"
                }
            else:
                assert view.status == "unavailable" and view.disabled_reason
                assert save.disabled and restore.disabled
            await shut_down()
            await _until(
                lambda: "succeeded" not in _text(fit, "#llamacpp-fit-effective"),
                "stopped fit evidence cleared",
            )
            await _until(
                lambda: mode.display and "manual" in mode._legal_values,
                "Manual after Stop",
            )
            manual, _target = await begin(fitting=False)
            assert manual._requested_settings.fit == "off"
            assert manual._diagnostics.startup_facts().fit_result is None
            assert manual is not claim
        finally:
            await shut_down()
        assert server_lifecycle.current_server_claim(app, "llamacpp") is None
        assert not list((repository.root / "claims").glob("*.json"))
        assert not list((models._locks_path / "server-claims").glob("*.json"))
        assert await asyncio.to_thread(_sha256, source) == _MODEL_SHA
        assert await asyncio.to_thread(setup.repository.load) == before_profiles
        assert (
            dict(app.app_config.get("api_settings", {}).get("llama_cpp", {}))
            == old_defaults
        )
