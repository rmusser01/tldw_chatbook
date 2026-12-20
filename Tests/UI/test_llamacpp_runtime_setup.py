"""Mounted tests for explicit llama.cpp registration and runtime selection."""

from __future__ import annotations

import asyncio
import os
import socket
import sys
from threading import Event

import pytest
from textual.app import App
from textual.containers import VerticalScroll
from textual.widgets import Button, Collapsible, Input, Select, Static

from Tests.private_profile import private_profile_test

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="Requires POSIX private files"
)


async def _until(predicate):
    async with asyncio.timeout(15):
        while not predicate():  # noqa: ASYNC110 - observe Textual worker completion
            await asyncio.sleep(0.02)


def use_is_settled(use, selector):
    return use.disabled and not selector.disabled


@pytest.mark.asyncio
async def test_release_install_requires_a_reviewed_pin(tmp_path):
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository
    from tldw_chatbook.UI.LLM_Management.llamacpp_runtime_controls import (
        LlamaCppRuntimeControls,
    )

    repo = RuntimeRepository(tmp_path / "runtimes")

    class Harness(App):
        def compose(self):
            yield LlamaCppRuntimeControls(
                repo, executable_path=lambda: "", on_selection=lambda: None
            )

    async with Harness().run_test() as pilot:
        app = pilot.app
        app.query_one("#llamacpp-install-release", Collapsible).collapsed = False
        details = app.query_one("#llamacpp-install-details", Static)
        await _until(lambda: "Loading reviewed releases" not in str(details.renderable))
        assert app.query_one("#llamacpp-install-pin", Select).is_blank()
        assert app.query_one("#llamacpp-install-start", Button).disabled
        assert not repo.root.exists()


@pytest.fixture
def install_lab(tmp_path, monkeypatch):
    from Tests.LLM_Management.test_llamacpp_runtime_bundle import make_bundle_archive
    from tldw_chatbook.LLM_Management import llamacpp_runtime_install as service
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository
    from tldw_chatbook.UI.LLM_Management import llamacpp_runtime_install_panel as panel
    from tldw_chatbook.UI.LLM_Management.llamacpp_runtime_controls import (
        LlamaCppRuntimeControls,
    )

    pin, archive = make_bundle_archive(tmp_path)
    monkeypatch.setattr(type(pin), "host_supported", lambda _: True)
    monkeypatch.setattr(
        panel,
        "RuntimeInstaller",
        lambda repository: service.RuntimeInstaller(repository, pins=(pin,)),
    )
    executable = tmp_path / "external-executable"
    executable.write_bytes(b"current runtime")
    executable.chmod(0o700)
    repo = RuntimeRepository(tmp_path / "private-runtime-store")
    current = repo.register_custom(executable, expected_revision=0)
    repo.select_next(current, expected_revision=1)

    class Harness(App):
        def compose(self):
            with VerticalScroll():
                yield LlamaCppRuntimeControls(
                    repo, executable_path=lambda: "", on_selection=lambda: None
                )

    return Harness(), service, repo, pin, archive.read_bytes(), current


@pytest.mark.asyncio
async def test_keyboard_install_progress_cancel_retry_and_explicit_selection(
    install_lab, monkeypatch
):
    app, service, repo, pin, archive, current = install_lab
    attempts = []

    async def download(chosen_pin, destination, cancel, on_bytes):
        attempts.append(chosen_pin.pin_id)
        if len(attempts) == 1:
            destination.write_bytes(archive[:5])
            on_bytes(5)
            assert cancel.wait(10)
        else:
            destination.write_bytes(archive)
            on_bytes(len(archive))

    monkeypatch.setattr(service, "download_pinned_release", download)
    async with app.run_test(size=(90, 28)) as pilot:
        controls = app.query_one("#llamacpp-runtime-controls")
        app.query_one("#llamacpp-install-release", Collapsible).collapsed = False
        choice = app.query_one("#llamacpp-install-pin", Select)
        install = app.query_one("#llamacpp-install-start", Button)
        cancel = app.query_one("#llamacpp-install-cancel", Button)
        details = app.query_one("#llamacpp-install-details", Static)
        status = app.query_one("#llamacpp-install-status", Static)
        await _until(lambda: not choice.disabled)
        choice.focus()
        await pilot.press("enter", "down", "enter")
        await _until(lambda: not install.disabled)
        assert choice.value == pin.pin_id
        assert not attempts
        for fact in (
            pin.tag,
            "ggml-org/llama.cpp",
            pin.commit,
            "Release ID 11",
            "Asset ID 12",
            pin.asset_name,
            f"{pin.archive_size:,} bytes",
            "macOS 13.3+ · arm64 · CPU qualification candidate",
            "Publisher signature unverified",
            "Model qualification pending",
        ):
            assert fact in str(details.renderable)
        assert "Matches" not in str(details.renderable)

        install.focus()
        await pilot.press("enter")
        await _until(lambda: "Downloading · 5 /" in str(status.renderable))
        assert controls.selected_ref() == current
        assert install.disabled and choice.disabled
        cancel.focus()
        await pilot.press("enter")
        await _until(lambda: not install.disabled and not cancel.display)
        assert "cancelled" in str(status.renderable)
        assert "Retry" in str(install.label)
        assert repo.load().selected == current
        assert len(repo.load().records) == 1
        assert not list((repo.root / "staging").iterdir())

        install.focus()
        await pilot.press("enter")
        await _until(lambda: len(attempts) == 2 and not cancel.display)
        assert attempts == [pin.pin_id, pin.pin_id]
        assert "Matches Chatbook’s pinned SHA-256" in str(status.renderable)
        assert controls.selected_ref() == current
        catalog = repo.load()
        assert catalog.selected == current
        installed = next(row for row in catalog.records if row.release_tag == pin.tag)
        assert installed.build is None
        assert str(repo.root) not in str(status.renderable)

        app.query_one("#llamacpp-runtime-picker", Collapsible).collapsed = False
        runtime = app.query_one("#llamacpp-runtime-select", Select)
        runtime.value = installed.ref.runtime_id
        inspection = app.query_one("#llamacpp-runtime-status", Static)
        await _until(
            lambda: "Installed · Executable unchecked" in str(inspection.renderable)
        )
        assert "Model qualification pending" in str(inspection.renderable)
        assert app.query_one("#llamacpp-runtime-unregister", Button).disabled
        assert controls.selected_ref() == current
        use = app.query_one("#llamacpp-runtime-use", Button)
        use.focus()
        await pilot.press("enter")
        await _until(
            lambda: not runtime.disabled and controls.selected_ref() == installed.ref
        )


@pytest.mark.asyncio
async def test_leaving_lab_discards_cancelled_install_presentation(
    install_lab, monkeypatch
):
    app, service, repo, _, archive, current = install_lab
    signalled = Event()
    finish = Event()

    async def download(_pin, destination, cancel, on_bytes):
        destination.write_bytes(archive[:5])
        on_bytes(5)
        assert cancel.wait(10)
        signalled.set()
        assert finish.wait(10)

    monkeypatch.setattr(service, "download_pinned_release", download)
    async with app.run_test() as pilot:
        controls = app.query_one("#llamacpp-runtime-controls")
        app.query_one("#llamacpp-install-release", Collapsible).collapsed = False
        choice = app.query_one("#llamacpp-install-pin", Select)
        install = app.query_one("#llamacpp-install-start", Button)
        status = app.query_one("#llamacpp-install-status", Static)
        await _until(lambda: not choice.disabled)
        choice.focus()
        await pilot.press("enter", "down", "enter")
        await _until(lambda: not install.disabled)
        install.press()
        await _until(lambda: "Downloading" in str(status.renderable))
        try:
            controls.deactivate()
            await _until(signalled.is_set)
            assert choice.is_blank()
            assert install.disabled
            assert str(status.renderable) == ""
        finally:
            finish.set()
        await _until(lambda: not choice.disabled)
        assert str(status.renderable) == ""
        assert install.disabled
        assert repo.load().selected == current
        assert len(repo.load().records) == 1


@pytest.mark.asyncio
async def test_keyboard_registration_probe_selection_and_restart(tmp_path):
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository
    from tldw_chatbook.UI.LLM_Management.llamacpp_runtime_controls import (
        LlamaCppRuntimeControls,
    )

    executable = tmp_path / "private-lab-executable"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "print('version: 15 (a1b2c3d)' if sys.argv[1] == '--version' "
        "else '----- common params -----\\n--help  Help')\n"
    )
    executable.chmod(0o700)
    repo = RuntimeRepository(tmp_path / "runtimes")
    draft_changes = []

    class Harness(App):
        def compose(self):
            yield LlamaCppRuntimeControls(
                repo,
                executable_path=lambda: str(executable),
                on_selection=lambda: draft_changes.append(True),
            )

    app = Harness()
    async with app.run_test(size=(90, 30)) as pilot:
        controls = app.query_one(LlamaCppRuntimeControls)
        controls.query_one(Collapsible).collapsed = False
        register = controls.query_one("#llamacpp-runtime-register", Button)
        await _until(lambda: not register.disabled)
        register.focus()
        await pilot.press("enter")

        selector = controls.query_one("#llamacpp-runtime-select", Select)
        await _until(lambda: selector.value != "manual" and not selector.disabled)
        ref = repo.load().records[0].ref
        assert selector.value == ref.runtime_id
        assert controls.selected_ref() is None
        status = controls.query_one("#llamacpp-runtime-status", Static)
        assert "Registered" in str(status.renderable)
        assert str(executable) not in str(status.renderable)
        assert repo.load().records[0].build is None

        check = controls.query_one("#llamacpp-runtime-check", Button)
        assert "native code" in (check.tooltip or "")
        check.focus()
        await pilot.press("enter")
        await _until(lambda: "b15" in str(status.renderable))
        assert "Model qualification pending" in str(status.renderable)
        select = controls.query_one("#llamacpp-runtime-use", Button)
        select.focus()
        await pilot.press("enter")
        await _until(lambda: use_is_settled(select, selector))
        assert controls.selected_ref() == ref
        assert draft_changes

    restarted = Harness()
    async with restarted.run_test():
        controls = restarted.query_one(LlamaCppRuntimeControls)
        controls.query_one(Collapsible).collapsed = False
        selector = controls.query_one("#llamacpp-runtime-select", Select)
        await _until(lambda: selector.value == ref.runtime_id and not selector.disabled)
        assert controls.selected_ref() == ref
        selector.value = "manual"
        use = controls.query_one("#llamacpp-runtime-use", Button)
        await _until(lambda: not use.disabled)
        use.press()
        await _until(lambda: use_is_settled(use, selector))
        assert controls.selected_ref() is None
        selector.value = ref.runtime_id
        await _until(
            lambda: (
                not controls.query_one("#llamacpp-runtime-unregister", Button).disabled
            )
        )
        controls.query_one("#llamacpp-runtime-unregister", Button).press()
        await _until(lambda: selector.value == "manual" and not selector.disabled)
        assert repo.load().records == ()
        assert executable.is_file()


@pytest.mark.loopback_network
@private_profile_test
@pytest.mark.asyncio
async def test_actual_lab_start_uses_selected_runtime_and_device_until_stop(
    monkeypatch, tmp_path, request
):
    from Tests.Model_Artifacts.gguf_test_helpers import make_gguf
    from Tests.UI.test_llm_gguf_source_modes import (
        _close_context,
        _deterministic_models_mount,
        _mount_models,
    )
    from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
        current_server_claim,
        process_is_running,
        server_process,
    )
    from tldw_chatbook.UI.LLM_Management import llamacpp_setup_view as setup

    _deterministic_models_mount.__wrapped__(monkeypatch)
    app, pilot, context, _, window, _ = await _mount_models(
        monkeypatch, size=(100, 30), mount_llamafile=False
    )
    try:
        controls = window.query_one("#llamacpp-runtime-controls")
        selector = controls.query_one("#llamacpp-runtime-select", Select)
        await _until(lambda: not selector.disabled)
        model = tmp_path / "fixture.gguf"
        model.write_bytes(make_gguf(architecture="llama"))
        executable = tmp_path / "private-fixture-server"
        executable.write_text(
            f"#!{sys.executable}\n"
            "import sys, time\n"
            "arg = sys.argv[1]\n"
            "if arg == '--version': print('version: 42')\n"
            "elif arg == '--help':\n"
            "    print('----- common params -----\\n--help  Help\\n"
            "--device DEVICE  Device\\n--list-devices  Devices')\n"
            "elif arg == '--list-devices':\n"
            "    print('Available devices:\\n  CUDA0: Device')\n"
            "else:\n"
            "    assert sys.argv[-2:] == ['--device', 'CUDA0']\n"
            "    time.sleep(30)\n"
        )
        executable.chmod(0o700)
        window.query_one("#llamacpp-model-path", Input).value = str(model)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            window.query_one("#llamacpp-port", Input).value = str(
                listener.getsockname()[1]
            )
        repo = controls.repository
        ref = await asyncio.to_thread(
            repo.register_custom, executable, expected_revision=0
        )
        await asyncio.to_thread(repo.select_next, ref, expected_revision=1)
        reload = controls.query_one("#llamacpp-runtime-reload", Button)
        reload.press()
        await _until(lambda: selector.value == ref.runtime_id and not selector.disabled)
        assert window.query_one("#llamacpp-exec-path", Input).value == ""
        check = controls.query_one("#llamacpp-runtime-check", Button)
        check.press()
        device = controls.query_one("#llamacpp-device-select", Select)
        await _until(lambda: not device.disabled)
        device.value = "CUDA0"
        await _until(lambda: controls.launch_draft().device == "CUDA0")
        start = window.query_one("#llamacpp-start-server-button", Button)
        await _until(lambda: not start.disabled)
        start.press()
        await _until(lambda: process_is_running(server_process(app, "llamacpp")))
        claim = current_server_claim(app, "llamacpp")
        assert claim._runtime_ref == ref
        assert len(list((repo.root / "claims").glob("*.json"))) == 1
        viewport = window.query_one(setup.LlamaCppSetupView)
        summary = viewport.query_one("#llamacpp-current-launch", Static)
        await _until(lambda: ref.runtime_id[:8] in str(summary.renderable))
        assert str(executable) not in str(summary.renderable)
        assert "--device <selected device>" in str(summary.renderable)
        device.value = "default"
        await _until(lambda: controls.launch_draft().device is None)
        assert current_server_claim(app, "llamacpp") is claim
        assert "--device <selected device>" in str(summary.renderable)
        assert process_is_running(server_process(app, "llamacpp"))
        window.query_one("#llamacpp-stop-server-button", Button).press()
        await _until(lambda: current_server_claim(app, "llamacpp") is None)
        await _until(lambda: not list((repo.root / "claims").glob("*.json")))
        assert executable.is_file()
    finally:
        await _close_context(context)


@pytest.mark.asyncio
async def test_llamacpp_executable_picker_keeps_selection_out_of_recent_paths(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
        llm_management_events as events,
    )
    from tldw_chatbook.Third_Party.textual_fspicker.file_dialog import (
        BaseFileDialog,
    )

    picked = tmp_path / "private-executable"
    received = []
    writes = []

    async def push_screen(screen, callback):
        monkeypatch.setattr(
            screen,
            "_persist_recent_and_last_directory",
            lambda *_: writes.append(True),
        )
        monkeypatch.setattr(
            BaseFileDialog, "dismiss", lambda _, result: received.append(result)
        )
        screen.dismiss(picked)

    await events.handle_llamacpp_browse_exec_button_pressed(
        SimpleNamespace(), SimpleNamespace(push_screen=push_screen), None
    )
    assert received == [picked]
    assert writes == []


@pytest.mark.asyncio
async def test_device_and_help_follow_next_runtime_and_invalidate_on_replacement(
    tmp_path,
):
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository
    from tldw_chatbook.UI.LLM_Management.llamacpp_runtime_controls import (
        LlamaCppRuntimeControls,
    )

    executable = tmp_path / "private-modern"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "arg = sys.argv[1]\n"
        "if arg == '--version': print('version: 42')\n"
        "if arg == '--help':\n"
        "    print('----- common params -----\\n--help  Private /some/path\\n"
        "-dev, --device DEVICES  Private prose\\n--list-devices  Devices\\n"
        "--ctx-size N  Context\\n--threads N  Threads')\n"
        "if arg == '--list-devices':\n"
        "    print('Available devices:\\n  CUDA0: Private GPU, 9999 MiB free')\n"
    )
    executable.chmod(0o700)
    older = tmp_path / "private-old"
    older.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if sys.argv[1] == '--version': print('version: 12')\n"
        "elif sys.argv[1] == '--help':\n"
        "    print('----- common params -----\\n--help  Help\\n-c CTX  Context')\n"
        "else: raise SystemExit(2)\n"
    )
    older.chmod(0o700)
    repo = RuntimeRepository(tmp_path / "runtimes")
    current = repo.register_custom(executable, expected_revision=0)
    previous = repo.register_custom(older, expected_revision=1)
    repo.select_next(current, expected_revision=2)
    draft_changes = []

    class Harness(App):
        def compose(self):
            yield LlamaCppRuntimeControls(
                repo,
                executable_path=lambda: "",
                on_selection=lambda: draft_changes.append(True),
            )

    async with Harness().run_test(size=(80, 28)) as pilot:
        app = pilot.app
        picker = app.query_one("#llamacpp-runtime-picker", Collapsible)
        picker.collapsed = False
        help_panel = app.query_one("#llamacpp-args-help-collapsible", Collapsible)
        help_panel.collapsed = False
        status = app.query_one("#llamacpp-runtime-help-status", Static)
        results = app.query_one("#llamacpp-args-help-display", Static)
        selector = app.query_one("#llamacpp-runtime-select", Select)
        device = app.query_one("#llamacpp-device-select", Select)
        check = app.query_one("#llamacpp-runtime-check", Button)
        await _until(lambda: not check.disabled)
        assert "Help unknown" in str(status.renderable)
        assert device.disabled

        check.focus()
        await pilot.press("enter")
        await _until(lambda: not device.disabled)
        assert "b42" in str(status.renderable)
        search = app.query_one("#llamacpp-runtime-help-search", Input)
        search.focus()
        await pilot.press(*list("context"))
        assert search.has_focus
        await _until(lambda: "--ctx-size" in str(results.renderable))
        assert "--threads" not in str(results.renderable)
        assert "/some/path" not in str(results.renderable)

        device.focus()
        await pilot.press("enter", "down", "enter")
        await _until(lambda: device.value == "CUDA0")
        controls = app.query_one(LlamaCppRuntimeControls)
        assert controls.launch_draft().device == "CUDA0"

        selector.value = previous.runtime_id
        use = app.query_one("#llamacpp-runtime-use", Button)
        await _until(lambda: not use.disabled)
        use.focus()
        await pilot.press("enter")
        await _until(lambda: use_is_settled(use, selector))
        assert controls.selected_ref() == previous
        assert device.disabled
        assert controls.launch_draft().device is None
        assert "--ctx-size" not in str(results.renderable)
        check.focus()
        await pilot.press("enter")
        await _until(lambda: "b12" in str(status.renderable))
        assert "-c" in str(results.renderable)
        assert "does not advertise" in str(
            app.query_one("#llamacpp-device-status", Static).renderable
        )
        older.write_text(older.read_text() + "# replaced\n")
        await _until(lambda: "changed" in str(status.renderable))
        assert "-c" not in str(results.renderable)
        registry_file = repo.root / "registry.json"
        registry_file.write_text('{"version": 999}')
        manual = app.query_one("#llamacpp-runtime-manual", Button)
        await _until(lambda: manual.display and not manual.disabled)
        manual.focus()
        await pilot.press("enter")
        await _until(lambda: manual.disabled)
        assert controls.launch_draft() is None
        assert "manual executables" in str(status.renderable)
        assert registry_file.read_text() == '{"version": 999}'
        assert draft_changes

    async with Harness().run_test() as restarted:
        choice = restarted.app.query_one("#llamacpp-device-select", Select)
        assert choice.disabled
    persisted = (repo.root / "registry.json").read_text()
    assert "CUDA0" not in persisted
    assert "9999" not in persisted


@pytest.mark.asyncio
async def test_keyboard_switch_discards_late_help_from_previous_runtime(
    tmp_path, monkeypatch
):
    from threading import Event

    from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import ProbeEvidence
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository
    from tldw_chatbook.UI.LLM_Management import llamacpp_runtime_controls as ui

    executable = tmp_path / "fixture-server"
    executable.write_text(f"#!{sys.executable}\n")
    executable.chmod(0o700)
    other = tmp_path / "other-fixture"
    other.write_bytes(executable.read_bytes())
    other.chmod(0o700)
    repo = RuntimeRepository(tmp_path / "runtimes")
    a = repo.register_custom(executable, expected_revision=0)
    b = repo.register_custom(other, expected_revision=1)
    repo.select_next(a, expected_revision=2)
    checking = Event()
    resume = Event()

    def delayed_probe(_repo, ref, cancel, *, expected_revision):
        checking.set()
        if not resume.wait(10):
            raise AssertionError("fixture did not release the probe")
        assert cancel.is_set()
        return ProbeEvidence(ref, "b42", ("--flash-attn",), ("CUDA0",))

    monkeypatch.setattr(ui, "probe_runtime", delayed_probe)

    class Harness(App):
        def compose(self):
            yield ui.LlamaCppRuntimeControls(
                repo, executable_path=lambda: "", on_selection=lambda: None
            )

    async with Harness().run_test(size=(90, 30)) as pilot:
        app = pilot.app
        app.query_one("#llamacpp-runtime-picker", Collapsible).collapsed = False
        app.query_one("#llamacpp-args-help-collapsible", Collapsible).collapsed = False
        controls = app.query_one(ui.LlamaCppRuntimeControls)
        check = app.query_one("#llamacpp-runtime-check", Button)
        await _until(lambda: not check.disabled)
        check.focus()
        await pilot.press("enter")
        await _until(checking.is_set)
        try:
            selector = app.query_one("#llamacpp-runtime-select", Select)
            selector.focus()
            await pilot.press("enter", "down", "enter")
            await _until(lambda: selector.value == b.runtime_id)
            use = app.query_one("#llamacpp-runtime-use", Button)
            await _until(lambda: not use.disabled)
            use.focus()
            await pilot.press("enter")
            await _until(lambda: use_is_settled(use, selector))
            assert controls.selected_ref() == b
        finally:
            resume.set()
        await _until(lambda: not check.disabled)
        assert "Help unknown" in str(
            app.query_one("#llamacpp-runtime-help-status", Static).renderable
        )
        assert app.query_one("#llamacpp-device-select", Select).disabled
        assert "--flash-attn" not in str(
            app.query_one("#llamacpp-args-help-display", Static).renderable
        )
        assert repo.load().selected == b


@private_profile_test
@pytest.mark.asyncio
async def test_registered_runtime_rejects_saved_unsupported_tuning_in_lab(
    monkeypatch, tmp_path, request
):
    from Tests.LLM_Management.test_llamacpp_profiles import profile
    from Tests.Model_Artifacts.gguf_test_helpers import make_gguf
    from Tests.UI.test_llm_gguf_source_modes import (
        _close_context,
        _deterministic_models_mount,
        _mount_models,
    )
    from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
        current_server_claim,
    )
    from tldw_chatbook.UI.LLM_Management.llamacpp_setup_view import LlamaCppSetupView

    _deterministic_models_mount.__wrapped__(monkeypatch)
    app, pilot, context, _, window, _ = await _mount_models(
        monkeypatch, size=(100, 30), mount_llamafile=False
    )
    try:
        setup = window.query_one(LlamaCppSetupView)
        controls = setup.runtime_controls()
        repo = controls.repository
        executable = tmp_path / "old-fixture"
        executable.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "if sys.argv[1] == '--version': print('version: 19')\n"
            "elif sys.argv[1] == '--help':\n"
            "    print('----- common params -----\\n--help  Help\\n-c CTX  Context')\n"
            "else: raise AssertionError('unexpected launch')\n"
        )
        executable.chmod(0o700)
        registered = await asyncio.to_thread(
            repo.register_custom, executable, expected_revision=0
        )
        await asyncio.to_thread(repo.select_next, registered, expected_revision=1)
        selector = controls.query_one("#llamacpp-runtime-select", Select)
        await _until(lambda: not selector.disabled)
        controls.query_one("#llamacpp-runtime-reload", Button).press()
        await _until(
            lambda: selector.value == registered.runtime_id and not selector.disabled
        )

        model = tmp_path / "fixture.gguf"
        model.write_bytes(make_gguf(architecture="llama"))
        window.query_one("#llamacpp-model-path", Input).value = str(model)
        saved = profile("Saved tuning", threads=8)
        revision = setup.repository.load().revision
        await asyncio.to_thread(
            setup.repository.save, saved, expected_revision=revision
        )
        await setup.profile_action("reload")
        setup.query_one("#llamacpp-profile-select", Select).value = saved.profile_id
        threads = setup.query_one("#llamacpp-threads", Input)
        await _until(lambda: threads.value == "8")
        assert not setup.preview_launch()
        preview = setup.query_one("#llamacpp-preview-command", Static)
        assert "Support is unknown for --threads" in str(preview.renderable)

        expert = window.query_one("#llamacpp-additional-args", Input)
        threads.value = ""
        expert.value = "--threads 8"
        assert setup.preview_launch()
        assert "Expert options: <hidden>" in str(preview.renderable)
        expert.value = ""
        threads.value = "8"

        controls.query_one("#llamacpp-runtime-picker", Collapsible).collapsed = False
        check = controls.query_one("#llamacpp-runtime-check", Button)
        check.press()
        help_status = controls.query_one("#llamacpp-runtime-help-status", Static)
        await _until(
            lambda: not check.disabled and "b19" in str(help_status.renderable)
        )
        assert not setup.preview_launch()
        diagnostic = str(preview.renderable)
        assert "does not advertise --threads" in diagnostic
        notifications = []
        monkeypatch.setattr(
            app, "notify", lambda message, **_: notifications.append(message)
        )
        start = window.query_one("#llamacpp-start-server-button", Button)
        await _until(lambda: not start.disabled)
        start.press()
        await _until(lambda: diagnostic in notifications)
        assert current_server_claim(app, "llamacpp") is None
        assert threads.value == "8"
        assert setup.repository.load().profiles == (saved,)
    finally:
        await _close_context(context)
