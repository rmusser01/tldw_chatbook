"""Keyboard coverage for the llama.cpp Lab recovery controls."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from contextlib import contextmanager
from threading import Event, RLock
from types import SimpleNamespace

import pytest
from textual.app import App
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Collapsible, Select, Static

from Tests.LLM_Management.test_llamacpp_runtime_bundle import make_bundle_archive
from Tests.UI.test_llamacpp_runtime_setup import _until
from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
    reserve_server_launch,
)
from tldw_chatbook.LLM_Management import llamacpp_runtime_install
from tldw_chatbook.LLM_Management.llamacpp_connection import (
    SERVED_MODEL_NAME,
    LlamaCppProbeResult,
)
from tldw_chatbook.LLM_Management.llamacpp_profiles import LlamaCppProfileRepository
from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
    QualificationContext,
    RuntimeQualificationReceipt,
    RuntimeRegistryError,
    RuntimeRepository,
)
from tldw_chatbook.UI.LLM_Management.llamacpp_runtime_controls import (
    LlamaCppRuntimeControls,
)
from tldw_chatbook.UI.LLM_Management.llamacpp_setup_view import LlamaCppSetupView
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="Requires POSIX private files"
)


@pytest.fixture
def installed_runtime(tmp_path, monkeypatch):
    pin, archive = make_bundle_archive(tmp_path)
    monkeypatch.setattr(type(pin), "host_supported", lambda _: True)

    async def download(_pin, path, _cancel, on_bytes):
        path.write_bytes(archive.read_bytes())
        on_bytes(pin.archive_size)

    monkeypatch.setattr(llamacpp_runtime_install, "download_pinned_release", download)
    repository = RuntimeRepository(tmp_path / "runtimes")
    ref = llamacpp_runtime_install.RuntimeInstaller(
        repository, pins=(pin,)
    ).install_release(pin.pin_id, Event(), lambda *_: None)
    yield repository, ref
    directory = repository.root / "installs" / ref.runtime_id
    if directory.is_dir():
        directory.chmod(0o700)


@contextmanager
def _live_runtime(repository, ref):
    use = repository.resolve_for_launch(ref)
    process = None
    try:
        use.prepare_spawn([])
        process = subprocess.Popen(
            (sys.executable, "-c", "import time; time.sleep(60)"),
            start_new_session=True,
        )
        use.record_child(process.pid)
        yield use
    finally:
        if process is not None:
            process.terminate()
            process.wait(timeout=5)
        use.close()


def _custom(repository, path, *, body):
    path.write_bytes(body)
    path.chmod(0o700)
    return repository.register_custom(
        path, expected_revision=repository.load().revision
    )


def _receipt(use, context, build, **settings):
    return RuntimeQualificationReceipt(
        ref=use.ref,
        context=context,
        build=build,
        claim_id=use.marker.claim_id,
        **settings,
    )


class RuntimeScreen(Screen):
    def __init__(self, repository):
        super().__init__()
        self.controls = LlamaCppRuntimeControls(
            repository, executable_path=lambda: "", on_selection=lambda: None
        )

    def compose(self):
        with VerticalScroll():
            yield self.controls

    def on_screen_suspend(self):
        # The Lab forwards ScreenSuspend to the active llama.cpp setup view.
        if not self.controls.owns_confirmation_suspend():
            self.controls.deactivate()


class RuntimeApp(App):
    def __init__(self, repository):
        super().__init__()
        self.runtime_screen = RuntimeScreen(repository)

    def on_mount(self):
        self.push_screen(self.runtime_screen)


async def _press(pilot, button):
    button.focus()
    await pilot.press("enter")


@pytest.mark.asyncio
@pytest.mark.parametrize("choice", ["cancel", "confirm", "stale", "departed"])
async def test_remove_installed_runtime_requires_current_confirmation(
    installed_runtime, tmp_path, choice
):
    repository, ref = installed_runtime
    directory = repository.root / "installs" / ref.runtime_id
    app = RuntimeApp(repository)
    async with app.run_test(size=(80, 24)) as pilot:
        controls = app.runtime_screen.controls
        picker = controls.query_one("#llamacpp-runtime-picker", Collapsible)
        picker.collapsed = False
        selector = controls.query_one("#llamacpp-runtime-select", Select)
        await _until(lambda: not selector.disabled)
        selector.value = ref.runtime_id
        remove = controls.query_one("#llamacpp-runtime-remove", Button)
        await _until(lambda: not remove.disabled)
        controls.set_running(ref, live=False)
        await pilot.pause()
        assert remove.disabled
        assert "Process claim held" in str(
            controls.query_one("#llamacpp-runtime-status", Static).renderable
        )
        controls.set_running(None)
        await _until(lambda: not remove.disabled)
        await _press(pilot, remove)
        await _until(lambda: isinstance(app.screen, ConfirmationDialog))
        confirm = app.screen.query_one("#confirm-button", Button)
        assert app.screen.focused.id == "cancel-button"
        assert ref.runtime_id[:8] in app.screen.message
        assert str(directory) not in app.screen.message
        assert directory.is_dir()
        if choice == "stale":
            path = tmp_path / "new-custom-runtime"
            path.write_bytes(b"new candidate")
            path.chmod(0o700)
            revision = repository.load().revision
            await asyncio.to_thread(
                repository.register_custom, path, expected_revision=revision
            )
        elif choice == "departed":
            controls.deactivate()
        if choice == "cancel":
            await pilot.press("escape")
        else:
            await _press(pilot, confirm)
        await _until(lambda: app.screen is app.runtime_screen and not selector.disabled)

        if choice == "confirm":
            await _until(lambda: not directory.exists())
            assert all(row.ref != ref for row in repository.load().records)
            assert app.screen.focused is selector
        else:
            assert directory.is_dir()
            assert any(row.ref == ref for row in repository.load().records)
            if choice == "stale":
                status = controls.query_one("#llamacpp-runtime-status", Static)
                await _until(lambda: "reload" in str(status.renderable).casefold())
                assert (
                    "reload"
                    in str(
                        controls.query_one(
                            "#llamacpp-runtime-status", Static
                        ).renderable
                    ).casefold()
                )


@pytest.mark.asyncio
async def test_history_without_inference_cannot_offer_rollback(installed_runtime):
    repository, _ = installed_runtime
    app = RuntimeApp(repository)
    async with app.run_test(size=(80, 24)):
        controls = app.runtime_screen.controls
        await _until(
            lambda: not controls.query_one("#llamacpp-runtime-select", Select).disabled
        )
        controls.query_one("#llamacpp-runtime-history", Collapsible).collapsed = False
        assert controls.query_one("#llamacpp-runtime-context", Select).disabled
        assert controls.query_one("#llamacpp-runtime-rollback", Button).disabled
        assert controls.query_one("#llamacpp-runtime-forget", Button).disabled
        status = controls.query_one("#llamacpp-runtime-history-status", Static)
        assert "Qualify with this model" in str(status.renderable)


@pytest.mark.asyncio
async def test_verified_external_endpoint_cannot_enable_qualification(tmp_path):
    class Harness(App):
        def compose(self):
            yield LlamaCppSetupView(
                self,
                repository=LlamaCppProfileRepository(tmp_path / "profiles.json"),
                executable_path=lambda: "",
                runtime_repository=RuntimeRepository(tmp_path / "runtimes"),
            )

    async with Harness().run_test(size=(80, 24)) as pilot:
        view = pilot.app.query_one(LlamaCppSetupView)
        request = view.owner.begin(
            "http://127.0.0.1:8181", runtime_owner="external_server"
        )
        assert view.owner.accept(LlamaCppProbeResult(request, "ready", ("m",), "m"))
        view.refresh_state()
        assert not view.query_one("#llamacpp-use-console", Button).disabled
        assert view.query_one("#llamacpp-qualify", Button).disabled
        status = view.query_one("#llamacpp-qualification-status", Static)
        assert "registered runtime" in str(status.renderable).casefold()


@pytest.mark.asyncio
async def test_keyboard_rollback_and_forget_leave_the_live_candidate_alone(tmp_path):
    repository = RuntimeRepository(tmp_path / "runtimes")
    a = _custom(repository, tmp_path / "server-a", body=b"server a")
    b = _custom(repository, tmp_path / "server-b", body=b"server b")
    context = QualificationContext(model_sha256="a" * 64, settings_sha256="1" * 64)
    different = QualificationContext(model_sha256="b" * 64, settings_sha256="2" * 64)
    repository.select_next(b, expected_revision=repository.load().revision)
    with _live_runtime(repository, a) as use:
        repository.record_qualified(
            _receipt(use, context, "b101", context_tokens=512, slots=1),
            expected_revision=repository.load().revision,
        )
    with _live_runtime(repository, b) as use:
        repository.record_qualified(
            _receipt(use, context, "b102", context_tokens=512, slots=1),
            expected_revision=repository.load().revision,
        )
        repository.record_qualified(
            _receipt(use, different, "b102", context_tokens=1024, slots=2),
            expected_revision=repository.load().revision,
        )
        app = RuntimeApp(repository)
        async with app.run_test(size=(80, 24)) as pilot:
            controls = app.runtime_screen.controls
            picker = controls.query_one("#llamacpp-runtime-picker", Collapsible)
            picker.collapsed = False
            controls.set_running(b)
            controls.query_one(
                "#llamacpp-runtime-history", Collapsible
            ).collapsed = False
            rollback = controls.query_one("#llamacpp-runtime-rollback", Button)
            selector = controls.query_one("#llamacpp-runtime-context", Select)
            await _until(lambda: not selector.disabled)
            assert selector.is_blank()
            selector.focus()
            await pilot.press("enter", "end", "enter")
            await _until(lambda: selector.selection == different.key)
            assert rollback.disabled
            history = controls.query_one("#llamacpp-runtime-history-status", Static)
            assert "CPU · 1024 tokens · 2 slots" in str(history.renderable)
            selector.focus()
            await pilot.press("enter", "home", "down", "enter")
            await _until(
                lambda: selector.selection == context.key and not rollback.disabled
            )
            assert f"Last known good · Runtime {b.runtime_id[:8]} · b102" in str(
                history.renderable
            )
            assert f"Previous qualified · Runtime {a.runtime_id[:8]} · b101" in str(
                history.renderable
            )
            await _press(pilot, rollback)
            await _until(
                lambda: a.runtime_id[:8] in picker.title and not rollback.disabled
            )
            assert repository.load().selected == a
            assert not use.child_group_gone()
            status = controls.query_one("#llamacpp-runtime-status", Static)
            assert f"Running · Runtime {b.runtime_id[:8]}" in str(status.renderable)
            assert "In Qualification history" in str(status.renderable)

            forget = controls.query_one("#llamacpp-runtime-forget", Button)
            await _press(pilot, forget)
            await _until(lambda: isinstance(app.screen, ConfirmationDialog))
            assert "GGUF aaaaaaaa" in app.screen.message
            assert "Settings 11111111" in app.screen.message
            assert "CPU · 512 tokens · 1 slot" in app.screen.message
            await _press(pilot, app.screen.query_one("#confirm-button", Button))
            await _until(
                lambda: selector.selection == different.key and not selector.disabled
            )
            assert app.screen.focused is selector
            assert [entry.context for entry in repository.load().history] == [different]
            assert repository.load().selected == a
            assert not use.child_group_gone()


@pytest.mark.asyncio
async def test_explicit_qualification_cancel_failure_and_retry(tmp_path, monkeypatch):
    from tldw_chatbook.Event_Handlers.LLM_Management_Events import llamacpp_runtime_qualification as backend

    repository = RuntimeRepository(tmp_path / "runtimes")
    ref = _custom(repository, tmp_path / "server-a", body=b"server a")
    repository.select_next(ref, expected_revision=repository.load().revision)
    context = QualificationContext(model_sha256="a" * 64, settings_sha256="1" * 64)
    previous = QualificationContext(model_sha256="b" * 64, settings_sha256="2" * 64)
    entered = asyncio.Event()
    stopped = asyncio.Event()
    attempts = []

    async def inference(
        _app,
        claim,
        owner,
        target,
        repo,
        *,
        expected_revision,
        credential,
        is_current,
        submission,
    ):
        assert owner.is_current(target) and is_current()
        assert credential is None and claim._runtime_ref == ref
        attempts.append(target)
        if len(attempts) == 1:
            entered.set()
            try:
                await asyncio.Future()
            finally:
                assert not is_current()
                stopped.set()
        if len(attempts) == 2:
            raise RuntimeRegistryError("The server returned no completion.")
        return await asyncio.to_thread(
            repo.record_qualified,
            _receipt(use, context, "b101", context_tokens=512, slots=1),
            expected_revision=expected_revision,
            is_current=is_current,
            publication_scope=submission.publish,
        )

    monkeypatch.setattr(backend, "qualify_running_runtime", inference)

    class Harness(App):
        def compose(self):
            with VerticalScroll():
                yield LlamaCppSetupView(
                    self,
                    repository=LlamaCppProfileRepository(tmp_path / "profiles.json"),
                    executable_path=lambda: "",
                    runtime_repository=repository,
                )

    with _live_runtime(repository, ref) as use:
        repository.record_qualified(
            _receipt(use, previous, "b101", context_tokens=1024, slots=1),
            expected_revision=repository.load().revision,
        )
        app = Harness()
        app._llm_server_lifecycle_lock = RLock()
        app._llm_server_launch_claims = {}
        app.llamacpp_server_process = None
        claim = reserve_server_launch(app, "llamacpp")
        claim._runtime_ref = ref
        claim._connection_url = "http://127.0.0.1:8181"
        claim._qualification_launch = object()
        claim._runtime_resources = SimpleNamespace(runtime=use)
        app.llamacpp_server_process = SimpleNamespace(poll=lambda: None)
        async with app.run_test(size=(80, 24)) as pilot:
            view = pilot.app.query_one(LlamaCppSetupView)
            request = view.owner.begin(
                claim._connection_url,
                runtime_owner="lab_process",
                live_check=lambda: not claim.cancel_event.is_set(),
            )
            assert view.owner.accept(
                LlamaCppProbeResult(
                    request, "ready", (SERVED_MODEL_NAME,), SERVED_MODEL_NAME
                )
            )
            view.refresh_state()
            qualify = view.query_one("#llamacpp-qualify", Button)
            cancel = view.query_one("#llamacpp-qualify-cancel", Button)
            status = view.query_one("#llamacpp-qualification-status", Static)
            await _until(lambda: not qualify.disabled)
            assert not attempts
            await _press(pilot, qualify)
            await _until(entered.is_set)
            assert qualify.disabled and cancel.display and not cancel.disabled
            await _press(pilot, cancel)
            await _until(stopped.is_set)
            assert "cancelled" in str(status.renderable).casefold()
            assert app.screen.focused is qualify
            assert [entry.context for entry in repository.load().history] == [previous]

            await _until(lambda: not qualify.has_class("-active"))
            await _press(pilot, qualify)
            await _until(lambda: "no completion" in str(status.renderable))
            assert [entry.context for entry in repository.load().history] == [previous]

            await _until(lambda: not qualify.has_class("-active"))
            await _press(pilot, qualify)
            await _until(lambda: "Model response verified" in str(status.renderable))
            entries = repository.load().history
            assert any(
                entry.context == context and entry.receipts[0].ref == ref
                for entry in entries
            )
            assert "CPU · 512 tokens · 1 slot" in str(status.renderable)
            assert (
                view.query_one("#llamacpp-runtime-context", Select).selection
                == context.key
            )
            assert not view.query_one("#llamacpp-use-console", Button).disabled
