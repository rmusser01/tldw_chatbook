"""Mounted llama.cpp Lab coverage for explicit projector source choices."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event

import pytest
from textual.widgets import Button, Collapsible, Input, Select, Static

from Tests.app_module_patches import set_app_global
from Tests.Model_Artifacts.gguf_test_helpers import BOOL, MetadataFixture, make_gguf
from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.config import get_cli_setting
from tldw_chatbook.Constants import TAB_CHAT, TAB_LLM
from tldw_chatbook.Event_Handlers.LLM_Management_Events import llm_management_events
from tldw_chatbook.Event_Handlers.LLM_Management_Events.llamacpp_projector_sources import (
    ProjectorMode,
    projector_choices,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
    current_server_claim,
)
from tldw_chatbook.LLM_Management.llamacpp_launch_preview import (
    LlamaCppLaunchValidationError,
)
from tldw_chatbook.Model_Artifacts import ModelArtifactService
from tldw_chatbook.UI import LLM_Management_Window as window_module
from tldw_chatbook.UI.LLM_Management import llamacpp_projector_controls as picker_module
from tldw_chatbook.UI.LLM_Management_Window import LLMManagementWindow
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Screens import llm_screen
from tldw_chatbook.Widgets.enhanced_file_picker import (
    EnhancedDirectoryNavigation,
    EnhancedFileOpen,
)

pytestmark = pytest.mark.bootstrap_profile


def _projector(path: Path, name: str) -> Path:
    path.write_bytes(
        make_gguf(
            architecture="clip",
            name=name,
            extra_metadata=(MetadataFixture("clip.has_vision_encoder", BOOL, True),),
        )
    )
    return path


@pytest.fixture
def sources(tmp_path, monkeypatch):
    service = ModelArtifactService(tmp_path / "models")
    model_paths = []
    model_refs = []
    for number in range(2):
        model = tmp_path / f"model-{number}.gguf"
        model.write_bytes(make_gguf(architecture="llama", name=f"Model {number}"))
        reference = service.import_local_gguf(model).reference
        service.activate(reference)
        model_paths.append(model)
        model_refs.append(reference)

    def no_splash(section, key=None, default=None):
        if section == "splash_screen" and key == "enabled":
            return False
        return get_cli_setting(section, key, default)

    async def probe_down(*_args, **_kwargs):
        return False

    monkeypatch.setattr(window_module, "managed_service", lambda: service)
    monkeypatch.setattr(llm_management_events, "managed_service", lambda: service)
    set_app_global(monkeypatch, "get_cli_setting", no_splash)
    monkeypatch.setattr(llm_screen, "_probe_local_server", probe_down)
    return service, model_paths, model_refs


async def _until(predicate, message="Lab update did not arrive"):
    try:
        async with asyncio.timeout(15):
            while not predicate():  # noqa: ASYNC110 - wait for normal mounted owner callbacks
                await asyncio.sleep(0.04)
    except TimeoutError:
        pytest.fail(message)


async def _open_lab_panel(app):
    await app.handle_screen_navigation(NavigateToScreen(TAB_LLM))
    await _until(lambda: bool(app.screen.query("#llamacpp-projector-status")))
    window = app.screen.query_one(LLMManagementWindow)
    panel = window.query_one("#llamacpp-projector", Collapsible)
    await _until(
        lambda: (
            panel.is_mounted
            and panel.screen is app.screen
            and all(node.display for node in panel.ancestors_with_self)
        ),
        "Projector picker never became visible",
    )
    panel.collapsed = False
    return window, panel


@asynccontextmanager
async def _lab(*, size=(100, 36)):
    app = _build_test_app()
    async with app.run_test(size=size) as pilot:
        await _until(lambda: app._ui_ready)
        window, panel = await _open_lab_panel(app)
        yield app, pilot, window, panel


def _status(panel):
    return str(panel.query_one("#llamacpp-projector-status", Static).renderable)


def _draft(window):
    # Normal Start uses the same source snapshot and picker seam.
    return window.llamacpp_projector_draft(window.gguf_source_snapshot("llamacpp"))


async def _choose_model(window, *, reference=None, path=None):
    mode = window.query_one("#llamacpp-gguf-source-mode", Select)
    if reference is not None:
        select = window.query_one("#llamacpp-gguf-managed-select", Select)
        await _until(lambda: not select.disabled)
        mode.value = "managed"
        select.value = reference
        await _until(lambda: window._selected_llamacpp_managed_ref() == reference)
    else:
        mode.value = "external"
        window.query_one("#llamacpp-model-path", Input).value = str(path)
        await _until(
            lambda: (
                window._llamacpp_projector_controls()._model
                == window._llamacpp_projector_model()
                and window.gguf_source_snapshot("llamacpp").external_path == path
            )
        )


async def _select_first_projector(app, pilot, managed):
    managed.focus()
    managed.scroll_visible(animate=False, immediate=True, force=True)
    await _until(lambda: managed.has_focus)
    await _until(lambda: managed in app.screen._compositor.visible_widgets)
    await pilot.press("enter", "down", "enter")


@pytest.mark.asyncio
async def test_import_and_keyboard_pick_exact_managed_projector(sources, tmp_path):
    service, _model_paths, (first, second) = sources
    private = _projector(tmp_path / "private-import.gguf", "Projector")
    async with _lab(size=(80, 24)) as (app, pilot, window, panel):
        await _choose_model(window, reference=first)
        managed = panel.query_one("#llamacpp-projector-managed", Select)
        assert _draft(window) == (None, None)

        panel.query_one("#llamacpp-projector-path", Input).value = str(private)
        import_button = panel.query_one("#llamacpp-projector-import", Button)
        await _until(lambda: not import_button.disabled)
        import_button.press()
        await _until(
            lambda: "Projector imported" in _status(panel) and not managed.disabled,
            "Managed import or picker refresh never completed",
        )
        ref = projector_choices(None, service.list_installed())[0].reference
        assert managed.selection is None
        assert _draft(window) == (None, None)

        await _select_first_projector(app, pilot, managed)
        await _until(
            lambda: "Managed projector" in _status(panel),
            f"Keyboard did not pick the imported projector. {_status(panel)}",
        )
        projector, model_stamp = _draft(window)
        assert projector.mode is ProjectorMode.MANAGED
        assert projector.managed_ref == ref and model_stamp is None
        assert "Manual pairing" in _status(panel)
        assert str(private) not in _status(panel)
        preview = window.llamacpp_launch_options().preview
        assert "--mmproj <projector>" in preview and str(private) not in preview

        alternative_path = _projector(tmp_path / "alternate.gguf", "Another projector")
        alternative = service.import_local_projector(alternative_path).reference
        refresh = panel.query_one("#llamacpp-projector-refresh", Button)
        await _until(lambda: not refresh.disabled)
        refresh.press()
        await _until(lambda: alternative in managed._legal_values)
        managed.value = alternative
        with pytest.raises(LlamaCppLaunchValidationError, match="finish"):
            _draft(window)
        await _until(lambda: "Another projector" in _status(panel))
        assert _draft(window)[0].managed_ref == alternative

        await _choose_model(window, reference=second)
        await _until(lambda: managed.selection is None)
        assert _draft(window) == (None, None)
        await _choose_model(window, reference=first)
        assert _draft(window) == (None, None)

        await _until(lambda: ref in managed._legal_values and not managed.disabled)
        managed.value = ref
        await _until(lambda: "Managed projector" in _status(panel))
        service.delete(ref)
        await _until(lambda: "changed or is unavailable" in _status(panel))
        with pytest.raises(LlamaCppLaunchValidationError, match="clear"):
            _draft(window)
        panel.query_one("#llamacpp-projector-clear", Button).press()
        await _until(lambda: "Unset" in _status(panel))
        assert _draft(window) == (None, None)
        assert {
            choice.reference
            for choice in projector_choices(None, service.list_installed())
        } == {
            alternative,
        }
        assert private.is_file()
        assert current_server_claim(app, "llamacpp") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("browse_input", ["filename", "path_bar"])
async def test_external_projector_is_session_local_and_checks_closed_details(
    sources, tmp_path, browse_input
):
    _service, (model, _), _model_refs = sources
    private = _projector(tmp_path / "selected privately.gguf", "First")
    async with _lab() as (app, pilot, window, panel):
        await _choose_model(window, path=model)
        browse = panel.query_one("#llamacpp-projector-browse", Button)
        await _until(lambda: not browse.disabled)
        browse.press()
        await _until(
            lambda: (
                isinstance(app.screen, EnhancedFileOpen)
                and app.screen.is_mounted
                and bool(app.screen.query(EnhancedDirectoryNavigation))
            )
        )
        await pilot.pause()
        picker = app.screen
        assert picker._remember_location is False
        link = private.with_name("symlink.gguf")
        link.symlink_to(private)
        if browse_input == "path_bar":
            picker.action_focus_path_input()
            await pilot.pause()
            filename = picker.query_one("#path-input", Input)
        else:
            filename = picker.query_one("#filename-input", Input)
        filename.value = str(link)
        filename.focus()
        await pilot.press("enter")
        await _until(lambda: app.screen is panel.screen)
        await _until(lambda: "unavailable or invalid" in _status(panel))
        with pytest.raises(LlamaCppLaunchValidationError, match="clear"):
            _draft(window)
        path = panel.query_one("#llamacpp-projector-path", Input)
        path.value = str(private)
        path.focus()
        await pilot.press("enter")
        await _until(lambda: "External GGUF selected" in _status(panel))
        accepted, stamp = _draft(window)
        assert accepted.mode is ProjectorMode.EXTERNAL
        assert accepted.external_path == private.resolve() and stamp is not None
        assert str(private) not in _status(panel)

        await app.handle_screen_navigation(NavigateToScreen(TAB_CHAT))
        assert not app.screen.query("#llamacpp-projector")
        window, panel = await _open_lab_panel(app)
        await _until(lambda: "External GGUF selected" in _status(panel))
        assert _draft(window) == (accepted, stamp)
        assert window.query_one("#llamacpp-model-details", Collapsible).collapsed

        model.write_bytes(make_gguf(architecture="llama", name="Replacement model"))
        await _until(lambda: "changed or is unavailable" in _status(panel))
        with pytest.raises(LlamaCppLaunchValidationError, match="clear"):
            _draft(window)

        path = panel.query_one("#llamacpp-projector-path", Input)
        path.value = str(private)
        use = panel.query_one("#llamacpp-projector-use-external", Button)
        await _until(lambda: not use.disabled)
        use.press()
        await _until(lambda: "External GGUF selected" in _status(panel))
        assert _draft(window)[1] != stamp
        replacement = _projector(private.with_name("replacement.gguf"), "Second")
        replacement.replace(private)
        await _until(lambda: "changed or is unavailable" in _status(panel))
        with pytest.raises(LlamaCppLaunchValidationError, match="clear"):
            _draft(window)

        await pilot.pause()
        panel.query_one("#llamacpp-projector-clear", Button).press()
        await _until(lambda: "Unset" in _status(panel))
        assert _draft(window) == (None, None) and private.is_file()

    async with _lab() as (app, _pilot, window, panel):
        await _choose_model(window, path=model)
        assert panel.query_one("#llamacpp-projector-path", Input).value == ""
        assert _draft(window) == (None, None)
        assert getattr(app, "_llamacpp_projector_draft", None) is None


@pytest.mark.asyncio
async def test_stale_projector_inspection_and_raw_conflicts_cannot_start(
    sources, tmp_path, monkeypatch
):
    _service, (first, second), _model_refs = sources
    private = _projector(tmp_path / "private-projector.gguf", "Projector")
    entered, release = Event(), Event()
    observe = picker_module.observe_external_projector
    starts = []

    def slow_observe(path, service):
        entered.set()
        assert release.wait(10)
        return observe(path, service)

    monkeypatch.setattr(picker_module, "observe_external_projector", slow_observe)
    monkeypatch.setattr(
        llm_management_events,
        "run_llamacpp_server_worker",
        lambda *args, **kwargs: starts.append((args, kwargs)),
    )
    async with _lab() as (app, pilot, window, panel):
        await _choose_model(window, path=first)
        path = panel.query_one("#llamacpp-projector-path", Input)
        use = panel.query_one("#llamacpp-projector-use-external", Button)
        path.value = str(private)
        await _until(lambda: not use.disabled)
        use.press()
        try:
            assert await asyncio.to_thread(entered.wait, 8)
            await _choose_model(window, path=second)
            await _until(
                lambda: path.value == "", "Old projector input survived source change"
            )
        finally:
            release.set()
        await _until(
            lambda: (
                not tuple(
                    worker
                    for worker in panel.workers
                    if worker.group == "llamacpp-projector-choice" and worker.is_running
                )
            ),
            "Stale projector inspection did not settle",
        )
        assert _draft(window) == (None, None)

        path.value = str(private)
        await _until(
            lambda: not use.disabled and not use.has_class("-active"),
            "Replacement projector action unavailable",
        )
        use.press()
        await _until(
            lambda: "External GGUF selected" in _status(panel),
            "Replacement projector did not settle",
        )
        expert = window.query_one("#llamacpp-additional-args", Input)
        expert.value = "--mmproj-url https://example.invalid/proj.gguf"
        with pytest.raises(LlamaCppLaunchValidationError, match="conflict"):
            window.llamacpp_launch_options()

        executable = tmp_path / "server"
        executable.touch()
        window.query_one("#llamacpp-exec-path", Input).value = str(executable)
        start = window.query_one("#llamacpp-start-server-button", Button)
        start.press()
        await pilot.pause()
        assert starts == [] and current_server_claim(app, "llamacpp") is None
