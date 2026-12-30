"""TASK-54907: restarting an exclusive worker while it replaces widgets.

The restart cancels the worker. Inside a bare removal that also cancels the
message pumps of the widgets being removed, and when one of them still waits
for its own children, the app's message loop ends with it: the app closes.
Each test holds such a child in its exit, repeats the user's action, lets go,
and expects the second action's result on a running app.
"""

import asyncio
import struct
from functools import partial

import pytest
from textual.app import App
from textual.containers import Vertical
from textual.widgets import Button, DataTable, Input, Select, Static

from Tests.UI.consolidated_css import ConsolidatedCSSApp
from Tests.UI import removal_window
from Tests.UI.removal_window import hold_exit
from Tests.UI.test_console_prompt_mixins import (
    WorkbenchHarness,
    ready,
    runtime,  # noqa: F401 - fixture
    seed,
)
from tldw_chatbook.UI.Navigation.surface_swap_guard import replace_children

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

# A whole Settings panel repaints in here, on a busy runner.
until = partial(removal_window.until, timeout=30)


async def interrupt(app: App, removed, first, second, *, ignored_by=None) -> None:
    """Run ``second`` while the removal ``first`` starts is held open.

    It must cancel the worker of ``first``, unless ``ignored_by`` names the
    widget that has to drop it.
    """
    gate = asyncio.Event()
    hold_exit(next(iter(removed.children)), gate)
    first()
    try:
        await until(lambda: not removed._running, "the removal never started")
        running = {w for w in app.workers if w.is_running}
        second()
        if ignored_by is not None:
            handled = asyncio.Event()
            ignored_by.call_next(handled.set)
            await until(handled.is_set, "the second action was never handled")
        else:
            await until(
                lambda: any(w.is_cancelled for w in running),
                "the second action did not cancel the worker",
            )
        await asyncio.sleep(0.05)  # Let the cancel reach the pumps.
    finally:
        gate.set()


def alive(app: App) -> bool:
    return app._task is not None and not app._task.done()


async def settled(app: App) -> None:
    """Wait until every widget has composed; leaving earlier ends in Textual errors."""
    await until(
        lambda: all(widget.is_mounted for widget in app.screen.query("*")),
        "the screen never finished mounting",
    )
    assert alive(app)


async def test_replace_children_mounts_only_the_current_replacement() -> None:
    class Host(App):
        def compose(self):
            with Vertical(id="host"):
                yield Vertical(Static("old"))

    app = Host()
    async with app.run_test():
        host = app.query_one("#host")
        newest = 0

        async def swap() -> None:
            nonlocal newest
            newest += 1
            mine = newest
            await replace_children(
                host,
                Static(str(mine), id="same-id"),
                is_current=lambda: mine == newest,
            )

        def start() -> None:
            app.run_worker(swap(), group="swap", exclusive=True)

        await interrupt(app, host.children[0], start, start)
        await until(
            lambda: [str(c.render()) for c in host.query("Static")] == ["2"],
            "the newer child is not the only one",
        )
        await settled(app)


async def test_closing_the_test_tool_panel_twice_keeps_the_app_open() -> None:
    from Tests.UI.test_mcp_inspector import InspectorApp, _tool
    from tldw_chatbook.UI.MCP_Modules.mcp_inspector import MCPInspector

    app = InspectorApp()
    async with app.run_test(size=(100, 60)) as pilot:
        inspector = app.query_one(MCPInspector)
        await inspector.show_tool(_tool())
        await pilot.pause()
        await pilot.click("#mcp-inspector-test-tool")
        await pilot.pause()
        close = app.query_one("#mcp-inspector-test-close", Button)

        def press() -> None:
            # As it arrives here from the panel, so also one already on its way.
            inspector.post_message(Button.Pressed(close))

        await interrupt(app, app.query_one("#mcp-inspector-test-panel"), press, press)
        await until(
            lambda: (
                not app.query("#mcp-inspector-test-panel")
                and not app.query_one("#mcp-inspector-test-tool").disabled
            ),
            "the panel did not close",
        )
        await settled(app)


async def test_changing_mcp_mode_twice_clears_an_open_test_panel(monkeypatch) -> None:
    from Tests.UI.test_mcp_workbench import ToolTestApp, _select_tools_mode_row
    from tldw_chatbook.UI.MCP_Modules import mcp_workbench
    from tldw_chatbook.UI.MCP_Modules.mcp_workbench import MCPWorkbench

    # Without the built-in tools, the first row is a tool that can be tested.
    monkeypatch.setattr(
        mcp_workbench,
        "get_cli_setting",
        lambda section, key=None, default=None: (
            False if key == "local_tools_enabled" else default
        ),
    )
    app = ToolTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        workbench = app.query_one(MCPWorkbench)
        workbench.set_mode("tools")
        await pilot.pause()
        await until(lambda: any(t.row_count for t in app.query(DataTable)))
        await _select_tools_mode_row(app, pilot, 0)
        await until(lambda: app.query("#mcp-inspector-test-tool"))
        await pilot.pause()
        await pilot.click("#mcp-inspector-test-tool")
        await app.workers.wait_for_complete()
        await pilot.pause()

        await interrupt(
            app,
            app.query_one("#mcp-inspector-test-panel"),
            lambda: workbench.set_mode("permissions"),
            lambda: workbench.set_mode("audit"),
        )
        await until(
            lambda: (
                not app.query("#mcp-inspector-tool > *")
                and not app.query_one("#mcp-inspector-tool").display
            ),
            "the tool details did not close",
        )
        assert workbench.active_mode == "audit"
        await settled(app)


async def test_paging_mixins_twice_shows_one_view(runtime) -> None:  # noqa: F811
    from tldw_chatbook.Widgets.Console.console_prompt_mixins_view import (
        ConsolePromptMixinsView,
    )

    await seed(runtime[1])
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 40)) as pilot:
        app.pilot = pilot
        await ready(app)
        modal = app.modal
        old = modal.query_one(ConsolePromptMixinsView)

        def ask() -> None:
            modal.post_message(ConsolePromptMixinsView.RefreshRequested("", 1))

        await interrupt(app, old, ask, ask)
        body = modal.query_one("#console-prompts-body")
        await until(
            lambda: (
                [type(child) for child in body.children] == [ConsolePromptMixinsView]
                and old not in body.children
                and body.query("#console-mixins-add")
            ),
            "Mix-ins are not shown",
        )
        await settled(app)


async def test_an_older_load_does_not_replace_a_newer_inspect(
    runtime,  # noqa: F811
    monkeypatch,
) -> None:
    from Tests.UI.test_console_prompt_mixins import add
    from tldw_chatbook.Widgets.Console.console_prompt_mixins_view import (
        ConsolePromptMixinsView,
    )
    from tldw_chatbook.Widgets.Prompts.prompt_mixin_editor import PromptMixinEditor

    loading, loaded = asyncio.Event(), asyncio.Event()
    await seed(runtime[1])
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 40)) as pilot:
        app.pilot = pilot
        await ready(app)
        for name in ("Style", "Summary"):
            await add(app, name)
        flow = app.modal._mixin_flow
        load = flow.inspect

        async def load_slowly(intent):
            loading.set()
            await loaded.wait()
            return await load(intent)

        view = app.modal.query_one(ConsolePromptMixinsView)
        rows = view.projection.preferences.entries
        # As Browse opens a saved mix-in: outside the "console-mixins" workers.
        monkeypatch.setattr(flow, "inspect", load_slowly)
        older = app.run_worker(
            app.modal._apply_mixin_intent(view.intent("inspect", rows[0].source))
        )
        await until(loading.is_set, "the older mix-in never loaded")
        monkeypatch.setattr(flow, "inspect", load)
        app.modal.query_one("#console-mixin-inspect-1", Button).press()
        await until(
            lambda: (
                shown_mixin(app) == "Summary"
                and app.modal.query_one(PromptMixinEditor).is_mounted
            ),
            "the newer mix-in never opened",
        )
        loaded.set()
        await older.wait()
        assert shown_mixin(app) == "Summary"
        await settled(app)


def shown_mixin(app: App) -> str | None:
    """The name in the one open mix-in editor."""
    from tldw_chatbook.Widgets.Prompts.prompt_mixin_editor import PromptMixinEditor

    editors = app.modal.query(PromptMixinEditor)
    names = app.modal.query("#mixin-name")
    saves = app.modal.query("#console-mixins-save")
    if len(editors) == len(names) == len(saves) == 1:
        return names.first(Input).value
    return None


async def test_inspecting_two_more_mixins_shows_the_last(runtime) -> None:  # noqa: F811
    from Tests.UI.test_console_prompt_mixins import add
    from tldw_chatbook.Widgets.Prompts.prompt_mixin_editor import PromptMixinEditor

    await seed(runtime[1])
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 40)) as pilot:
        app.pilot = pilot
        await ready(app)
        for name in ("Style", "Summary", "Diagram"):
            await add(app, name)

        def inspect(row: int) -> None:
            app.modal.query_one(f"#console-mixin-inspect-{row}", Button).press()

        inspect(0)
        await ready(app)
        old = app.modal.query_one(PromptMixinEditor)
        await interrupt(app, old, lambda: inspect(1), lambda: inspect(2))
        await until(
            lambda: shown_mixin(app) == "Diagram",
            "the last mix-in is not shown",
        )
        await settled(app)


async def test_inspecting_while_the_editor_still_opens_shows_the_last(
    runtime,  # noqa: F811
    monkeypatch,
) -> None:
    from Tests.UI.test_console_prompt_mixins import add
    from tldw_chatbook.Widgets.Prompts.prompt_mixin_editor import PromptMixinEditor

    opening, opened = asyncio.Event(), asyncio.Event()
    loading, loaded = asyncio.Event(), asyncio.Event()
    await seed(runtime[1])
    app = WorkbenchHarness(runtime)
    async with app.run_test(size=(100, 40)) as pilot:
        app.pilot = pilot
        await ready(app)
        for name in ("Style", "Summary"):
            await add(app, name)

        async def open_slowly(self) -> None:
            opening.set()
            await opened.wait()

        monkeypatch.setattr(PromptMixinEditor, "on_mount", open_slowly, raising=False)
        app.modal.query_one("#console-mixin-inspect-0", Button).press()
        await until(opening.is_set, "the editor never opened")

        flow = app.modal._mixin_flow
        load = flow.inspect

        async def load_slowly(intent):
            loading.set()
            await loaded.wait()
            return await load(intent)

        monkeypatch.setattr(flow, "inspect", load_slowly)
        app.modal.query_one("#console-mixin-inspect-1", Button).press()
        await until(loading.is_set, "the second mix-in never loaded")
        opened.set()
        await until(
            lambda: (
                shown_mixin(app) == "Style"
                and app.modal.query_one(PromptMixinEditor).is_mounted
            ),
            "the first mix-in never opened",
        )
        loaded.set()
        await until(
            lambda: shown_mixin(app) == "Summary", "the last mix-in is not shown"
        )
        await settled(app)


@pytest.mark.parametrize("opened", ["mixins", "edit"])
async def test_opening_twice_from_browse_opens_once(
    runtime,  # noqa: F811
    opened: str,
) -> None:
    from Tests.UI.test_console_prompts_modal import _Harness, _PromptBackend
    from tldw_chatbook.Widgets.Console.console_prompts_browse import (
        ConsolePromptsBrowse,
    )

    app = (
        WorkbenchHarness(runtime, "browse")
        if opened == "mixins"
        else _Harness(_PromptBackend())
    )
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        modal = app.screen
        old = modal.query_one(ConsolePromptsBrowse)

        def ask() -> None:
            modal.post_message(
                ConsolePromptsBrowse.MixinsRequested()
                if opened == "mixins"
                else ConsolePromptsBrowse.ArtifactSelected("prompt-1")
            )

        await interrupt(app, old, ask, ask, ignored_by=modal)
        shown = (
            "#console-mixins-add" if opened == "mixins" else "#console-prompts-editor"
        )
        await until(
            lambda: len(modal.query(shown)) == 1 and old not in modal.query("*"),
            "it did not open",
        )
        assert modal.state.mode_stack == ("browse", opened)
        await settled(app)


async def test_choosing_a_saved_recipe_twice_opens_it_once() -> None:
    from Tests.UI.test_console_prompts_modal import (
        _detail,
        _Harness,
        _ImprovementDriver,
        _PromptBackend,
    )
    from tldw_chatbook.Widgets.Console.console_prompts_browse import (
        ConsolePromptsBrowse,
    )

    backend = _PromptBackend()
    backend.detail_result = _detail(artifact_type="recipe")
    app = _Harness(backend, improvement_kwargs=_ImprovementDriver().kwargs())
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        modal = app.screen
        await modal.enter_mode("recipe")
        modal.query_one("#console-prompts-recipe-saved", Button).press()
        await until(lambda: modal.query(ConsolePromptsBrowse))
        await pilot.pause()
        old = modal.query_one(ConsolePromptsBrowse)

        def choose() -> None:
            modal.post_message(ConsolePromptsBrowse.ArtifactSelected("prompt-1"))

        await interrupt(app, old, choose, choose, ignored_by=modal)
        await until(
            lambda: (
                len(modal.query("#console-prompts-recipe-fill")) == 1
                and old not in modal.query("*")
            ),
            "the Recipe did not open",
        )
        assert modal.state.mode_stack == ("browse", "recipe")
        await settled(app)


async def test_back_while_improve_redraws_returns_to_browse() -> None:
    from Tests.UI.test_console_prompts_modal import (
        _Harness,
        _ImprovementDriver,
        _PromptBackend,
    )
    from tldw_chatbook.Widgets.Console.console_prompts_browse import (
        ConsolePromptsBrowse,
    )

    async def refuse():
        raise ValueError("The Console System prompt changed.")

    app = _Harness(
        _PromptBackend(),
        improvement_kwargs={
            **_ImprovementDriver().kwargs(),
            "activate_improvement_context": refuse,
        },
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        modal = app.screen
        modal.query_one("#console-prompts-improve", Button).press()
        await until(lambda: modal.query("#console-prompts-review-improve"))
        await pilot.pause()

        await interrupt(
            app,
            modal.query_one("#console-prompts-improve-mode"),
            modal.query_one("#console-prompts-review-improve", Button).press,
            modal.action_back,
        )
        body = modal.query_one("#console-prompts-body")
        await until(
            lambda: [type(child) for child in body.children] == [ConsolePromptsBrowse],
            "Browse is not shown",
        )
        assert modal.state.mode_stack == ("browse",)
        await settled(app)


async def test_changing_the_petdex_preview_twice_shows_the_second(monkeypatch) -> None:
    from Tests.UI.test_petdex_import_review import _source
    from tldw_chatbook.Petdex import sources
    from tldw_chatbook.Widgets.Persona_Widgets.petdex_import_review import (
        PetdexImportReviewDialog,
    )

    source = _source()
    monkeypatch.setattr(sources, "read_local_package", lambda path: source)
    dialog = PetdexImportReviewDialog(authority_guard=lambda: True, config={})
    app = ConsolidatedCSSApp()
    async with app.run_test(size=(90, 35)) as pilot:
        await app.push_screen(dialog)
        dialog.query_one("#petdex-source", Input).value = "fixture"
        await dialog._load("petdex-local")
        await dialog._prepare()
        await pilot.pause()
        old = dialog.query_one("#petdex-preview")
        states = [state.name for state in dialog._prepared_states]
        choice = dialog.query_one("#petdex-preview-state", Select)

        def choose(name: str) -> None:
            choice.value = name

        await interrupt(app, old, lambda: choose(states[1]), lambda: choose(states[2]))
        host = dialog.query_one("#petdex-preview-host")
        await until(
            lambda: len(host.children) == 1 and old not in host.children,
            "the preview is blank",
        )
        assert host.children[0]._is_current()
        await settled(app)


async def test_changing_the_buddy_preview_twice_shows_the_second(tmp_path) -> None:
    from Tests.Actor_Packs.test_actor_pack_attribution import services
    from Tests.Character_Chat.test_buddy_conversion import snapshot
    from tldw_chatbook.Character_Chat.buddy_conversion import suggest_buddy_mappings
    from tldw_chatbook.Widgets.Persona_Widgets.buddy_character_review import (
        BuddyCharacterReviewDialog,
    )

    source = snapshot()
    rows = suggest_buddy_mappings(source)
    db, importer, _, _ = services(tmp_path / "profile")
    dialog = BuddyCharacterReviewDialog(
        source,
        rows,
        db=db,
        local_service=importer._local_service,
        profile_root=tmp_path / "profile",
        authority_guard=lambda: True,
        config={"appearance": {"reduce_motion": True}},
    )
    app = ConsolidatedCSSApp()
    try:
        async with app.run_test(size=(90, 40)) as pilot:
            await app.push_screen(dialog)
            await pilot.pause()
            for index, row in enumerate(rows):
                dialog.query_one(f"#buddy-mapping-{index}", Input).value = (
                    "neutral" if row.source_state == "idle" else ""
                )
            await dialog._prepare()
            await pilot.pause()
            old = dialog.query_one("#buddy-expression-preview")
            mode = dialog.query_one("#buddy-preview-mode", Select)
            shown = mode.value
            other = next(v for _, v in mode._options if v not in (shown, Select.NULL))

            def choose(value: str) -> None:
                mode.value = value

            await interrupt(app, old, lambda: choose(other), lambda: choose(shown))
            host = dialog.query_one("#buddy-preview-host")
            await until(
                lambda: len(host.children) == 1 and old not in host.children,
                "the preview is blank",
            )
            assert host.children[0]._is_current()
            await settled(app)
    finally:
        db.close_connection()


@pytest.mark.parametrize("second", ["scan", "setup source"])
async def test_a_package_scan_interrupted_while_it_repaints_keeps_the_panel(
    tmp_path, second: str
) -> None:
    from Tests.UI.test_settings_speech_tts_panel import _PanelHarness

    package = tmp_path / "Supertonic"
    package.mkdir()
    (package / "supertonic-3-orig.gguf").write_bytes(b"GGUF" + struct.pack("<I", 3))
    app = _PanelHarness(configure_provider="audio_cpp")
    async with app.run_test(size=(170, 80)) as pilot:
        app.query_one("#settings-speech-audio_cpp-mode", Select).value = "managed"
        await pilot.pause()
        panel = app.query_one("#panel")
        old = next(child for child in panel.children if child.children)

        def scan() -> None:
            panel._audio_cpp_package_picker_result(package)

        def leave_guided() -> None:
            # The Select's own Changed, as if it had left before the repaint.
            source = app.query_one(
                "#settings-speech-audio_cpp-managed-setup-source", Select
            )
            panel.post_message(Select.Changed(source, "user_json"))

        await interrupt(app, old, scan, scan if second == "scan" else leave_guided)
        await until(
            lambda: (
                old not in panel.children
                and app.query("#settings-speech-audio-cpp-guided-add-package")
            ),
            "the Speech settings are blank",
        )
        await app.workers.wait_for_complete()
        assert [p.public_model_id for p in panel._audio_cpp_guided_packages()] == [
            "supertonic-3-orig"
        ]
        await settled(app)


@pytest.mark.parametrize("restored", ["defaults", "earlier draft"])
async def test_a_scan_for_a_replaced_draft_reports_nothing(
    tmp_path, monkeypatch, restored: str
) -> None:
    from Tests.UI.test_settings_speech_tts_panel import _PanelHarness
    from tldw_chatbook.Widgets.Settings_Widgets import speech_tts_settings_panel

    started, release = asyncio.Event(), asyncio.Event()

    async def failing_scan(path, *, request_revision):
        started.set()
        await release.wait()
        raise OSError

    monkeypatch.setattr(
        speech_tts_settings_panel, "scan_audio_cpp_package_root_async", failing_scan
    )
    app = _PanelHarness(configure_provider="audio_cpp")
    async with app.run_test(size=(170, 80)) as pilot:
        app.query_one("#settings-speech-audio_cpp-mode", Select).value = "managed"
        await pilot.pause()
        panel = app.query_one("#panel")
        draft = panel.capture_draft_snapshot()
        panel._audio_cpp_package_picker_result(tmp_path)
        await until(started.is_set, "the scan never started")
        scan = next(w for w in app.workers if w.name == "_scan_audio_cpp_package")
        if restored == "defaults":
            app.query_one("#settings-speech-restore-defaults", Button).press()
        else:
            panel.restore_draft_snapshot(draft, result_text="Draft restored.")
        await until(lambda: "restored" in panel.result_text, "nothing was restored")
        release.set()
        await until(lambda: scan.is_finished, "the scan never ended")
        assert "could not be reviewed" not in panel.result_text
        await settled(app)
