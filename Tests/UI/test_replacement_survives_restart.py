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
from textual.widgets import Button, Input, Select, Static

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


async def interrupt(app: App, removed, first, second) -> None:
    """Run ``second`` while the removal ``first`` starts is held open."""
    gate = asyncio.Event()
    hold_exit(next(iter(removed.children)), gate)
    first()
    try:
        await until(lambda: not removed._running, "the removal never started")
        running = {w for w in app.workers if w.is_running}
        second()
        await until(
            lambda: any(w.is_cancelled for w in running),
            "the second action did not restart the worker",
        )
        await asyncio.sleep(0.05)  # Let the cancel reach the pumps.
    finally:
        gate.set()


def alive(app: App) -> bool:
    return app._task is not None and not app._task.done()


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
        assert alive(app)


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
        assert alive(app)


@pytest.mark.parametrize("opening", [False, True])
async def test_mixins_restarted_mid_replacement_show_one_view(
    runtime,  # noqa: F811
    opening: bool,
) -> None:
    from tldw_chatbook.Widgets.Console.console_prompt_mixins_view import (
        ConsolePromptMixinsView,
    )
    from tldw_chatbook.Widgets.Console.console_prompts_browse import (
        ConsolePromptsBrowse,
    )

    await seed(runtime[1])
    app = WorkbenchHarness(runtime, "browse" if opening else "mixins")
    async with app.run_test(size=(100, 40)) as pilot:
        app.pilot = pilot
        if opening:
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
        else:
            await ready(app)
        modal = app.modal
        old = modal.query_one(
            ConsolePromptsBrowse if opening else ConsolePromptMixinsView
        )

        def ask() -> None:
            modal.post_message(
                ConsolePromptsBrowse.MixinsRequested()
                if opening
                else ConsolePromptMixinsView.RefreshRequested("", 1)
            )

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
        assert alive(app)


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
        assert alive(app)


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
            assert alive(app)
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
        assert alive(app)
