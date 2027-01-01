"""Exercise the pinned control in the actual status row and bundled stylesheet."""

import asyncio
import threading
from types import SimpleNamespace as NS

import pytest
from textual.app import App
from textual.worker_manager import WorkerManager

from Tests.UI.consolidated_css import BUNDLED_STYLESHEET
from Tests.UI.test_console_status_chips import _state
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_effective_access import AccessView, RunAccess
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.Widgets.Console import console_access
from tldw_chatbook.Widgets.Console.console_access import (
    ConsoleAccessButton,
    ConsoleAccessModal,
)
from tldw_chatbook.Widgets.Console.console_status_chips import ConsoleStatusChips

pytestmark = pytest.mark.bootstrap_profile


class AccessController(NS):
    access_request_for = ConsoleChatController.access_request_for


class AccessApp(App):
    CSS_PATH = str(BUNDLED_STYLESHEET)

    def compose(self):
        self.app_instance = self
        self.destinations = []
        self.profile = "Research"
        self.raw_cli_runtime = NS(
            armed=False, permitted=True, model_session_granted=lambda _: False
        )
        self.unified_mcp_service = NS(
            get_kill_switch=lambda: False,
            list_session_approvals=lambda **kw: [("repo", "read")],
        )
        self.workspace_registry_service = NS(
            list_runtime_bindings=lambda _: [],
            get_workspace=lambda ws: NS(
                assistant_defaults=NS(
                    tool_policy_profile_id=self.profile if ws == "one" else "Other"
                )
            ),
        )
        sessions = [
            NS(
                id=name,
                workspace_id=name,
                assistant_kind="generic",
                project_instruction_state=NS(project_instructions_enabled=False),
            )
            for name in ("one", "two")
        ]
        self._console_chat_store = NS(
            active_session_id="one",
            active_session_epoch=lambda: 0,
            sessions=lambda: sessions,
        )
        self._console_chat_controller = AccessController(
            _run_access={},
            _chat_create_session_grants={},
            _agent_runtime_enabled=True,
            _agent_bridge=object(),
        )
        self.access = ConsoleAccessButton(self)
        yield ConsoleStatusChips(
            _state(), id="console-status-chips", access_button=self.access
        )

    def on_navigate_to_screen(self, event: NavigateToScreen):
        self.destinations.append(event.screen_context)


async def wait_for(pilot, condition):
    async with asyncio.timeout(5):
        while not condition():
            await pilot.pause(0.05)


@pytest.mark.asyncio
async def test_pinned_access_keyboard_comparison_and_settings(monkeypatch):
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_effective_access._local_enabled", lambda: True
    )
    app = AccessApp()
    async with app.run_test(size=(120, 32)) as pilot:
        button = app.access
        await wait_for(pilot, lambda: "Research" in str(button.label))
        # The new label's layout lands on a later refresh.
        await wait_for(
            pilot, lambda: button.content_region.width >= len(str(button.label))
        )
        assert button.region.height == 1
        before = button.region.x
        app.query_one("#console-status-chip-scroll").scroll_end(animate=False)
        await pilot.pause()
        assert button.region.x == before
        app._console_chat_controller._run_access["one"] = RunAccess(
            "Research", (), False, False
        )
        app.profile = "Writer"
        await wait_for(pilot, lambda: "Changes next run" in str(button.label))
        app.query_one("#console-status-text").focus()
        await pilot.press("shift+tab")
        assert app.focused is button
        await pilot.press("enter")
        modal = app.screen
        assert isinstance(modal, ConsoleAccessModal)
        assert "Revoke" in str(modal.query_one("#access-details").render())
        modal.query_one("#access-compare").focus()
        await pilot.press("enter")
        changes = modal.query_one("#access-changes")
        assert changes.display and "Writer" in str(changes.render())
        app.profile = "Research"
        await wait_for(pilot, lambda: not changes.display)
        assert not modal.query_one("#access-compare").display
        await pilot.press("escape")
        await pilot.pause()
        assert app.focused is button
        await pilot.press("enter")
        for _ in range(6):
            if app.focused is app.screen.query_one("#access-tools"):
                break
            await pilot.press("tab")
        assert app.focused is app.screen.query_one("#access-tools")
        await pilot.press("enter")
        assert app.destinations == [{"category": "tools", "mode": "permissions"}]


@pytest.mark.asyncio
async def test_long_profile_leaves_room_for_the_blocked_run_after_access_refresh(
    monkeypatch,
):
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_effective_access._local_enabled", lambda: False
    )
    app = AccessApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await wait_for(pilot, lambda: "Research" in str(app.access.label))
        strip = app.query_one(ConsoleStatusChips)
        strip.sync_run_chip(True, "Blocked — Library timeout")
        app.profile = "ws-received-failed-commit-no-stop-before"
        await wait_for(pilot, lambda: app.profile in str(app.access.label))
        await pilot.pause()
        line = strip.query_one("#console-status-text")
        viewport = strip.query_one("#console-status-chip-scroll")
        end = next(end for name, _, end in line.segment_spans if name == "run")
        assert end <= viewport.content_region.width
        assert "scratch" in str(app.access.label) and "off" in str(app.access.label)
        strip.sync_run_chip(False, "")
        await pilot.pause()
        assert "private scratch only" in str(app.access.label)


@pytest.mark.asyncio
async def test_new_stop_reveals_clear_after_paging_and_access_refresh():
    app = AccessApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await wait_for(pilot, lambda: "Research" in str(app.access.label))
        strip = app.query_one(ConsoleStatusChips)
        viewport = strip.query_one("#console-status-chip-scroll")
        await pilot.pause()
        viewport.scroll_to(x=viewport.max_scroll_x, animate=False, immediate=True)
        await pilot.pause()
        assert viewport.scroll_x > 0
        strip.sync_state(_state(emergency_stop_held=True))
        app.profile = "Another long workspace profile"
        await wait_for(pilot, lambda: "Ano" in str(app.access.label))
        await pilot.pause()
        line = strip.query_one("#console-status-text")
        end = next(end for name, _, end in line.segment_spans if name == "estop-clear")
        assert viewport.scroll_x == 0
        assert end <= viewport.content_region.width
        strip.sync_state(_state())
        await pilot.pause()
        assert app.profile in str(app.access.label)


@pytest.mark.asyncio
async def test_an_access_refresh_never_moves_clear_away_from_the_pointer(monkeypatch):
    """TASK-54461: the first read used to push Clear 37 columns right."""
    release = threading.Event()
    read = console_access.read_access

    def held_read(*args, **kwargs):
        release.wait(5)
        return read(*args, **kwargs)

    monkeypatch.setattr(console_access, "read_access", held_read)

    class ClearApp(AccessApp):
        clears = 0

        def on_console_emergency_stop_chip_clear_requested(self) -> None:
            self.clears += 1

    app = ClearApp()
    async with app.run_test(size=(160, 24)) as pilot:
        try:
            strip = app.query_one(ConsoleStatusChips)
            line = strip.query_one("#console-status-text")
            strip.sync_state(_state(emergency_stop_held=True))
            # Aim once the hold's line is laid out, not one pause later.
            await wait_for(
                pilot, lambda: line.region.width == line.segment_spans[-1][2]
            )
            clear = next(s for n, s, _ in line.segment_spans if n == "estop-clear")
            aim = (line.region.x + clear + 1, line.region.y)
            assert str(app.access.label) == "Access · unavailable"
        finally:
            release.set()
        await wait_for(pilot, lambda: "Research" in str(app.access.label))
        # The new label's layout lands on a later refresh.
        await wait_for(
            pilot,
            lambda: app.access.content_region.width >= len(str(app.access.label)),
        )
        await pilot.click(offset=aim)
        assert app.clears == 1
        viewport = strip.query_one("#console-status-chip-scroll")
        assert not viewport.region.overlaps(app.access.region)
        assert app.access.region.right <= strip.region.right
        # Off again: Access is back in front of the line.
        strip.sync_state(_state())
        await wait_for(pilot, lambda: app.access.region.x < line.region.x)


@pytest.mark.asyncio
async def test_a_strip_opened_during_a_hold_lays_clear_out_in_its_final_place(
    monkeypatch,
):
    """Access was docked by the first refresh, so the first layout had it in front."""
    held = _state(emergency_stop_held=True)
    monkeypatch.setitem(globals(), "_state", lambda: held)
    first_layout = []
    resized = ConsoleStatusChips.on_resize

    def on_resize(strip, event):
        line = strip.query_one("#console-status-text")
        first_layout.append((strip.access_button.region.x, line.region.x))
        resized(strip, event)

    monkeypatch.setattr(ConsoleStatusChips, "on_resize", on_resize)
    app = AccessApp()
    async with app.run_test(size=(160, 24)) as pilot:
        await wait_for(pilot, lambda: first_layout)
        await pilot.pause()
        access_x, line_x = first_layout[0]
        assert access_x > line_x
        assert app.query_one("#console-status-text").region.x == line_x


@pytest.mark.asyncio
async def test_switch_chat_and_live_warnings():
    app = AccessApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await wait_for(pilot, lambda: "Research" in str(app.access.label))
        app._console_chat_store.active_session_id = "two"
        app.raw_cli_runtime.armed = True
        app.unified_mcp_service.get_kill_switch = lambda: True
        await wait_for(pilot, lambda: "Other" in str(app.access.label))
        await pilot.pause()
        label = str(app.access.label)
        assert "armed" in label and "off" in label and "Research" not in label
        assert app.access.content_region.width >= len(label)
        assert app.query_one("#console-status-chip-scroll").region.width > 0


@pytest.mark.asyncio
async def test_stale_result_cannot_overwrite_a_new_chat(monkeypatch):
    import threading
    from tldw_chatbook.Widgets.Console import console_access

    app = AccessApp()
    started, release = threading.Event(), threading.Event()
    original = console_access.read_access

    def read(owner, request, **kwargs):
        if request.session_id == "one":
            started.set()
            release.wait(5)
        return original(owner, request, **kwargs)

    monkeypatch.setattr(console_access, "read_access", read)
    async with app.run_test(size=(80, 24)) as pilot:
        try:
            await wait_for(pilot, started.is_set)
            app._console_chat_store.active_session_id = "two"
            app.access.selection_changed()
            assert "Research" not in str(app.access.label)
        finally:
            release.set()
        await wait_for(pilot, lambda: "Other" in str(app.access.label))
        assert "Research" not in str(app.access.label)


@pytest.mark.asyncio
async def test_narrow_warning_and_next_run_fit_and_expand_on_resize():
    app = AccessApp()
    async with app.run_test(size=(80, 24)) as pilot:
        app._console_chat_controller._run_access["one"] = RunAccess(
            "Long Research Profile", (), False, False
        )
        app.raw_cli_runtime.armed = True
        app.unified_mcp_service.get_kill_switch = lambda: True
        await wait_for(pilot, lambda: "armed" in str(app.access.label))
        await pilot.pause()
        label = str(app.access.label)
        assert "off" in label and "Changes next run" in label
        assert app.access.content_region.width >= len(label) + 2
        await pilot.resize_terminal(160, 40)
        await pilot.pause()
        assert "Long Research Profile" in str(app.access.label)


@pytest.mark.asyncio
@pytest.mark.parametrize("category", ["tool-profiles", "privacy-security"])
async def test_access_management_destinations(category):
    app = AccessApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await wait_for(pilot, lambda: "Research" in str(app.access.label))
        app.access.focus()
        await pilot.press("enter")
        for key in ("tools", "tool-profiles", "privacy-security", "close"):
            item = app.screen.query_one("#access-" + key)
            assert (
                item.region.width
                and item.region.right <= 80
                and item.region.bottom <= 24
            )
        app.screen.query_one("#access-" + category).focus()
        await pilot.press("enter")
        assert app.destinations == [{"category": category}]


@pytest.mark.asyncio
async def test_request_tools_follow_live_admission_and_ignore_late_updates():
    from tldw_chatbook.Chat.console_effective_access import bind_request_tools

    app = AccessApp()
    async with app.run_test(size=(100, 30)) as pilot:
        runs = app._console_chat_controller._run_access
        loop = asyncio.get_running_loop()
        runs["one"] = RunAccess("Research", (), False, False)
        publish = bind_request_tools(loop, runs, "one")
        await asyncio.to_thread(publish, (), ())
        app.access.focus()
        await pilot.press("enter")
        modal = app.screen
        await wait_for(pilot, lambda: "No tools offered" in modal.view.details)
        publish(("find_tools", "load_tools"), ("read",))
        await wait_for(pilot, lambda: "Catalog tools · read" in modal.view.details)
        assert "Latest main request" in modal.view.details
        assert "Runtime tools · find_tools, load_tools" in modal.view.details
        assert "permissions still apply" in modal.view.details
        publish(("spawn_subagent",), ("write",))
        await wait_for(pilot, lambda: "Catalog tools · write" in modal.view.details)
        assert "find_tools" not in modal.view.details
        app._console_chat_store.active_session_id = "two"
        await wait_for(pilot, lambda: "selected on send" in modal.view.details)
        assert "spawn_subagent" not in modal.view.details
        runs["one"] = RunAccess("Research", (), False, False)
        publish((), ("stale",))
        await pilot.pause()
        assert runs["one"].offered is None
        app._console_chat_store.active_session_id = "one"
        current = bind_request_tools(loop, runs, "one")
        current((), ("updated",))
        await wait_for(pilot, lambda: "Catalog tools · updated" in modal.view.details)
        del runs["one"]
        current((), ("late",))
        await wait_for(pilot, lambda: "selected on send" in modal.view.details)
        assert "updated" not in modal.view.details
        assert "one" not in runs


@pytest.mark.parametrize("kind, enabled", [("character", False), ("generic", None)])
def test_character_chat_has_no_tools_before_the_controller_exists(kind, enabled):
    session = NS(
        id="one",
        workspace_id="one",
        assistant_kind=kind,
        project_instruction_state=None,
    )
    screen = NS(
        _console_chat_controller=None,
        _console_chat_store=NS(
            active_session_id="one",
            active_session_epoch=lambda: 0,
            sessions=lambda: [session],
        ),
    )
    request = ConsoleAccessButton._selection(NS(owner_screen=screen))
    assert request.agent_enabled is enabled


@pytest.mark.asyncio
async def test_update_arriving_while_the_dialog_opens_is_shown():
    class Opening(ConsoleAccessModal):
        def compose(self):
            yield from super().compose()
            self.update_view(AccessView("New", "New details", "New changes"))
            assert not self.is_mounted

    app = App()
    async with app.run_test() as pilot:
        modal = Opening(AccessView("Old", "Old details"))
        app.push_screen(modal)
        await wait_for(
            pilot,
            lambda: modal.is_mounted
            and "New details" in str(modal.query_one("#access-details").render()),
        )
        assert modal.query_one("#access-compare").display


@pytest.mark.asyncio
async def test_mounting_reads_access_without_a_ui_worker(monkeypatch):
    """App start may not add workers; a chat bound mid-read is re-read in place."""
    groups = []
    new_worker = WorkerManager._new_worker

    def record(self, *args, **kwargs):
        groups.append(kwargs.get("group"))
        return new_worker(self, *args, **kwargs)

    monkeypatch.setattr(WorkerManager, "_new_worker", record)
    started, release = threading.Event(), threading.Event()
    read = console_access.read_access

    def held_read(*args, **kwargs):
        started.set()
        release.wait(5)
        return read(*args, **kwargs)

    monkeypatch.setattr(console_access, "read_access", held_read)
    app = AccessApp()
    async with app.run_test(size=(120, 32)) as pilot:
        assert str(app.access.label) == "Access · unavailable"
        app.access.selection_changed()  # Before the first poll: nothing to replace.
        await wait_for(pilot, started.is_set)
        app._console_chat_store.active_session_id = "two"
        release.set()
        await wait_for(pilot, lambda: "Other" in str(app.access.label))
        assert "console-access" not in groups
