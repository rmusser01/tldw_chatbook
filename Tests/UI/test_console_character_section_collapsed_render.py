"""TASK-35970: a collapsed Character section renders nothing while a send refreshes it.

Send refreshes the Character scope. Stock idle checks can publish the loaded
result directly; other refresh routes first publish REFRESHING.
``ConsoleCharacterContext.sync_state`` recomposed the whole browser, search Input included, for each
snapshot, whether or not the section was expanded. Textual answers the
recompose's layout requests with a whole-screen reflow: two per send window,
8.4-74 ms each, measured live on 2026-10-20 (160x45, a 36-turn chat).

The original ``:memory:`` harness could not open the database, so each check
published REFRESHING and then an error. The current file-backed harness can
publish a successful IDLE result directly. Measured
on dev 0d7e418db1 with the section collapsed: two recomposes per check, eight
layout requests inside the section from Enter to the first chunk, sixteen over
a 2.5 s held stream and twenty-four after the reply ended.

Live on dev 0d7e418db1 (2026-10-26, 160x45, Anthropic claude-haiku-4-5, a
plain chat, 12 sends): two Character recomposes and eight layout requests
inside the collapsed section per send.

The first case drives a real send through the real Console with the section
collapsed. The second drives the check a send's end runs over a Character
controller that loads real groups, then opens the section and reads what it
shows -- the chats the send produced, with no Refreshing line, in every
painted frame -- and checks the open still reveals the section. The third
hides the browser under another ancestor (as the hidden rail does) and shows
it again. The last pins the one other request a collapsed send window made
live: the avatar painter's first write to the never-shown name caption.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.events import AppBlur, AppFocus
from textual.screen import ModalScreen, Screen
from textual.widget import Widget
from textual.widgets import Button, Static

# The UI fixture imports the app after selecting a per-test profile. Import it
# under the collection bootstrap first, before config freezes its source owner.
import tldw_chatbook.app  # noqa: F401
from Tests.private_profile import private_profile_test
from tldw_chatbook.Character_Chat.character_conversation_navigation import (
    CharacterConversationGroup,
    CharacterConversationRow,
    LocalCharacterConversationTarget,
    ResolvedLocalCharacterKey,
)
from tldw_chatbook.UI.Console_Modules.character_context import (
    ConsoleCharacterContextState,
    ConsoleCharacterOperationPhase,
    ConsoleCharacterScopeFingerprint,
    character_presentation_work,
)
from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail
from tldw_chatbook.UI.Screens import chat_screen as chat_screen_module
from tldw_chatbook.Widgets.Console.console_character_context import (
    CharacterConversationButton,
    ConsoleCharacterContext,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

_SECTION_BODY = "#console-rail-section-body-character"


class _Renders:
    """Count the browser's recomposes and every layout request in the section."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.recomposes: list[ConsoleCharacterContextState] = []
        self.layouts: list[Widget] = []
        self.body: Widget | None = None
        self.active = False
        recompose = ConsoleCharacterContext.recompose
        refresh = Widget.refresh

        async def counted_recompose(widget):
            if self.active:
                self.recomposes.append(widget.state)
            return await recompose(widget)

        def counted_refresh(
            widget, *regions, repaint=True, layout=False, recompose=False
        ):
            body = self.body
            if (
                self.active
                and (layout or recompose)
                and body is not None
                and (widget is body or body in widget.ancestors)
            ):
                self.layouts.append(widget)
            return refresh(
                widget, *regions, repaint=repaint, layout=layout, recompose=recompose
            )

        monkeypatch.setattr(ConsoleCharacterContext, "recompose", counted_recompose)
        monkeypatch.setattr(Widget, "refresh", counted_refresh)

    def start(self, body: Widget) -> None:
        self.body = body
        self.recomposes.clear()
        self.layouts.clear()
        self.active = True

    def stop(self) -> None:
        self.active = False

    def names(self) -> list[str]:
        return [
            f"{type(w).__name__}#{w.id}" if w.id else type(w).__name__
            for w in self.layouts
        ]


def _observe_publications(
    monkeypatch, controller
) -> list[ConsoleCharacterContextState]:
    """Record each snapshot the controller hands the screen.

    Wraps the screen callback, not ``_publish``: the stock Character route
    checks its own methods by identity, and a wrapped ``_publish`` would move
    the check onto another route.
    """
    published: list[ConsoleCharacterContextState] = []
    forward = controller._state_changed

    def observe(state: ConsoleCharacterContextState) -> None:
        published.append(state)
        forward(state)

    monkeypatch.setattr(controller, "_state_changed", observe)
    return published


@private_profile_test
async def test_send_with_the_character_section_collapsed_renders_nothing_there(
    monkeypatch, request
) -> None:
    from Tests.UI.test_console_composer_run_controls import (
        _held_run_host,
        _mounted,
        _start_held_run,
        _wait_for,
    )
    from Tests.UI.test_console_left_rail import _click_rail_toggle

    renders = _Renders(monkeypatch)
    gateway, host = _held_run_host()
    async with host.run_test(size=(160, 45)) as pilot:
        console, composer = await _mounted(host, pilot)
        body = console.query_one(_SECTION_BODY)
        browser = console.query_one(ConsoleCharacterContext)
        controller = console._character_context
        assert body.display is False, "precondition: Character starts collapsed"
        published = _observe_publications(monkeypatch, controller)
        try:
            renders.start(body)
            await _start_held_run(console, composer, pilot)
            gateway.release.set()
            await _wait_for(
                pilot,
                lambda: not console._console_run_active(),
                "the run never ended",
                timeout=10.0,
            )

            # The reply's end-of-run syncs check the Character scope again.
            # Wait for that publication (a loaded runner took over a second,
            # TASK-45880), then keep the old settle window after it, so any
            # recompose the publication causes still lands inside the count.
            def loaded_scope_published() -> bool:
                conversation_id = console._session._current_console_conversation_id()
                return bool(conversation_id) and any(
                    state.phase is ConsoleCharacterOperationPhase.IDLE
                    and not state.loading
                    and not state.error
                    and state.scope_fingerprint is not None
                    and state.scope_fingerprint.open_conversation_id == conversation_id
                    for state in published
                )

            await _wait_for(
                pilot,
                loaded_scope_published,
                lambda: (
                    "the send published no loaded Character scope for its "
                    f"conversation {console._session._current_console_conversation_id()!r}; "
                    f"observed {[(state.phase.value, state.loading, state.error, state.scope_fingerprint) for state in published]}"
                ),
                timeout=10.0,
            )
            await pilot.pause(1.0)
            renders.stop()
            assert renders.recomposes == [], (
                f"{len(renders.recomposes)} Character recomposes while collapsed, "
                f"phases {[state.phase.value for state in renders.recomposes]}"
            )
            assert renders.names() == [], (
                f"{len(renders.layouts)} layout requests inside the collapsed "
                f"Character section: {renders.names()}"
            )

            # Opening it shows the newest snapshot, not a deferred Refreshing.
            await _click_rail_toggle(pilot, "character")

            def settled() -> bool:
                state = controller.state
                if state.phase is not ConsoleCharacterOperationPhase.IDLE:
                    return False
                if browser.query("#console-character-loading"):
                    return False
                errors = browser.query("#console-character-error")
                return bool(errors) == bool(state.error) and (
                    not errors or str(errors.first(Static).content) == state.error
                )

            await _wait_for(
                pilot,
                settled,
                lambda: (
                    f"the opened section shows {[type(w).__name__ + '#' + str(w.id) for w in browser.children]} "
                    f"for {controller.state.phase.value!r} {controller.state.error!r}"
                ),
            )
        finally:
            gateway.release.set()
            await pilot.pause(0.2)


def _row(revision: int, n: int) -> CharacterConversationRow:
    key = ResolvedLocalCharacterKey("authority", 1)
    return CharacterConversationRow.resolved(
        LocalCharacterConversationTarget(key, f"r{revision}-{n}"),
        character_label="Ada",
        title=f"Chat r{revision}-{n}",
        last_modified="2026-10-20T12:00:00Z",
        created_at="2026-10-01T00:00:00Z",
    )


def _install_loading_controller(monkeypatch, revision: list[int]) -> None:
    """Give the next mounted Console a Character controller that loads groups.

    This controller supplies one group whose rows follow
    ``revision``: two chats at revision 7, three after it moves.
    """
    from Tests.UI.test_console_character_context import _controller, _Service
    from tldw_chatbook.UI.Console_Modules.wiring import (
        _sync_character_context_presentation,
    )

    database = SimpleNamespace(
        get_local_authority_id=lambda: "authority",
        get_character_conversation_search_revision=lambda: revision[0],
    )

    class Service(_Service):
        def recent_groups(self, *, group_limit: int, row_limit: int):
            # The send wrote to the current chat: one more, newest first.
            count = 2 if revision[0] == 7 else 3
            rows = tuple(_row(revision[0], n) for n in range(count))
            key = ResolvedLocalCharacterKey("authority", 1)
            return (CharacterConversationGroup(key, "Ada", rows, count, True),)

    original_build = chat_screen_module.build_console_controllers

    def build(screen, *args, **kwargs):
        original_build(screen, *args, **kwargs)
        screen._character_context = _controller(
            database_accessor=lambda: database,
            service_factory=Service,
            state_changed=lambda state: _sync_character_context_presentation(
                screen, state
            ),
        )

    monkeypatch.setattr(chat_screen_module, "build_console_controllers", build)


async def _collapse_loaded_character_section(pilot) -> Widget:
    """Wait for the groups to load, collapse the section and return its body."""
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import _click_rail_toggle

    screen = pilot.app.screen
    controller = screen._character_context
    await _wait_for(
        pilot, lambda: controller.state.groups, "the Character groups never loaded"
    )
    body = screen.query_one(_SECTION_BODY)
    if body.display:
        await _click_rail_toggle(pilot, "character")
    assert body.display is False, "precondition: Character is collapsed"
    await pilot.pause(0.2)
    return body


async def _refresh_to(
    monkeypatch, controller, screen, revision: list[int], newer: int
) -> None:
    """Move ``revision`` on and reload through the check every Console sync runs.

    A background check that is still running can take the change first, and the
    direct call then rightly reports that it reloaded nothing. Hold new checks
    and let a running one finish; they are back once this returns.
    """
    from tldw_chatbook.UI.Console_Modules import wiring

    with monkeypatch.context() as held:
        held.setattr(
            wiring, "request_console_character_context_refresh", lambda *_a, **_k: None
        )
        for worker in list(screen.workers):
            if worker.group == "console-character-context-refresh":
                await worker.wait()
        revision[0] = newer
        assert await character_presentation_work(controller, screen) is True


def _hold_paints_without_the_timer(monkeypatch) -> None:
    """Let only the opening's own render release its paint hold.

    ``hold_paints`` also ends a hold after 1 s. A test that waits for a painted
    frame would pass on that timer even if the render never released the hold.
    """
    from tldw_chatbook.UI.Console_Modules import left_rail

    def hold(app):
        app._begin_batch()
        held = [True]

        def release() -> None:
            if held:
                held.clear()
                app._end_batch()
                app.screen.refresh()

        return release

    monkeypatch.setattr(left_rail, "hold_paints", hold)


async def test_opening_after_a_collapsed_refresh_shows_its_chats_without_refreshing(
    monkeypatch,
) -> None:
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    revision = [7]
    _install_loading_controller(monkeypatch, revision)
    renders = _Renders(monkeypatch)
    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        controller = screen._character_context
        body = await _collapse_loaded_character_section(pilot)
        published = _observe_publications(monkeypatch, controller)

        renders.start(body)
        # The check every Console sync runs, including the one ending a send.
        await _refresh_to(monkeypatch, controller, screen, revision, 8)
        await pilot.pause(0.3)
        renders.stop()
        phases = [state.phase for state in published]
        # A mount-time check can still land in the window; the property is
        # about whatever is published while collapsed, Refreshing included.
        assert ConsoleCharacterOperationPhase.REFRESHING in phases, phases
        assert phases[-1] is ConsoleCharacterOperationPhase.IDLE, phases
        assert controller.state.data_revision == 8
        assert renders.recomposes == [], (
            f"{len(renders.recomposes)} Character recomposes while collapsed"
        )
        assert renders.names() == [], renders.names()

        # Every frame painted from here on: the rows the compositor laid out.
        painted: list[list[str]] = []
        paint = Screen._compositor_refresh

        def recorded_paint(painting: Screen) -> None:
            if painting is screen:
                painted.append(
                    [
                        str(widget.label)
                        for widget in painting._compositor.widgets
                        if isinstance(widget, CharacterConversationButton)
                    ]
                )
            return paint(painting)

        monkeypatch.setattr(Screen, "_compositor_refresh", recorded_paint)
        _hold_paints_without_the_timer(monkeypatch)
        # A click on the disclosure, in the order the live app runs it: the
        # rail activates the section (arming its reveal), then the screen
        # opens it. Pressing through the pilot lets this harness run one
        # queued allocation pass in between, which drops the reveal on dev
        # too; live, the open comes first.
        rail = screen.query_one(ConsoleLeftRail)
        rail.activate_section("character")
        screen._toggle_console_rail_section("character", next_open=True)
        browser = screen.query_one(ConsoleCharacterContext)

        def titles() -> list[str]:
            return [
                str(button.label) for button in browser.query(".console-character-row")
            ]

        await _wait_for(
            pilot,
            lambda: "Chat r8-2" in titles(),
            lambda: f"the opened section shows {titles()}",
        )
        assert [title.split(" · ")[0] for title in titles()] == [
            "Chat r8-0",
            "Chat r8-1",
            "Chat r8-2",
        ]
        assert not browser.query("#console-character-loading")
        # The rows exist before the opening's held paint shows them.
        await _wait_for(
            pilot,
            lambda: any("Chat r8-2" in title for frame in painted for title in frame),
            "no frame painted the newest chats",
        )
        # Not even one frame painted the chats from before the send.
        stale = [frame for frame in painted if any("Chat r7-" in t for t in frame)]
        assert stale == [], f"{len(stale)} of {len(painted)} frames painted old chats"
        # And the open reveals the section as it did before the render was
        # deferred: no allocation pass measured the half-mounted body.
        outer = screen.query_one("#console-left-rail-body")
        await _wait_for(
            pilot,
            lambda: all(
                outer.can_view_entire(row)
                for row in browser.query(".console-character-row")
            ),
            lambda: (
                f"rows below the fold: scroll_y={outer.scroll_y} of "
                f"{outer.max_scroll_y}, active section {rail._active_section_id!r}"
            ),
        )
        assert rail._active_section_id == "character"


async def test_a_screen_tick_queued_before_the_opening_paints_no_old_chats(
    monkeypatch,
) -> None:
    """TASK-38698: the deferred render lands before the opening's first paint.

    The disclosure starts the render as an asyncio task and shows the body at
    once. A screen tick already woken in the same loop pass (TASK-38650: the
    screen's idle resumed the update timer, and ``Timer.pause()`` cannot stop
    a woken tick) runs before that task enters its recompose's batch. The
    ``call_soon`` below queues that tick, with a layout pending.
    """
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    revision = [7]
    _install_loading_controller(monkeypatch, revision)
    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        controller = screen._character_context
        await _collapse_loaded_character_section(pilot)
        browser = screen.query_one(ConsoleCharacterContext)
        await _refresh_to(monkeypatch, controller, screen, revision, 8)
        await pilot.pause(0.3)
        assert browser._render_deferred, "precondition: a snapshot waits to render"

        painted: list[list[str]] = []
        paint = Screen._compositor_refresh

        def recorded_paint(painting: Screen) -> None:
            if painting is screen:
                painted.append(
                    [
                        str(widget.label)
                        for widget in painting._compositor.widgets
                        if isinstance(widget, CharacterConversationButton)
                    ]
                )
            return paint(painting)

        monkeypatch.setattr(Screen, "_compositor_refresh", recorded_paint)
        _hold_paints_without_the_timer(monkeypatch)
        asyncio.get_running_loop().call_soon(screen._on_timer_update)
        screen.refresh(layout=True)
        screen._toggle_console_rail_section("character", next_open=True)
        await _wait_for(
            pilot,
            lambda: any("Chat r8-2" in title for frame in painted for title in frame),
            "no frame painted the newest chats",
        )
        await pilot.pause(0.1)
        opened = [frame for frame in painted if frame]
        stale = [frame for frame in opened if any("Chat r7-" in t for t in frame)]
        assert stale == [], f"{len(stale)} of {len(opened)} frames painted old chats"
        assert screen.app._batch_count == 0, "the opening left paints held"


async def test_opening_with_nothing_deferred_holds_no_paints(monkeypatch) -> None:
    """TASK-38698 review: an opening with no deferred snapshot releases at once.

    The disclosure takes its paint hold before it knows whether a render
    starts. When none does (the common case), it must end the hold before it
    returns, not leave every paint waiting for the 1 s net.
    """
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    _install_loading_controller(monkeypatch, [7])
    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        await _collapse_loaded_character_section(pilot)
        browser = screen.query_one(ConsoleCharacterContext)
        assert not browser._render_deferred, "precondition: nothing waits to render"
        await _wait_for(pilot, lambda: not pilot.app._batch_count, "a batch stayed open")
        screen._toggle_console_rail_section("character", next_open=True)
        assert pilot.app._batch_count == 0, "the opening left paints held"


@pytest.mark.parametrize("tasks", ["eager", "lazy"])
async def test_return_from_roleplay_keeps_focus_on_search_over_a_deferred_render(
    monkeypatch, tasks
) -> None:
    """Coming back from Roleplay or Library lands on the Character search.

    The return opens a collapsed section and focuses its search Input at once.
    When a snapshot was waiting to be drawn, that open starts the deferred
    render, which pruned the focused Input and restored nothing: keyboard
    users came back with nothing focused.

    The app runs tasks eagerly, so there that render is already removing the
    old Input when the return asks for focus (TASK-70081).
    """
    from Tests.textual_test_harness import eager_task_factory_loop
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    revision = [7]
    _install_loading_controller(monkeypatch, revision)
    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        controller = screen._character_context
        await _collapse_loaded_character_section(pilot)
        browser = screen.query_one(ConsoleCharacterContext)
        await _refresh_to(monkeypatch, controller, screen, revision, 8)
        await pilot.pause(0.3)
        assert browser.state.data_revision == 8, "precondition: a newer snapshot"

        # The anchor a Roleplay/Library "Back to Console" return leaves.
        screen._pending_character_return_focus_id = "console-context-character"
        with eager_task_factory_loop(tasks):
            screen._workspace.restore_character_navigation_focus()
        assert screen._pending_character_return_focus_id is None

        def titles() -> list[str]:
            return [
                str(button.label) for button in browser.query(".console-character-row")
            ]

        await _wait_for(
            pilot,
            lambda: any("Chat r8-2" in title for title in titles()),
            lambda: f"the opened section shows {titles()}",
        )
        await pilot.pause(0.3)
        focused = pilot.app.focused
        assert getattr(focused, "id", None) == "console-character-search", (
            f"focus after the return: {focused!r}"
        )
        assert focused.is_attached and browser in focused.ancestors


@pytest.mark.parametrize("size", [(52, 20), (80, 24)], ids=["narrow", "wide"])
async def test_a_return_moves_focus_once(monkeypatch, size) -> None:
    """TASK-48790: only the return itself moves focus, not a later resume.

    Too narrow for the rail, a return from Library puts focus in the composer
    and keeps its anchor for the user's own opening of the section. Console
    resumes again when reconciliation replays it and whenever a dialog closes.
    With the terminal widened by then, each of those moved focus to the search.
    A wide return goes to the search at once.
    """
    from contextlib import asynccontextmanager

    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot
    from tldw_chatbook.Constants import CHARACTER_NAV_CONTEXT_RETURN_FOCUS

    async with make_console_pilot(size=size) as pilot:
        app = pilot.app
        screen = app.screen
        composer = screen.query_one("#console-native-composer")

        def in_composer() -> bool:
            return app.focused is not None and composer in (
                app.focused,
                *app.focused.ancestors,
            )

        def in_search() -> bool:
            return getattr(app.focused, "id", None) == "console-character-search"

        await _wait_for(
            pilot, lambda: screen._console_attach_reconciled, "Console never settled"
        )

        reached, release = asyncio.Event(), asyncio.Event()

        @asynccontextmanager
        async def held_reconciliation():
            reached.set()
            await release.wait()
            yield

        monkeypatch.setattr(
            screen._workspace,
            "prepare_console_workspace_reconciliation",
            held_reconciliation,
        )

        async def return_to_console() -> None:
            await app.push_screen(Screen())
            await pilot.pause()
            screen._workspace.apply_character_navigation_context(
                {CHARACTER_NAV_CONTEXT_RETURN_FOCUS: "console-context-character"}
            )
            await app.pop_screen()

        # Focus elsewhere first, so that the return itself has to place it.
        screen.set_focus(
            next(w for w in screen.focus_chain if composer not in (w, *w.ancestors))
        )
        assert not in_composer()
        await return_to_console()
        await asyncio.wait_for(reached.wait(), 30)
        await _wait_for(
            pilot,
            lambda: screen._character_context.return_reveal,
            "the return never placed focus",
        )
        if size[0] == 80:
            release.set()
            await _wait_for(
                pilot, lambda: screen._console_attach_reconciled, "the replay never ran"
            )
            await _wait_for(pilot, in_search, lambda: f"focus is {app.focused!r}")
            assert screen._pending_character_return_focus_id is None
            return
        assert in_composer(), f"focus after the return: {app.focused!r}"

        await pilot.resize_terminal(80, 24)
        release.set()
        await _wait_for(
            pilot, lambda: screen._console_attach_reconciled, "the replay never ran"
        )
        await pilot.pause(0.3)
        assert in_composer(), f"focus after widening: {app.focused!r}"

        await app.push_screen(ModalScreen())
        await pilot.pause()
        await app.pop_screen()
        await pilot.pause(0.3)
        assert in_composer(), f"focus after a dialog closed: {app.focused!r}"

        # What the start-up timer calls.
        screen._workspace.restore_character_navigation_focus()
        assert in_composer(), f"focus after the timer: {app.focused!r}"
        assert screen._pending_character_return_focus_id == "console-context-character"

        # Opening the section by hand still uses the return, and leaves an open
        # Inspector alone.
        await pilot.resize_terminal(180, 45)
        await pilot.pause(0.3)
        screen._toggle_console_rail_section("character", next_open=False)
        screen._set_console_rail_preference(left_open=True, right_open=True)
        await pilot.pause()
        assert screen._current_console_rail_state().right_open
        screen._toggle_console_rail_section("character", next_open=True)
        assert screen._pending_character_return_focus_id is None
        await _wait_for(pilot, in_search, lambda: f"opened section: {app.focused!r}")
        rail_state = screen._current_console_rail_state()
        assert rail_state.left_open and rail_state.right_open

        # The next return is a new one.
        screen.set_focus(composer)
        await return_to_console()
        await _wait_for(pilot, in_search, lambda: f"second return: {app.focused!r}")


async def _wide_console_with_open_character_list(pilot) -> ConsoleCharacterContext:
    """Settle Console, open the Character section and wait for its redraws."""
    from Tests.UI.test_console_composer_run_controls import _wait_for

    screen = pilot.app.screen
    await _wait_for(
        pilot, lambda: screen._console_attach_reconciled, "Console never settled"
    )
    screen._set_console_rail_preference(
        left_open=True, section_updates={"character": True}
    )
    browser = screen.query_one(ConsoleCharacterContext)
    await _wait_for(
        pilot,
        lambda: browser._presented() and not browser._render_tasks,
        "the Character list never opened",
    )
    # The start-up timer runs the same restore this test calls by hand.
    await pilot.pause(0.3)
    return browser


async def _hold_redraw(monkeypatch, browser, step: str):
    """Hold the Character list's redraws; return (reached event, release call).

    ``removal`` holds them before the old rows go, by taking the widget lock
    they queue for, so they still run in order. ``mount_all`` holds them after.
    """
    reached, gate = asyncio.Event(), asyncio.Event()
    name = "recompose" if step == "removal" else step
    original = getattr(ConsoleCharacterContext, name)
    release = gate.set
    if step == "removal":
        await browser.lock.acquire()
        gate.set()
        release = browser.lock.release

    async def held(widget, *args, **kwargs):
        reached.set()
        await gate.wait()
        return await original(widget, *args, **kwargs)

    monkeypatch.setattr(ConsoleCharacterContext, name, held)
    return reached, release


def _redraw(browser: ConsoleCharacterContext) -> None:
    """Publish a snapshot that differs, as any Character refresh does."""
    revision = (browser.state.data_revision or 0) + 1
    browser.sync_state(replace(browser.state, data_revision=revision))


@pytest.mark.parametrize("deferred", [False, True], ids=["refresh", "opening"])
@pytest.mark.parametrize("user_moves", [False, True], ids=["waits", "user-moves"])
async def test_a_focus_restore_during_a_list_redraw_leaves_the_search_its_focus(
    monkeypatch, deferred, user_moves
) -> None:
    """TASK-70081: the redraw holds focus at None, then puts it back.

    Console's own restore runs on every resume. Landing in that gap, it took
    None for "focus was lost" and chose the message box, which the list then
    respected as the user's own move.
    """
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    async with make_console_pilot(size=(160, 45)) as pilot:
        app, screen = pilot.app, pilot.app.screen
        browser = await _wide_console_with_open_character_list(pilot)
        screen.set_focus(browser.query_one("#console-character-search"))
        reached, release = await _hold_redraw(monkeypatch, browser, "removal")
        try:
            if deferred:
                browser._render_deferred = True
                assert browser.render_deferred()
            else:
                _redraw(browser)
            await asyncio.wait_for(reached.wait(), 30)
            assert app.focused is None, "precondition: the redraw took focus"

            screen._restore_console_workbench_focus()
            await pilot.pause()  # the restore's own focus call is queued
            assert app.focused is None, f"the restore chose {app.focused!r}"
            moved_to = screen.query_one("#console-native-composer")
            if user_moves:
                screen.set_focus(moved_to)
                await pilot.pause()
        finally:
            release()
        await _wait_for(
            pilot, lambda: not browser._render_tasks, "the redraw never ended"
        )
        await pilot.pause(0.1)
        if user_moves:
            assert app.focused is moved_to
        else:
            assert app.focused is browser.query_one("#console-character-search")

        # Nothing is owed any more: lost focus goes to the message box again.
        screen.set_focus(None)
        screen._restore_console_workbench_focus()
        await _wait_for(
            pilot, lambda: app.focused is moved_to, lambda: f"focus is {app.focused!r}"
        )


async def test_a_return_that_lands_in_a_list_redraw_scrolls_the_search_into_view(
    monkeypatch,
) -> None:
    """TASK-70081: on a short screen the rail must scroll to reach the search.

    The rail also reveals what gets focus, but that was seen to fail under
    load. It is off here, so only the return's own scroll can pass.
    """
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    async with make_console_pilot(size=(160, 24)) as pilot:
        app, screen = pilot.app, pilot.app.screen
        browser = await _wide_console_with_open_character_list(pilot)
        screen.set_focus(screen.query_one("#console-native-composer"))
        screen.query_one("#console-left-rail-body").scroll_to(
            y=0, animate=False, immediate=True
        )
        await pilot.pause(0.1)
        assert not screen.can_view_entire(
            browser.query_one("#console-character-search")
        ), "precondition: the search is out of view"
        monkeypatch.setattr(
            ConsoleLeftRail, "_reveal_active_section", lambda *_args, **_kwargs: None
        )
        reached, release = await _hold_redraw(monkeypatch, browser, "mount_all")
        try:
            _redraw(browser)
            await asyncio.wait_for(reached.wait(), 30)
            screen._pending_character_return_focus_id = "console-context-character"
            screen._workspace._character_return_placed = False
            screen._workspace.restore_character_navigation_focus()
        finally:
            release()

        def search_in_view() -> bool:
            search = browser.query("#console-character-search")
            return bool(search) and (
                app.focused is search.first() and screen.can_view_entire(search.first())
            )

        rail = screen.query_one("#console-left-rail-body")
        await _wait_for(
            pilot,
            search_in_view,
            lambda: f"focus is {app.focused!r}, rail scrolled to {rail.scroll_y}",
        )


@pytest.mark.parametrize("step", ["removal", "mount_all"])
@pytest.mark.parametrize("then", ["", "user-moves", "refreshes"])
async def test_a_return_that_lands_in_a_list_redraw_reaches_the_new_search(
    monkeypatch, step, then
) -> None:
    """TASK-70081: the return met no search box, or one about to be removed.

    Without a box it stayed pending, so a dialog closed much later took focus
    from the message box. With the old box, focus went away together with it.
    """
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    async with make_console_pilot(size=(160, 45)) as pilot:
        app, screen = pilot.app, pilot.app.screen
        browser = await _wide_console_with_open_character_list(pilot)
        composer = screen.query_one("#console-native-composer")
        screen.set_focus(composer)
        reached, release = await _hold_redraw(monkeypatch, browser, step)
        try:
            _redraw(browser)
            await asyncio.wait_for(reached.wait(), 30)
            screen._pending_character_return_focus_id = "console-context-character"
            screen._workspace._character_return_placed = False
            screen._workspace.restore_character_navigation_focus()
            assert screen._pending_character_return_focus_id is None
            screen._restore_console_workbench_focus()
            await pilot.pause()
            if then == "user-moves":
                screen.set_focus(composer)
                await pilot.pause()
            elif then == "refreshes":
                _redraw(browser)
        finally:
            release()
        await _wait_for(
            pilot, lambda: not browser._render_tasks, "the redraw never ended"
        )
        await pilot.pause(0.1)
        if then == "user-moves":
            assert app.focused is composer
        else:
            assert app.focused is browser.query_one("#console-character-search")


async def test_a_refreshing_redraw_without_rows_does_not_lose_the_focused_group(
    monkeypatch,
) -> None:
    """TASK-70081 review: "Refreshing…" has no groups; the result has them again."""
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    _install_loading_controller(monkeypatch, [7])
    async with make_console_pilot(size=(160, 45)) as pilot:
        app, screen = pilot.app, pilot.app.screen
        browser = await _wide_console_with_open_character_list(pilot)
        await _wait_for(
            pilot, lambda: browser.query(".console-character-group"), "no groups"
        )
        loaded = browser.state
        header = browser.query(".console-character-group").first()
        screen.set_focus(header)
        for state in (
            replace(loaded, phase=ConsoleCharacterOperationPhase.REFRESHING),
            loaded,
        ):
            browser.sync_state(state)
            await _wait_for(
                pilot, lambda: not browser._render_tasks, "the redraw never ended"
            )
        assert app.focused is browser.query_one(f"#{header.id}")
        assert app.focused is not header


@pytest.mark.parametrize("tasks", ["eager", "lazy"])
@pytest.mark.parametrize("closes", ["after", "during"])
@pytest.mark.parametrize("cover", [ModalScreen, Screen], ids=["dialog", "screen"])
async def test_a_list_redraw_under_another_screen_keeps_the_search_focused(
    monkeypatch, cover, closes, tasks
) -> None:
    """TASK-70111: the list read the focus of the screen on top, not its own.

    The redraw then removed the focused search box without remembering it, and
    Textual moved focus to a neighbouring control. A cover that closes while
    the redraw holds focus at None must not hand it to the nav bar either.
    """
    from Tests.textual_test_harness import eager_task_factory_loop
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    async with make_console_pilot(size=(160, 45)) as pilot:
        app, screen = pilot.app, pilot.app.screen
        browser = await _wide_console_with_open_character_list(pilot)
        old_search = browser.query_one("#console-character-search")
        screen.set_focus(old_search)
        await app.push_screen(cover())
        await pilot.pause()
        assert app.screen is not screen
        assert screen.focused is old_search, "precondition: the cover kept it"

        reached, release = await _hold_redraw(monkeypatch, browser, "removal")
        try:
            with eager_task_factory_loop(tasks):
                _redraw(browser)
            await asyncio.wait_for(reached.wait(), 30)
            if closes == "during":
                await app.pop_screen()
                await pilot.pause(0.3)
                assert app.screen is screen
                assert app.focused is None, f"the resume chose {app.focused!r}"
        finally:
            release()
        await _wait_for(
            pilot, lambda: not browser._render_tasks, "the redraw never ended"
        )
        assert not old_search.is_attached, "precondition: the list was redrawn"
        if closes == "after":
            await app.pop_screen()
        await pilot.pause(0.3)
        # The resume checks the scope again, which may redraw the list once more.
        await _wait_for(
            pilot,
            lambda: (
                not browser._render_tasks
                and app.focused is browser.query_one("#console-character-search")
            ),
            lambda: f"focus is {app.focused!r}",
        )


@pytest.mark.parametrize("tasks", ["eager", "lazy"])
@pytest.mark.parametrize("moves_to", ["message", "search"])
async def test_a_reload_after_a_cleared_search_leaves_focus_and_scroll_alone(
    monkeypatch, moves_to, tasks
) -> None:
    """TASK-70111: a cleared search puts focus and scroll back once.

    Its target stayed in the state, so every later snapshot that copied it
    applied it again, even over focus the user had moved out of the list.
    """
    from Tests.textual_test_harness import eager_task_factory_loop
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    _install_loading_controller(monkeypatch, [7])
    async with make_console_pilot(size=(160, 45)) as pilot:
        app, screen = pilot.app, pilot.app.screen
        browser = await _wide_console_with_open_character_list(pilot)
        controller = screen._character_context
        await _wait_for(
            pilot, lambda: browser.query(".console-character-group"), "no groups"
        )

        async def redrawn() -> None:
            await _wait_for(
                pilot, lambda: not browser._render_tasks, "the redraw never ended"
            )
            await pilot.pause(0.1)

        header_id = browser.query(".console-character-group").first().id
        screen.set_focus(browser.query_one(f"#{header_id}"))
        await pilot.pause()
        screen.set_focus(browser.query_one("#console-character-search"))
        browser.query_one("#console-character-search").value = "Chat"
        await _wait_for(
            pilot,
            lambda: (
                controller.state.query == "Chat" and not controller.state.loading
            ),
            "the search never ran",
        )
        await redrawn()
        with eager_task_factory_loop(tasks):
            browser.action_clear_search()
            await _wait_for(
                pilot, lambda: not controller.state.query, "the search never cleared"
            )
            await redrawn()
        assert app.focused is browser.query_one(f"#{header_id}"), (
            f"clearing the search went to {app.focused!r}"
        )

        def target() -> Widget:
            return screen.query_one(
                "#console-native-composer"
                if moves_to == "message"
                else "#console-character-search"
            )

        screen.set_focus(target())
        await pilot.pause(0.1)
        applied: list[tuple[object, object]] = []
        restore = ConsoleCharacterContext._restore_browse_position

        def recorded(widget, focus, scroll_offset):
            applied.append((focus, scroll_offset))
            return restore(widget, focus, scroll_offset)

        monkeypatch.setattr(
            ConsoleCharacterContext, "_restore_browse_position", recorded
        )
        cleared = controller.state
        assert cleared.restore_focus is not None, "precondition: the target stayed"
        for copy in (  # "Refreshing…" shows no groups; the other one does
            replace(
                cleared, phase=ConsoleCharacterOperationPhase.REFRESHING, loading=True
            ),
            replace(cleared, data_revision=(cleared.data_revision or 0) + 1),
        ):
            applied.clear()
            with eager_task_factory_loop(tasks):
                browser.sync_state(copy)
                await redrawn()
            assert applied, "precondition: the snapshot redrew the list"
            assert app.focused is target(), f"focus moved to {app.focused!r}"
            assert all(scroll is None for _focus, scroll in applied)


async def test_a_snapshot_that_overtakes_a_cleared_search_keeps_its_target(
    monkeypatch,
) -> None:
    """TASK-70111 review: the clear's own redraw is overtaken by the next one.

    Eager tasks only, as in the app: the first redraw must have started.
    """
    from Tests.textual_test_harness import eager_task_factory_loop
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    _install_loading_controller(monkeypatch, [7])
    async with make_console_pilot(size=(160, 45)) as pilot:
        app, screen = pilot.app, pilot.app.screen
        browser = await _wide_console_with_open_character_list(pilot)
        await _wait_for(
            pilot, lambda: browser.query(".console-character-group"), "no groups"
        )
        header = browser.query(".console-character-group").first()
        cleared = replace(
            browser.state,
            restore_focus=header.character_focus_identity,
            restore_scroll_offset=5,
        )
        applied: list[tuple[object, object]] = []
        restore = ConsoleCharacterContext._restore_browse_position

        def recorded(widget, focus, scroll_offset):
            applied.append((focus, scroll_offset))
            return restore(widget, focus, scroll_offset)

        monkeypatch.setattr(
            ConsoleCharacterContext, "_restore_browse_position", recorded
        )
        screen.set_focus(browser.query_one("#console-character-search"))
        reached, release = await _hold_redraw(monkeypatch, browser, "removal")
        try:
            with eager_task_factory_loop("eager"):
                browser.sync_state(cleared)
                await asyncio.wait_for(reached.wait(), 30)
                _redraw(browser)
        finally:
            release()
        await _wait_for(
            pilot, lambda: not browser._render_tasks, "the redraw never ended"
        )
        assert applied[0] == (cleared.restore_focus, 5)
        assert app.focused is browser.query_one(f"#{header.id}")


async def test_a_redraw_without_the_focused_retry_button_focuses_the_search() -> None:
    """TASK-70111 review: pressing Retry publishes "Refreshing…", which has none."""
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    async with make_console_pilot(size=(160, 45)) as pilot:
        app, screen = pilot.app, pilot.app.screen
        browser = await _wide_console_with_open_character_list(pilot)
        idle = replace(browser.state, phase=ConsoleCharacterOperationPhase.IDLE)
        for state in (
            replace(idle, loading=False, error="Could not load · Retry"),
            replace(idle, phase=ConsoleCharacterOperationPhase.REFRESHING, error=""),
        ):
            browser.sync_state(state)
            await _wait_for(
                pilot, lambda: not browser._render_tasks, "the redraw never ended"
            )
            if state.error:
                screen.set_focus(browser.query_one("#console-character-retry"))
        assert app.focused is browser.query_one("#console-character-search")


async def _set_window_active(pilot, active: bool) -> None:
    """Send what the terminal sends when its window becomes active or inactive."""
    from Tests.UI.test_console_composer_run_controls import _wait_for

    pilot.app.post_message(AppFocus() if active else AppBlur())
    await _wait_for(
        pilot, lambda: pilot.app.app_focus is active, "the window never changed"
    )
    await pilot.pause()


class _ButtonDialog(ModalScreen):
    def compose(self) -> ComposeResult:
        yield Button("Close")


@pytest.mark.parametrize("tasks", ["eager", "lazy"])
@pytest.mark.parametrize(
    ("control", "window"),
    [
        ("search", "away"),
        ("group", "away"),
        ("message", "away"),
        ("search", "back-during"),
        ("search", "leaves-during"),
    ],
)
async def test_a_list_redraw_in_an_inactive_terminal_window_keeps_focus(
    monkeypatch, control, window, tasks
) -> None:
    """TASK-70141: Textual clears focus with the window and remembers the widget.

    A redraw replaced that widget, so nothing had focus when the window came
    back. The window can also come back, or go, in the middle of the redraw.
    """
    from Tests.textual_test_harness import eager_task_factory_loop
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    _install_loading_controller(monkeypatch, [7])
    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        browser = await _wide_console_with_open_character_list(pilot)
        await _wait_for(
            pilot, lambda: browser.query(".console-character-group"), "no groups"
        )
        header = browser.query(".console-character-group").first()
        selector = {
            "search": "#console-character-search",
            "group": f"#{header.id}",
            "message": "#console-native-composer",
        }[control]

        screen.set_focus(screen.query_one(selector))
        await pilot.pause()
        if window != "leaves-during":
            await _set_window_active(pilot, False)
            assert screen.focused is None, "precondition: Textual cleared focus"
        reached, release = await _hold_redraw(monkeypatch, browser, "removal")
        try:
            with eager_task_factory_loop(tasks):
                _redraw(browser)
            await asyncio.wait_for(reached.wait(), 30)
            if window != "away":
                await _set_window_active(pilot, window == "back-during")
        finally:
            release()
        await _wait_for(
            pilot, lambda: not browser._render_tasks, "the redraw never ended"
        )
        await pilot.pause(0.1)
        assert not header.is_attached, "precondition: the list was redrawn"
        if window != "back-during":
            assert screen.focused is None, f"the redraw focused {screen.focused!r}"
            await _set_window_active(pilot, True)
        assert screen.focused is screen.query_one(selector)


@pytest.mark.parametrize("tasks", ["eager", "lazy"])
@pytest.mark.parametrize("then", ["loads", "fails", "user-moves"])
async def test_a_dialog_closed_while_the_list_loads_leaves_focus_to_the_list(
    monkeypatch, then, tasks
) -> None:
    """TASK-70141: "Refreshing…" shows no groups, so nothing has focus meanwhile.

    The list still knew which group to focus, but said it held no focus once
    that redraw had ended. The closing dialog then gave focus away.
    """
    from Tests.textual_test_harness import eager_task_factory_loop
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    _install_loading_controller(monkeypatch, [7])
    async with make_console_pilot(size=(160, 45)) as pilot:
        app, screen = pilot.app, pilot.app.screen
        controller = screen._character_context
        browser = await _wide_console_with_open_character_list(pilot)
        await _wait_for(
            pilot, lambda: browser.query(".console-character-group"), "no groups"
        )
        header = browser.query(".console-character-group").first()
        composer = screen.query_one("#console-native-composer")
        screen.set_focus(header)
        await app.push_screen(ModalScreen())
        await pilot.pause()

        gate = asyncio.Event()
        read = controller._await_database_work

        async def held_read(*args, **kwargs):
            await gate.wait()
            if then == "fails":
                raise RuntimeError("no database")
            return await read(*args, **kwargs)

        monkeypatch.setattr(controller, "_await_database_work", held_read)
        with eager_task_factory_loop(tasks):
            loading = asyncio.create_task(controller.refresh())
            try:
                await _wait_for(
                    pilot,
                    lambda: browser.state.loading and not browser._render_tasks,
                    '"Refreshing…" was never drawn',
                )
                await app.pop_screen()
                await pilot.pause(0.3)
                assert browser.state.loading, "precondition: still loading"
                assert app.focused is None, f"the resume chose {app.focused!r}"
                if then == "user-moves":
                    screen.set_focus(composer)
                    await pilot.pause()
            finally:
                gate.set()
                await loading
        await _wait_for(
            pilot,
            lambda: not browser.state.loading and not browser._render_tasks,
            "the reload never ended",
        )
        await pilot.pause(0.1)
        if then == "user-moves":
            assert app.focused is composer
        elif then == "fails":  # Retry is shown instead of the groups
            await _wait_for(  # a Console sync may reload the list once more
                pilot,
                lambda: (
                    browser.query("#console-character-retry")
                    and app.focused is browser.query_one("#console-character-search")
                ),
                lambda: f"focus is {app.focused!r}",
            )
        else:
            assert app.focused is browser.query_one(f"#{header.id}")


async def test_a_dialog_closed_in_an_inactive_window_leaves_focus_to_the_list(
    monkeypatch,
) -> None:
    """TASK-70141 review: Textual then remembers the dialog's own, removed button.

    The list must not take that for a move of focus. Once the result is drawn,
    Console's own restore must leave focus to the list as well.
    """
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    _install_loading_controller(monkeypatch, [7])
    async with make_console_pilot(size=(160, 45)) as pilot:
        app, screen = pilot.app, pilot.app.screen
        browser = await _wide_console_with_open_character_list(pilot)
        await _wait_for(
            pilot, lambda: browser.query(".console-character-group"), "no groups"
        )
        loaded = browser.state
        header = browser.query(".console-character-group").first()
        screen.set_focus(header)
        await app.push_screen(_ButtonDialog())
        await _wait_for(pilot, lambda: app.focused is not None, "no dialog focus")
        dialog_button = app.focused

        async def draw(state: ConsoleCharacterContextState) -> None:
            browser.sync_state(state)
            await _wait_for(
                pilot, lambda: not browser._render_tasks, "the redraw never ended"
            )

        await draw(
            replace(
                loaded, phase=ConsoleCharacterOperationPhase.REFRESHING, loading=True
            )
        )
        await _set_window_active(pilot, False)
        assert app._last_focused_on_app_blur is dialog_button
        await app.pop_screen()
        await pilot.pause(0.3)
        await draw(loaded)
        screen._restore_console_workbench_focus()
        await pilot.pause(0.1)
        assert screen.focused is None, f"focus went to {screen.focused!r}"
        await _set_window_active(pilot, True)
        assert app.focused is browser.query_one(f"#{header.id}")
        assert app.focused is not header


async def test_a_reload_under_a_search_returns_focus_to_the_focused_result(
    monkeypatch,
) -> None:
    """TASK-70141 review: "Refreshing…" hides the results, then shows them again."""
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    _install_loading_controller(monkeypatch, [7])
    async with make_console_pilot(size=(160, 45)) as pilot:
        app, screen = pilot.app, pilot.app.screen
        browser = await _wide_console_with_open_character_list(pilot)
        await screen._character_context.search("Chat")
        await _wait_for(
            pilot,
            lambda: (
                browser.query(".console-character-search-row")
                and not browser._render_tasks
            ),
            "no results",
        )
        found = browser.state
        row = browser.query(".console-character-search-row").first()
        screen.set_focus(row)
        for state in (
            replace(
                found, phase=ConsoleCharacterOperationPhase.REFRESHING, loading=True
            ),
            found,
        ):
            browser.sync_state(state)
            await _wait_for(
                pilot, lambda: not browser._render_tasks, "the redraw never ended"
            )
        assert app.focused is browser.query_one(f"#{row.id}")
        assert app.focused is not row


async def test_a_search_typed_over_a_cleared_one_focuses_the_search_at_once(
    monkeypatch,
) -> None:
    """TASK-70141 review: the clear's redraw still owed focus to a group.

    "Searching…" shows only the search box, and a key typed while nothing has
    focus goes to the message box.
    """
    from Tests.textual_test_harness import eager_task_factory_loop
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    _install_loading_controller(monkeypatch, [7])
    async with make_console_pilot(size=(160, 45)) as pilot:
        app, screen = pilot.app, pilot.app.screen
        browser = await _wide_console_with_open_character_list(pilot)
        await _wait_for(
            pilot, lambda: browser.query(".console-character-group"), "no groups"
        )
        header = browser.query(".console-character-group").first()
        cleared = replace(
            browser.state, restore_focus=header.character_focus_identity
        )
        screen.set_focus(browser.query_one("#console-character-search"))
        reached, release = await _hold_redraw(monkeypatch, browser, "removal")
        try:
            with eager_task_factory_loop("eager"):
                browser.sync_state(cleared)
                await asyncio.wait_for(reached.wait(), 30)
                browser.sync_state(
                    replace(
                        cleared,
                        query="x",
                        restore_focus=None,
                        phase=ConsoleCharacterOperationPhase.SEARCHING,
                        loading=True,
                    )
                )
        finally:
            release()
        await _wait_for(
            pilot, lambda: not browser._render_tasks, "the redraw never ended"
        )
        assert app.focused is browser.query_one("#console-character-search")


async def test_a_reopen_before_the_first_render_settles_holds_passes_for_both(
    monkeypatch,
) -> None:
    """Open, collapse, a new snapshot, open again: two renders are in flight.

    The rail holds allocation passes while an opened section's render mounts
    (a pass over the half-mounted body measured 0 rows and dropped the open's
    reveal). The first render settling must not release that hold while the
    second is still mounting.
    """
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    revision = [7]
    _install_loading_controller(monkeypatch, revision)
    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        controller = screen._character_context
        await _collapse_loaded_character_section(pilot)
        await _refresh_to(monkeypatch, controller, screen, revision, 8)
        await pilot.pause(0.3)

        gates: list[asyncio.Event] = []
        recompose = ConsoleCharacterContext.recompose

        async def held_recompose(widget):
            gate = asyncio.Event()
            gates.append(gate)
            await gate.wait()
            return await recompose(widget)

        passes: list[int] = []
        descriptors = ConsoleLeftRail._mounted_descriptors

        def counted_descriptors(rail):
            passes.append(1)
            return descriptors(rail)

        monkeypatch.setattr(ConsoleCharacterContext, "recompose", held_recompose)
        monkeypatch.setattr(
            ConsoleLeftRail, "_mounted_descriptors", counted_descriptors
        )
        try:
            screen._toggle_console_rail_section("character", next_open=True)
            await _wait_for(pilot, lambda: len(gates) == 1, "no first render")
            screen._toggle_console_rail_section("character", next_open=False)
            await _refresh_to(monkeypatch, controller, screen, revision, 9)
            screen._toggle_console_rail_section("character", next_open=True)
            await _wait_for(pilot, lambda: len(gates) == 2, "no second render")

            passes.clear()
            gates[0].set()
            await pilot.pause(0.3)
            assert passes == [], (
                f"{len(passes)} allocation passes ran while the second render "
                "was still mounting"
            )
            gates[1].set()
            await _wait_for(
                pilot, lambda: passes, "no allocation pass after both renders"
            )
        finally:
            for gate in gates:
                gate.set()
            await pilot.pause(0.2)


async def test_opening_shows_progress_counts_without_waiting_for_the_sweep(
    monkeypatch,
) -> None:
    """The deferred render writes the rows' progress counts as it opens."""
    from Tests.UI.test_console_composer_run_controls import _wait_for
    from Tests.UI.test_console_left_rail import make_console_pilot

    revision = [7]
    _install_loading_controller(monkeypatch, revision)
    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        controller = screen._character_context
        await _collapse_loaded_character_section(pilot)
        browser = screen.query_one(ConsoleCharacterContext)
        # Only the render path may write the counts in this test.
        for timer in list(browser._timers):
            timer.pause()
        monkeypatch.setattr(controller, "pending_progress_count", lambda _row: 2)
        await _refresh_to(monkeypatch, controller, screen, revision, 8)
        await pilot.pause(0.3)

        screen._toggle_console_rail_section("character", next_open=True)

        def titles() -> list[str]:
            return [
                str(button.label) for button in browser.query(".console-character-row")
            ]

        await _wait_for(
            pilot,
            lambda: any("Chat r8-2" in title for title in titles()),
            lambda: f"the opened section shows {titles()}",
        )
        await pilot.pause(0.1)
        assert titles() and all(
            title.startswith("Progress: 2 · ") for title in titles()
        ), titles()


class _HiddenRailApp(App):
    """The browser and its identity line under one hidable ancestor."""

    def __init__(self, controller) -> None:
        super().__init__()
        self.controller = controller
        self.identity = Static("")
        self.holder = Vertical(id="holder")

    def compose(self) -> ComposeResult:
        with self.holder:
            yield self.identity
            browser = ConsoleCharacterContext(
                self.controller, identity_state=self.identity
            )
            self.controller._state_changed = browser.sync_state
            yield browser


async def test_a_hidden_ancestor_defers_the_render_until_the_browser_shows(
    monkeypatch,
) -> None:
    """Any hidden ancestor (the whole rail, say) defers; showing renders the newest."""
    from Tests.UI.test_console_character_context import _controller, _groups

    renders = _Renders(monkeypatch)
    controller = _controller()
    app = _HiddenRailApp(controller)
    async with app.run_test(size=(72, 35)) as pilot:
        browser = app.query_one(ConsoleCharacterContext)
        for _ in range(40):  # The mount's own refresh settles first.
            await pilot.pause(0.02)
            if controller.state.groups and browser.query(".console-character-group"):
                break
        identity_before = str(app.identity.content)
        assert identity_before == "Character 1 · Local · No open chat"
        app.holder.display = False
        await pilot.pause()
        renders.start(app.holder)
        # Two of the four groups the mount loaded: a visibly different list.
        loaded = ConsoleCharacterContextState(
            groups=_groups()[1:3],
            expanded_key=_groups()[1].key,
            data_revision=7,
            scope_fingerprint=ConsoleCharacterScopeFingerprint(
                database_identity=1,
                data_authority_id="authority",
                data_revision=7,
                current_character_id=1,
                current_character_label="Ada",
                open_conversation_id="1-0",
            ),
        )
        controller._publish(
            replace(
                loaded,
                phase=ConsoleCharacterOperationPhase.REFRESHING,
                loading=True,
            )
        )
        controller._publish(loaded)
        await pilot.pause()
        renders.stop()
        assert browser.state == loaded
        assert renders.recomposes == []
        assert renders.names() == []
        assert str(app.identity.content) == identity_before

        app.holder.display = True
        for _ in range(40):
            await pilot.pause(0.02)
            if len(browser.query(".console-character-group")) == 2:
                break
        assert len(browser.query(".console-character-group")) == 2
        assert len(browser.query(".console-character-row")) == 5
        assert not browser.query("#console-character-loading")
        assert str(app.identity.content) == "Ada · Local · Open"


class _CaptionApp(App):
    """The avatar painter's two caption Statics, as the rail composes them."""

    def compose(self) -> ComposeResult:
        name = Static("Roleplay character", id="console-character-name", markup=False)
        name.display = False  # A hidden seam, never shown (left_rail compose).
        yield name
        yield Static(
            "Reaction: Automatic", id="console-character-reaction-state", markup=False
        )


async def test_hidden_avatar_caption_takes_new_copy_without_a_layout(
    monkeypatch,
) -> None:
    """The painter's first write lands on a send; a hidden caption needs no layout.

    Live, the only Character-section layout request left in a collapsed send
    window was this one: the screen composes the hidden caption with
    "Roleplay character", and the avatar painter's first paint of a session
    (on its first send) writes "No character in this chat".
    """
    layouts: list[Widget] = []
    refresh = Widget.refresh

    def counted(widget, *regions, repaint=True, layout=False, recompose=False):
        if layout or recompose:
            layouts.append(widget)
        return refresh(
            widget, *regions, repaint=repaint, layout=layout, recompose=recompose
        )

    app = _CaptionApp()
    async with app.run_test(size=(40, 6)) as pilot:
        await pilot.pause()
        name = app.query_one("#console-character-name", Static)
        reaction = app.query_one("#console-character-reaction-state", Static)
        monkeypatch.setattr(Widget, "refresh", counted)
        ConsoleLeftRail.sync_character_caption(app.screen, None, None)
        assert str(name.content) == "No character in this chat"
        assert name not in layouts
        # Positive control: the shown Reaction line still lays out a change.
        ConsoleLeftRail.sync_character_caption(app.screen, None, "Happy")
        assert reaction in layouts
