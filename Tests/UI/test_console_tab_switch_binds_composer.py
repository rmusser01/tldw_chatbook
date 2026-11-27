"""A prompt typed right after a session-tab click goes to the clicked chat.

TASK-33622.7 (review finding GAP1-01). Live on dev 64579cce2c (235x52, slow
proxy): with a run live in tab B, a click on tab A, typing and Enter 1.5-2.2 s
later queued the prompt into B, 3 runs of 3. Once the screen already showed A
when Enter landed, and B's leftover draft was merged with the new text and sent
to B as one turn. Idle, text typed 0.4 s after a tab click was lost from both
composers, and its "y" opened Trace.

The cause: ``_activate_native_console_session`` left the composer to the
coalescable console-sync pass. While a pass is already running (routine during
a live run) the activation only sets ``_console_sync_requested``. The running
pass had bound the draft to the old chat before its first await, and goes on to
paint the new chat's tabs and transcript. Enter then pins the send to the stale
visible-draft session id.

These tests drive the real ChatScreen and session store. They hold a REAL sync
pass in flight at its first await (the effective-scope warm, which comes after
the pass's draft sync), or hold the activation itself at the scope refresh that
follows the switch, and deliver the mouse click and keys through the driver.
The send is recorded at ``_dispatch_console_draft_send``: the session it is
handed there is the chat the turn would be sent or queued to.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from dataclasses import dataclass, field
from unittest.mock import patch

import pytest
from textual import events
from textual.pilot import _get_mouse_message_arguments
from textual.widgets import Button

from Tests.UI.test_console_native_chat_flow import _select_llamacpp_console
from Tests.UI.test_console_send_acknowledgement import press, until
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.UI.Console_Modules import composer_run_controls as run_controls
from tldw_chatbook.Widgets.Console import ConsoleComposerBar

pytestmark = pytest.mark.bootstrap_profile

B_LEFTOVER = "Reply with the single word ECHO."
A_OWN = "a-own:"
ACTIVE_TAB = "console-session-tab-active"


@dataclass
class Gate:
    """One held await: ``entered`` when reached, waits for ``release``."""

    entered: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)


_GATES: list[Gate] = []


@contextlib.asynccontextmanager
async def _running(host):
    """Run the Console; release every held await before the app shuts down.

    A red assertion inside a held activation would otherwise leave the
    screen's pump awaiting forever and hang the app's teardown.
    """
    try:
        async with host.run_test(size=(160, 48)) as pilot:
            try:
                yield pilot
            finally:
                for gate in _GATES:
                    gate.release.set()
                _GATES.clear()
    finally:
        # ConsoleHarness stops the view, while its borrowed app owns storage.
        app = host.app_instance
        await app._shutdown_app_owned_lifecycles()
        await app.evaluation_orchestrator.aclose()
        app.local_workspace_db.close()
        app.local_library_collections_db.close()
        app.subscriptions_db.close()


@dataclass
class Chats:
    """The mounted Console with two chats: B active, A in the background."""

    console: object
    composer: ConsoleComposerBar
    store: object
    a: object
    b: object


def _host() -> ConsoleHarness:
    app = _build_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    return ConsoleHarness(app)


async def test_running_harness_retires_actual_borrowed_database_connections():
    """Host shutdown must not leave the borrowed app's SQLite owners live."""
    host = _host()
    app = host.app_instance
    runtime = app.console_runtime
    repositories = (
        app.evaluation_orchestrator.db,
        app.local_workspace_db,
        app.local_library_collections_db,
        app.subscriptions_db,
    )
    connections = []
    for repository in repositories:
        native = tuple(repository._maintenance_participant.connections)
        assert len(native) == 1
        assert not native[0].in_transaction
        connections.extend(native)

    async with _running(host) as pilot:
        await _wait_for_selector(host.screen, pilot, "#console-native-composer")

    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError):
            _ = connection.in_transaction
    assert runtime._disposed


async def _two_chats(host, pilot) -> Chats:
    """Mount the Console with B active (holding a leftover draft) and A stored."""
    console = host.screen_stack[-1]
    await _wait_for_selector(console, pilot, "#console-native-composer")
    await _select_llamacpp_console(console)
    store = console._ensure_console_chat_store()
    b = next(item for item in store.sessions() if item.id == store.active_session_id)
    a = store.create_session(title="Chat A", settings=b.settings, activate=False)
    store.set_session_draft(a.id, A_OWN)
    composer = console.query_one("#console-native-composer", ConsoleComposerBar)
    composer.focus()
    composer.load_draft(B_LEFTOVER)
    await console._sync_native_console_chat_ui()
    await _wait_for_selector(console, pilot, f"#console-session-tab-{a.id}")
    await pilot.pause()
    assert console._console_visible_draft_session_id == b.id
    assert store.session_draft(b.id) == B_LEFTOVER
    assert _active_tabs(console) == [b.id]
    return Chats(console, composer, store, a, b)


def _active_tabs(console) -> list[str]:
    """Session ids whose tab carries the active highlight."""
    return [
        str(tab.id).removeprefix("console-session-tab-")
        for tab in console.query(f".{ACTIVE_TAB}")
        if str(tab.id).startswith("console-session-tab-")
    ]


def _click(host, widget) -> None:
    """Left-click ``widget`` the way the terminal driver does (no Pilot wait)."""
    arguments = _get_mouse_message_arguments(widget, (2, 0), button=1)
    for event_type in (events.MouseDown, events.MouseUp):
        event = event_type(**arguments)
        event.set_sender(host)
        host._driver.send_message(event)


def _record_dispatch(console) -> list[tuple[str | None, str]]:
    """Record the chat each send is dispatched to, instead of sending it."""
    dispatched: list[tuple[str | None, str]] = []

    async def dispatch(draft, stash=None, *, session_id=None, _captured_inputs=None):
        dispatched.append((session_id, draft))
        return True

    console._dispatch_console_draft_send = dispatch
    return dispatched


def _record_notices(console) -> list[str]:
    notices: list[str] = []
    real = console.app_instance.notify

    def notify(message, *args, **kwargs):
        notices.append(str(message))
        return real(message, *args, **kwargs)

    console.app_instance.notify = notify
    return notices


def _refused(notices: list[str]) -> bool:
    """Whether the switch guard refused a send or redirect (TASK-33622.7 AC#3)."""
    return any("still switching chats" in notice.lower() for notice in notices)


def _record_redirects(console, recorded: list[tuple[str | None, str]]) -> None:
    """Record each Redirect into the chat it targets, instead of redirecting."""
    controller = console._ensure_console_chat_controller()
    store = controller.store

    def redirect(text):
        recorded.append((store.active_session_id, text))
        return None

    controller.redirect_active_run = redirect


def _add_chat(store, like, title: str, draft: str):
    session = store.create_session(title=title, settings=like.settings, activate=False)
    store.set_session_draft(session.id, draft)
    return session


def _record_trace_opens(console) -> list[str]:
    opened: list[str] = []
    console._review_selection.open_trajectory_view = lambda: opened.append("trace")
    return opened


def _hold_sync_pass(console) -> Gate:
    """Hold the next console-sync pass at its first await, after its draft sync."""
    gate = Gate()
    _GATES.append(gate)
    retrieval = console._retrieval
    real = retrieval._warm_console_effective_scope_cache_if_stale

    async def held() -> None:
        if not gate.entered.is_set():
            gate.entered.set()
            await gate.release.wait()
        await real()

    retrieval._warm_console_effective_scope_cache_if_stale = held
    return gate


def _hold_activation(console) -> Gate:
    """Hold the next session activation at its scope refresh, after the switch."""
    gate = Gate()
    _GATES.append(gate)
    session = console._session
    real = session._refresh_effective_scope_and_sync_fn

    async def held(*args, **kwargs) -> None:
        if not gate.entered.is_set():
            gate.entered.set()
            await gate.release.wait()
        await real(*args, **kwargs)

    session._refresh_effective_scope_and_sync_fn = held
    return gate


def _named(pairs, a, b) -> list[tuple[str, str]]:
    names = {a.id: "A", b.id: "B"}
    return [
        (names.get(session_id, str(session_id)), text) for session_id, text in pairs
    ]


def _facts(console, composer, a, b) -> dict[str, object]:
    """What the user sees and what Enter would be pinned to, by chat name."""
    names = {a.id: "A", b.id: "B"}
    owner = console._console_visible_draft_session_id
    return {
        "draft owner": names.get(owner, owner),
        "highlighted tabs": [names.get(item, item) for item in _active_tabs(console)],
        "composer": composer.draft_text(),
    }


async def _sync_idle(console) -> None:
    await until(
        lambda: (
            not console._console_sync_in_progress
            and not console._console_sync_requested
        )
    )


@pytest.mark.asyncio
async def test_enter_after_a_tab_click_during_a_sync_pass_sends_to_the_clicked_chat():
    """AC#2/#4/#6: the reviewer's sequence with a sync pass held in flight."""
    host = _host()
    async with _running(host) as pilot:
        chats = await _two_chats(host, pilot)
        console, composer, store, a, b = (
            chats.console,
            chats.composer,
            chats.store,
            chats.a,
            chats.b,
        )
        dispatched = _record_dispatch(console)
        notices = _record_notices(console)
        held_pass = _hold_sync_pass(console)
        console.run_worker(
            console._sync_native_console_chat_ui(),
            exclusive=True,
            group="console-sync",
        )
        await until(held_pass.entered.is_set)
        assert console._console_sync_in_progress

        _click(host, console.query_one(f"#console-session-tab-{a.id}"))
        await until(lambda: store.active_session_id == a.id)
        await pilot.pause()
        assert console._console_sync_in_progress, "the held pass must still run"

        # The click is answered while the pass is still in flight.
        seen = _facts(console, composer, a, b)
        await pilot.press("x", "enter")
        await until(lambda: bool(dispatched) or _refused(notices))
        seen["dispatched"] = _named(dispatched, a, b)
        seen["refused"] = _refused(notices)
        assert seen == {
            "draft owner": "A",
            "highlighted tabs": ["A"],
            "composer": A_OWN,
            "dispatched": [("A", A_OWN + "x")],
            "refused": False,
        }

        held_pass.release.set()
        await _sync_idle(console)
        await pilot.pause()
        assert store.session_draft(b.id) == B_LEFTOVER
        assert console._console_visible_draft_session_id == a.id
        assert _active_tabs(console) == [a.id]


@pytest.mark.asyncio
async def test_tab_click_moves_highlight_draft_and_focus_before_its_first_await():
    """AC#1/#4: the clicked tab and its own draft show in one step."""
    host = _host()
    async with _running(host) as pilot:
        chats = await _two_chats(host, pilot)
        console, composer, store, a, b = (
            chats.console,
            chats.composer,
            chats.store,
            chats.a,
            chats.b,
        )
        held = _hold_activation(console)
        _click(host, console.query_one(f"#console-session-tab-{a.id}"))
        await until(held.entered.is_set)

        assert store.active_session_id == a.id
        seen = _facts(console, composer, a, b)
        seen["B stored draft"] = store.session_draft(b.id)
        seen["composer focused"] = console.app.focused is composer
        assert seen == {
            "draft owner": "A",
            "highlighted tabs": ["A"],
            "composer": A_OWN,
            "B stored draft": B_LEFTOVER,
            "composer focused": True,
        }

        held.release.set()
        await _sync_idle(console)
        await pilot.pause()
        assert composer.draft_text() == A_OWN
        assert store.session_draft(b.id) == B_LEFTOVER


@pytest.mark.asyncio
async def test_keys_typed_during_a_held_tab_activation_reach_the_new_chat_composer():
    """AC#5: a "y" typed straight after the click is text, not Trace."""
    host = _host()
    async with _running(host) as pilot:
        chats = await _two_chats(host, pilot)
        console, composer, store, a, b = (
            chats.console,
            chats.composer,
            chats.store,
            chats.a,
            chats.b,
        )
        traces = _record_trace_opens(console)
        held = _hold_activation(console)
        _click(host, console.query_one(f"#console-session-tab-{a.id}"))
        await until(held.entered.is_set)
        for key in ("y", "e", "s"):
            press(host, key, key)
        await asyncio.sleep(0.2)

        held.release.set()
        await _sync_idle(console)
        await pilot.pause()
        assert store.active_session_id == a.id
        assert {
            "trace opened": traces,
            "composer": composer.draft_text(),
            "B stored draft": store.session_draft(b.id),
        } == {
            "trace opened": [],
            "composer": A_OWN + "yes",
            "B stored draft": B_LEFTOVER,
        }


@pytest.mark.asyncio
async def test_pressing_a_session_tab_leaves_the_keyboard_in_the_composer():
    """AC#5: the mouse-down on a tab, before any activation runs, keeps focus.

    Live, a busy screen can take a moment to handle the click. On dev the
    mouse-down alone moved focus to the tab button, so a "y" typed then
    opened Trace and the other letters were lost.
    """
    host = _host()
    async with _running(host) as pilot:
        chats = await _two_chats(host, pilot)
        console, composer, store, a, b = (
            chats.console,
            chats.composer,
            chats.store,
            chats.a,
            chats.b,
        )
        traces = _record_trace_opens(console)
        tab = console.query_one(f"#console-session-tab-{a.id}")
        event = events.MouseDown(**_get_mouse_message_arguments(tab, (2, 0), button=1))
        event.set_sender(host)
        host._driver.send_message(event)
        await pilot.pause()
        focused = console.app.focused
        press(host, "y", "y")
        # TASK-42467: pilot.pause() returns once the process looks idle, and a
        # CPU-starved runner looks idle before the Key lands (2 of 8 loaded
        # runs). Wait for it to land somewhere; the assertion says where.
        with contextlib.suppress(AssertionError):
            await until(
                lambda: composer.draft_text() != B_LEFTOVER or bool(traces),
                timeout=10.0,
            )
        assert {
            "focused": getattr(focused, "id", focused),
            "trace opened": traces,
            "composer": composer.draft_text(),
            "active": store.active_session_id == b.id,
        } == {
            "focused": "console-native-composer",
            "trace opened": [],
            "composer": B_LEFTOVER + "y",
            "active": True,
        }


@contextlib.contextmanager
def _postpone_composer_rebind(console):
    """Keep the real draft owner while the other session projections can paint.

    A sync pass sees no composer during a remount. Expose that same condition
    only to draft reconciliation; the mounted input still receives the user's
    Enter, button, spoken-send or Redirect action.
    """
    session = console._session
    reconcile = session._sync_console_session_draft

    def while_unavailable():
        with patch.object(session, "_composer_accessor", return_value=None):
            reconcile()

    with patch.object(session, "_sync_console_session_draft", while_unavailable):
        yield


@pytest.mark.asyncio
@pytest.mark.parametrize("send", ["enter", "send_button", "spoken", "redirect"])
async def test_send_refuses_and_keeps_the_draft_when_the_composer_is_bound_elsewhere(
    send,
):
    """AC#3: a composer still bound to another chat never sends there.

    A's tab and transcript repaint while B's mounted composer still owns its
    draft. Keep that presentation boundary open until the action is handled.

    Enter and the Send button both go through ``request_visible_send``;
    ``spoken`` is the spoken "Console, send." (``handle_console_send_message``);
    ``redirect`` is the Redirect button and palette entry, which take the
    composer draft as the correction for the active chat's run.
    """
    host = _host()
    async with _running(host) as pilot:
        chats = await _two_chats(host, pilot)
        console, composer, store, a, b = (
            chats.console,
            chats.composer,
            chats.store,
            chats.a,
            chats.b,
        )
        dispatched = _record_dispatch(console)
        notices = _record_notices(console)
        with _postpone_composer_rebind(console):
            store.switch_session(a.id)
            await console._sync_native_console_chat_ui()
            await _sync_idle(console)
            await pilot.pause()
            assert {
                "draft owner": console._console_visible_draft_session_id == b.id,
                "highlighted tabs": _active_tabs(console),
                "transcript": console._last_native_transcript_session_id == a.id,
                "composer": composer.draft_text(),
            } == {
                "draft owner": True,
                "highlighted tabs": [a.id],
                "transcript": True,
                "composer": B_LEFTOVER,
            }

            _record_redirects(console, dispatched)
            button = console.query_one("#console-send-message", Button)
            if send == "enter":
                await pilot.press("enter")
            elif send == "send_button":
                button.press()
            elif send == "spoken":
                await console.handle_console_send_message(Button.Pressed(button))
            else:
                await run_controls.redirect_from_draft(console)
            await until(lambda: bool(dispatched) or _refused(notices))
            assert {
                "dispatched": _named(dispatched, a, b),
                "composer": composer.draft_text(),
                "refused": _refused(notices),
            } == {"dispatched": [], "composer": B_LEFTOVER, "refused": True}

        # The next pass binds the composer to A; B keeps its own draft.
        await console._sync_native_console_chat_ui()
        await _sync_idle(console)
        assert {
            "dispatched": dispatched,
            "composer": composer.draft_text(),
            "B stored draft": store.session_draft(b.id),
        } == {"dispatched": [], "composer": A_OWN, "B stored draft": B_LEFTOVER}


async def _store_moves_to_a_while_a_pass_is_held(console, store, a) -> Gate:
    """A switch that leaves the rebind to the sync pass, with nothing painted.

    The pass is held at its first await, after its draft sync, so the
    composer stays bound to B and B's tab and transcript stay on screen.
    """
    held_pass = _hold_sync_pass(console)
    console.run_worker(
        console._sync_native_console_chat_ui(),
        exclusive=True,
        group="console-sync",
    )
    await until(held_pass.entered.is_set)
    store.switch_session(a.id)
    return held_pass


@pytest.mark.asyncio
async def test_redirect_refuses_while_the_store_has_moved_before_anything_is_painted():
    """Redirect targets the store's active chat, so it needs the strict check.

    Enter may still send B's draft to B here (B is on screen), but Redirect
    would put B's draft into A's run as a correction.
    """
    host = _host()
    async with _running(host) as pilot:
        chats = await _two_chats(host, pilot)
        console, composer, store, a, b = (
            chats.console,
            chats.composer,
            chats.store,
            chats.a,
            chats.b,
        )
        redirected: list[tuple[str | None, str]] = []
        _record_redirects(console, redirected)
        notices = _record_notices(console)
        held_pass = await _store_moves_to_a_while_a_pass_is_held(console, store, a)
        assert _active_tabs(console) == [b.id]

        await run_controls.redirect_from_draft(console)
        await pilot.pause()
        assert {
            "redirected": _named(redirected, a, b),
            "composer": composer.draft_text(),
            "refused": _refused(notices),
        } == {"redirected": [], "composer": B_LEFTOVER, "refused": True}
        held_pass.release.set()
        await _sync_idle(console)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["ctrl_t", "browser"])
async def test_a_switch_during_a_sync_pass_binds_the_composer_at_once(path):
    """FOLLOW-UP #4: Ctrl+T and opening an open tab from the browser bind now.

    Both left the rebind to the coalescable sync pass, so with a pass in
    flight the new chat showed B's leftover draft, and Enter sent it (plus
    the typed key) to B.
    """
    host = _host()
    async with _running(host) as pilot:
        chats = await _two_chats(host, pilot)
        console, composer, store, a, b = (
            chats.console,
            chats.composer,
            chats.store,
            chats.a,
            chats.b,
        )
        dispatched = _record_dispatch(console)
        notices = _record_notices(console)
        held_pass = _hold_sync_pass(console)
        console.run_worker(
            console._sync_native_console_chat_ui(),
            exclusive=True,
            group="console-sync",
        )
        await until(held_pass.entered.is_set)

        if path == "ctrl_t":
            console.action_new_console_tab()
            await until(lambda: store.active_session_id not in (a.id, b.id))
            target, own = store.active_session_id, ""
        else:
            opened = await console._workspace.open_console_workspace_conversation(
                f"native:{a.id}"
            )
            assert opened is True
            target, own = a.id, A_OWN
        await pilot.pause()
        names = {a.id: "A", b.id: "B", target: "new" if path == "ctrl_t" else "A"}
        assert {
            "draft owner": names.get(console._console_visible_draft_session_id),
            "composer": composer.draft_text(),
            "B stored draft": store.session_draft(b.id),
        } == {
            "draft owner": names[target],
            "composer": own,
            "B stored draft": B_LEFTOVER,
        }
        # A new Ctrl+T tab starts on the default provider, so the first-run
        # setup card takes the keyboard there; type only in the browser case.
        typed = "x" if path == "browser" else ""
        if typed:
            await pilot.press(typed)
        # What Enter would pin the send to, right now, with the pass in flight.
        assert {
            "pinned": names.get(console._console_visible_send_session_id()),
            "composer": composer.draft_text(),
            "refused": console._session.refuse_send_from_unbound_composer(),
        } == {"pinned": names[target], "composer": own + typed, "refused": False}
        held_pass.release.set()
        await _sync_idle(console)
        await pilot.pause()
        if typed:
            await pilot.press("enter")
            await until(lambda: bool(dispatched) or _refused(notices))
            assert _named(dispatched, a, b) == [("A", A_OWN + "x")]


@pytest.mark.asyncio
async def test_keys_typed_after_a_second_quick_tab_click_go_to_that_tab():
    """FOLLOW-UP #3: click A, then C before A's activation has finished.

    C's Pressed message waits behind A's activation on the screen, while the
    keys typed after the click on C reach the composer, which is bound to A
    by then. The click on C records the composer, so its activation moves
    those keys to C and A keeps its own draft.
    """
    host = _host()
    async with _running(host) as pilot:
        chats = await _two_chats(host, pilot)
        console, store, a, b = (
            chats.console,
            chats.store,
            chats.a,
            chats.b,
        )
        c = _add_chat(store, b, "Chat C", "c-own:")
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(console, pilot, f"#console-session-tab-{c.id}")
        await pilot.pause()
        dispatched = _record_dispatch(console)
        held = _hold_activation(console)
        _click(host, console.query_one(f"#console-session-tab-{a.id}"))
        await until(held.entered.is_set)
        # No pause: the keys are queued to the app right behind the click.
        _click(host, console.query_one(f"#console-session-tab-{c.id}"))
        for key in ("h", "i"):
            press(host, key, key)
        await asyncio.sleep(0.2)

        held.release.set()
        await until(lambda: store.active_session_id == c.id)
        await _sync_idle(console)
        await pilot.pause()
        await pilot.press("enter")
        await until(lambda: bool(dispatched))
        names = {a.id: "A", b.id: "B", c.id: "C"}
        assert {
            "A stored draft": store.session_draft(a.id),
            "B stored draft": store.session_draft(b.id),
            "dispatched": [(names.get(sid, sid), text) for sid, text in dispatched],
        } == {
            "A stored draft": A_OWN,
            "B stored draft": B_LEFTOVER,
            "dispatched": [("C", "c-own:hi")],
        }


@pytest.mark.asyncio
async def test_send_refuses_when_the_composer_chat_is_off_screen_after_two_switches():
    """MINOR #5: B bound, A painted, then a second unbound switch to D.

    Nothing shows D yet, but the composer's chat B is not on screen either:
    A is. Sending would put B's draft into B while A is shown.
    """
    host = _host()
    async with _running(host) as pilot:
        chats = await _two_chats(host, pilot)
        console, composer, store, a, b = (
            chats.console,
            chats.composer,
            chats.store,
            chats.a,
            chats.b,
        )
        dispatched = _record_dispatch(console)
        notices = _record_notices(console)
        with _postpone_composer_rebind(console):
            store.switch_session(a.id)
            await console._sync_native_console_chat_ui()
            await pilot.pause()
            assert _active_tabs(console) == [a.id]
            assert console._console_visible_draft_session_id == b.id
            d = _add_chat(store, b, "Chat D", "d-own:")
            store.switch_session(d.id)

            await pilot.press("enter")
            await until(lambda: bool(dispatched) or _refused(notices))
            assert {
                "dispatched": _named(dispatched, a, b),
                "composer": composer.draft_text(),
                "refused": _refused(notices),
            } == {"dispatched": [], "composer": B_LEFTOVER, "refused": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "button_id", ["close-a", "console-new-chat-tab", "console-new-temporary-tab"]
)
async def test_pressing_tab_strip_buttons_leaves_the_keyboard_in_the_composer(
    button_id,
):
    """MINOR #8: the tab ✕, "New tab" and "Temporary" keep the keyboard too.

    A mouse-down on any of them moved focus off the composer, so a "y" typed
    straight after it opened Trace.
    """
    host = _host()
    async with _running(host) as pilot:
        chats = await _two_chats(host, pilot)
        console, composer, a = chats.console, chats.composer, chats.a
        traces = _record_trace_opens(console)
        if button_id == "close-a":
            button_id = f"console-close-session-tab-{a.id}"
        button = console.query_one(f"#{button_id}")
        event = events.MouseDown(
            **_get_mouse_message_arguments(button, (1, 0), button=1)
        )
        event.set_sender(host)
        host._driver.send_message(event)
        await pilot.pause()
        focused = console.app.focused
        press(host, "y", "y")
        # TASK-42467: pilot.pause() returns once the process looks idle, and a
        # CPU-starved runner looks idle before the Key lands (2 of 8 loaded
        # runs). Wait for it to land somewhere; the assertion says where.
        with contextlib.suppress(AssertionError):
            await until(
                lambda: composer.draft_text() != B_LEFTOVER or bool(traces),
                timeout=10.0,
            )
        assert {
            "focused": getattr(focused, "id", focused),
            "trace opened": traces,
            "composer": composer.draft_text(),
        } == {
            "focused": "console-native-composer",
            "trace opened": [],
            "composer": B_LEFTOVER + "y",
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("pass_running", [True, False])
async def test_an_activation_that_loses_authority_after_switching_asks_for_a_repaint(
    pass_running,
):
    """The switch and bind happen before the read-visit await.

    An archive resume that loses its claim during that await stops, but the
    store has switched and the composer is bound, so the tabs and transcript
    must be repainted: by the running sync pass when there is one, else by a
    pass started for it (TASK-35640; a flag alone waited for a pass that
    might never come).
    """
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController

    allowed = True
    store = SimpleNamespace(active_session_id="old")
    controller = SimpleNamespace(
        store=store,
        switch_session=Mock(
            side_effect=lambda sid: setattr(store, "active_session_id", sid)
        ),
    )

    async def visit(claim):
        nonlocal allowed
        await asyncio.sleep(0)
        allowed = False

    screen = SimpleNamespace(
        _console_sync_requested=False,
        _console_sync_in_progress=pass_running,
        _sync_native_console_chat_ui=Mock(return_value="sync pass"),
        run_worker=Mock(),
    )
    fake = SimpleNamespace(
        _claim_manual_read_visit=Mock(return_value=None),
        _read_claimed_visit=AsyncMock(side_effect=visit),
        _bind_composer_to_active_session=Mock(),
        complete_manual_read_visit=Mock(),
        _screen=screen,
        _ensure_console_chat_controller=lambda: controller,
        _hide_console_activity_notice=Mock(),
        _capture_console_draft_switch_snapshot=Mock(),
        _note_console_follow_intent=Mock(),
        _set_active_workspace_for_session=Mock(),
        _refresh_console_effective_scope_and_sync=AsyncMock(),
        _sync_native_console_chat_ui=AsyncMock(),
        _focus_console_composer_if_needed=Mock(),
    )
    await ConsoleSessionController._activate_native_console_session(
        fake, "session-a", activate_if=lambda: allowed
    )
    started = [(call.args, call.kwargs) for call in screen.run_worker.call_args_list]
    assert {
        "switched": store.active_session_id,
        "bound": fake._bind_composer_to_active_session.call_count,
        "synced inline": fake._sync_native_console_chat_ui.await_count,
        "running pass asked to re-arm": screen._console_sync_requested,
        "pass started": started,
    } == {
        "switched": "session-a",
        "bound": 1,
        "synced inline": 0,
        "running pass asked to re-arm": pass_running,
        "pass started": (
            []
            if pass_running
            # The sync method itself: the worker calls it (d043e22438).
            else [
                (
                    (screen._sync_native_console_chat_ui,),
                    {"exclusive": True, "group": "console-sync"},
                )
            ]
        ),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("opened_by", ["activation", "keyboard_press"])
async def test_a_click_whose_press_never_arrives_carries_nothing_into_a_later_switch(
    opened_by,
):
    """TASK-35640: a click record belongs to its own press, nothing else.

    A click on A that never becomes a press (here: the button is still in its
    pressed animation, so Textual skips the press) must not move what is
    typed in B afterwards into A when A is later opened another way: by the
    activation Alt+1..9 and Ctrl+K share, or by a keyboard press of A's own
    tab (Tab to it, Enter), which posts a Pressed from the very button the
    lost click left its record on unless that click cleared it.
    """
    host = _host()
    async with _running(host) as pilot:
        chats = await _two_chats(host, pilot)
        console, composer, store, a, b = (
            chats.console,
            chats.composer,
            chats.store,
            chats.a,
            chats.b,
        )
        tab = console.query_one(f"#console-session-tab-{a.id}")
        tab.add_class("-active")
        _click(host, tab)
        await pilot.pause()
        assert store.active_session_id == b.id
        await pilot.press("z", "z")
        assert composer.draft_text() == B_LEFTOVER + "zz"

        if opened_by == "activation":
            await console._session._activate_native_console_session(a.id)
        else:
            tab.remove_class("-active")
            tab.action_press()
            await until(lambda: store.active_session_id == a.id)
        await _sync_idle(console)
        assert {
            "composer": composer.draft_text(),
            "B stored draft": store.session_draft(b.id),
        } == {"composer": A_OWN, "B stored draft": B_LEFTOVER + "zz"}


@pytest.mark.asyncio
async def test_a_click_record_rides_only_on_the_pressed_message_its_click_posts():
    """TASK-35640: another message the tab posts mid-click never takes the record.

    The tab can post other messages while its click is in flight (here one
    posted as the press starts its active styling). Only the click's own
    ``Button.Pressed`` may carry the record; anything else that took it would
    leave that press, and so the switch, without one.
    """
    from textual.app import App
    from textual.message import Message

    from tldw_chatbook.Widgets.Console.console_session_surface import (
        ConsoleSessionTabButton,
        session_tab_click_record,
    )

    class _Other(Message):
        pass

    pressed: list[Button.Pressed] = []

    class _TabApp(App):
        def compose(self):
            yield ConsoleSessionTabButton(
                "A",
                session_id="a",
                capture_click_record=lambda session_id: f"record:{session_id}",
            )

        def on_button_pressed(self, event: Button.Pressed) -> None:
            pressed.append(event)

    other = _Other()
    async with _TabApp().run_test() as pilot:
        tab = pilot.app.query_one(ConsoleSessionTabButton)
        start_active = tab._start_active_affect

        def _post_other_then_start_active() -> None:
            tab.post_message(other)
            start_active()

        tab._start_active_affect = _post_other_then_start_active
        await pilot.click(tab)
        await until(lambda: len(pressed) == 1)

    assert {
        "pressed": session_tab_click_record(pressed[0]),
        "other": session_tab_click_record(other),
    } == {"pressed": "record:a", "other": None}


@pytest.mark.asyncio
async def test_keys_typed_while_two_tab_clicks_wait_stay_out_of_the_chat_being_left():
    """TASK-35640 AC#2: two clicks queued behind a busy screen keep their records.

    A's activation is held (the screen is busy). C is clicked and "x" typed,
    then D is clicked and "y" typed, while both presses wait. Typing reaches
    the composer through the screen too, so the keys and the presses queue
    there. Injected back to back, the keys can get there first and land in
    A's composer before either press is handled; C's press carries its own
    record, which moves them out of A into C. D's record was taken before
    any key was applied, so it cannot tell "x" from "y" and both stay with
    C. Live on a loaded host, runs differed: usually every queued press came
    first and both keys landed in D, once both landed in C. Whatever the order,
    no key may stay in A or be lost, and they keep their order (the old
    controller-wide slot lost C's record to D's, and A kept "xy").
    """
    host = _host()
    async with _running(host) as pilot:
        chats = await _two_chats(host, pilot)
        console, store, a, b = chats.console, chats.store, chats.a, chats.b
        c = _add_chat(store, b, "Chat C", "c-own:")
        d = _add_chat(store, b, "Chat D", "d-own:")
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(console, pilot, f"#console-session-tab-{d.id}")
        await pilot.pause()
        held = _hold_activation(console)
        _click(host, console.query_one(f"#console-session-tab-{a.id}"))
        await until(held.entered.is_set)
        _click(host, console.query_one(f"#console-session-tab-{c.id}"))
        press(host, "x", "x")
        _click(host, console.query_one(f"#console-session-tab-{d.id}"))
        press(host, "y", "y")
        await asyncio.sleep(0.2)

        held.release.set()
        await until(lambda: store.active_session_id == d.id)
        await _sync_idle(console)
        await pilot.pause()
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        c_draft, d_draft = store.session_draft(c.id), composer.draft_text()
        assert {
            "A stored draft": store.session_draft(a.id),
            "B stored draft": store.session_draft(b.id),
            "C and D keep their own drafts": (
                c_draft.startswith("c-own:") and d_draft.startswith("d-own:")
            ),
            "typed into C then D": c_draft.removeprefix("c-own:")
            + d_draft.removeprefix("d-own:"),
        } == {
            "A stored draft": A_OWN,
            "B stored draft": B_LEFTOVER,
            "C and D keep their own drafts": True,
            "typed into C then D": "xy",
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    ["workspace_switch", "workspace_new_session", "failed_open_restore", "resume"],
)
async def test_workspace_switch_paths_bind_the_composer_during_a_sync_pass(
    path, monkeypatch
):
    """TASK-35640 AC#4: the other workspace switch paths bind at once too.

    ``_activate_console_session_for_workspace`` (switching to a workspace's
    chat, or creating one there), ``_restore_console_session_after_failed_open``
    and ``_resume_console_workspace_conversation`` all switch the store; with
    a sync pass in flight the composer kept B's draft under the new chat.
    (The browser open path is covered above.) The resume path loads its
    saved conversation through a stand-in loader and native hydration: what
    is under test is the draft binding after them.
    """
    host = _host()
    async with _running(host) as pilot:
        chats = await _two_chats(host, pilot)
        console, composer, store, a, b = (
            chats.console,
            chats.composer,
            chats.store,
            chats.a,
            chats.b,
        )
        workspace = console._workspace
        held_pass = _hold_sync_pass(console)
        console.run_worker(
            console._sync_native_console_chat_ui(),
            exclusive=True,
            group="console-sync",
        )
        await until(held_pass.entered.is_set)
        target, own = a.id, A_OWN
        if path == "workspace_switch":
            a.workspace_id = "ws-task-35640"
            workspace._activate_console_session_for_workspace("ws-task-35640")
        elif path == "workspace_new_session":
            workspace._activate_console_session_for_workspace("ws-task-35640-new")
            target, own = store.active_session_id, ""
            assert target not in (a.id, b.id)
        elif path == "resume":
            from tldw_chatbook.UI.Console_Modules import workspace as workspace_module

            saved = None
            native_hydrate = workspace_module.hydrate_console_session

            async def load(_app, conversation_id):
                return {
                    "conversation": {"id": conversation_id, "title": "Saved chat"},
                    "messages": [],
                }

            async def hydrate(**kwargs):
                nonlocal saved
                saved = await native_hydrate(**kwargs)
                store.set_session_draft(saved.id, "saved-own:")
                return saved

            monkeypatch.setattr(
                workspace_module, "load_console_conversation_tree", load
            )
            monkeypatch.setattr(workspace_module, "hydrate_console_session", hydrate)
            resumed = await workspace._resume_console_workspace_conversation(
                "conv-task-35640"
            )
            assert resumed is True
            assert saved is not None
            target, own = saved.id, "saved-own:"
        else:
            await workspace._restore_console_session_after_failed_open(store, a.id)
        assert store.active_session_id == target
        assert {
            "draft owner": console._console_visible_draft_session_id == target,
            "composer": composer.draft_text(),
            "B stored draft": store.session_draft(b.id),
        } == {"draft owner": True, "composer": own, "B stored draft": B_LEFTOVER}
        held_pass.release.set()
        await _sync_idle(console)
