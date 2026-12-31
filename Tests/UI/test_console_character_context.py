"""Task 4 contract tests for Console Character navigation."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import ClassVar

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, Input, Static

from Tests.UI.console_fixture_ownership import owned_console_apps  # noqa: F401
from Tests.UI.test_console_left_rail import make_console_pilot
from tldw_chatbook.Character_Chat.character_conversation_navigation import (
    CharacterConversationGroup,
    CharacterConversationPage,
    CharacterConversationRow,
    CharacterKeywordIndexStatus,
    CharacterRepairCandidate,
    CharacterRepairPage,
    LocalCharacterConversationTarget,
    ResolvedLocalCharacterKey,
    UnavailableCharacterReason,
    UnresolvedConversationKey,
)
from tldw_chatbook.Chat.console_conversation_activation import (
    CharacterConversationActivationRequest,
    ConsoleActivationResultKind,
    ConsoleConversationActivationResult,
)
from tldw_chatbook.Chat.console_rail_state import (
    CONSOLE_CHARACTER_DISCLOSURE_EXPLICIT_KEY,
    ConsoleRailPreferenceKey,
    build_console_rail_state,
    serialize_console_rail_stored_preferences,
)
from tldw_chatbook.Chat.console_switcher_state import ConsoleSwitcherCharacterResult
from tldw_chatbook.UI.Console_Modules.character_context import (
    CONSOLE_CHARACTER_GROUP_LIMIT,
    CONSOLE_CHARACTER_ROW_LIMIT,
    CONSOLE_CHARACTER_SEARCH_LIMIT,
    ConsoleCharacterContextController,
    ConsoleCharacterContextState,
    ConsoleCharacterFocusIdentity,
    ConsoleCharacterOperationPhase,
    ConsoleCharacterQueryHandoff,
    ConsoleCharacterQueryHandoffCapability,
    ConsoleCharacterScopeFingerprint,
    ConsoleCharacterUnavailableDetail,
)
from tldw_chatbook.UI.Navigation.character_conversation_navigation import (
    LibraryCharacterRepairContext,
    LibraryUnavailableConversationInspection,
    LibraryUnavailableConversationsBrowse,
    RoleplayCharacterConversationLink,
    RoleplayReturnTarget,
)
from tldw_chatbook.UI.Screens import chat_screen as chat_screen_module
from tldw_chatbook.Utils.input_validation import CONSOLE_SWITCHER_QUERY_MAX_LENGTH
from tldw_chatbook.Widgets.Console.console_character_context import (
    CONSOLE_CHARACTER_SEARCH_ID,
    ConsoleCharacterContext,
)

pytestmark = pytest.mark.bootstrap_profile


def _resolved(character_id: int, conversation_id: str) -> CharacterConversationRow:
    key = ResolvedLocalCharacterKey("authority", character_id)
    return CharacterConversationRow.resolved(
        LocalCharacterConversationTarget(key, conversation_id),
        character_label=f"Character {character_id}",
        title=f"Chat {conversation_id}",
        last_modified=f"2026-09-0{character_id}T12:00:00Z",
        created_at="2026-09-01T00:00:00Z",
    )


def _groups() -> tuple[CharacterConversationGroup, ...]:
    groups = []
    for character_id in range(1, 5):
        key = ResolvedLocalCharacterKey("authority", character_id)
        rows = tuple(_resolved(character_id, f"{character_id}-{n}") for n in range(5))
        groups.append(
            CharacterConversationGroup(
                key,
                f"Character {character_id}",
                rows,
                9,
                character_id == 1,
            )
        )
    return tuple(groups)


class _Service:
    recent_calls: ClassVar[list[tuple[int, int]]] = []
    search_calls: ClassVar[list[tuple[str, int]]] = []

    def __init__(self, _db, *, current_character=None):
        self.current_character = current_character

    def recent_groups(self, *, group_limit: int, row_limit: int):
        self.recent_calls.append((group_limit, row_limit))
        return _groups()[:group_limit]

    def ensure_keyword_index(self):
        return CharacterKeywordIndexStatus.READY

    def maintain_keyword_index(self):
        return None

    def keyword_search(self, query: str, *, limit: int):
        self.search_calls.append((query, limit))
        rows = tuple(_resolved(1, f"search-{n}") for n in range(12))
        return CharacterConversationPage(
            rows=rows[:limit],
            total=12,
            next_cursor=None,
            data_revision=7,
            keyword_status=CharacterKeywordIndexStatus.READY,
        )

    def refresh_unresolved_evidence(self, _key):
        return 3, "Historical Ada"

    def repair_candidates(self, _key, *, limit=20):
        return CharacterRepairPage((), 0, None)


def _controller(**overrides):
    async def activate(request, _cancel):
        return ConsoleConversationActivationResult(
            ConsoleActivationResultKind.OPENED, request.target, True
        )

    database = SimpleNamespace(
        get_local_authority_id=lambda: "authority",
        get_character_conversation_search_revision=lambda: 7,
    )
    params = {
        "database_accessor": lambda: database,
        "current_character_accessor": lambda: (1, "Character 1"),
        "open_conversation_accessor": lambda: None,
        "activate_target": activate,
        "navigate_roleplay": lambda _link: None,
        "navigate_repair": lambda _context: None,
        "navigate_inspection": lambda _link: None,
        "navigate_unavailable_browse": lambda _link: None,
        "navigate_roleplay_home": lambda: None,
        "navigate_library_home": lambda: None,
        "start_console": lambda _key, _database, _name, _guard: None,
        "service_factory": _Service,
    }
    params.update(overrides)
    return ConsoleCharacterContextController(**params)


@pytest.mark.asyncio
async def test_controller_enforces_four_by_five_and_eight_search_bounds() -> None:
    _Service.recent_calls.clear()
    _Service.search_calls.clear()
    controller = _controller()

    await controller.refresh()
    focus = ConsoleCharacterFocusIdentity("group", group_key=_groups()[0].key)
    controller.capture_browse(focus=focus, scroll_offset=6)
    await controller.search("needle")

    assert _Service.recent_calls == [
        (CONSOLE_CHARACTER_GROUP_LIMIT, CONSOLE_CHARACTER_ROW_LIMIT)
    ]
    assert _Service.search_calls == [("needle", CONSOLE_CHARACTER_SEARCH_LIMIT)]
    assert len(controller.state.groups) == 4
    assert all(len(group.rows) <= 5 for group in controller.state.groups)
    assert len(controller.state.search_rows) == 8
    assert all(row.selected_excerpt == "" for row in controller.state.search_rows)

    await controller.search("")
    assert controller.state.expanded_key == _groups()[0].key
    assert controller.state.restore_focus == focus
    assert controller.state.restore_scroll_offset == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("query", [None, 42, b"needle", "x" * 513, " " * 513])
async def test_character_query_validation_rejects_before_state_or_database(query):
    from tldw_chatbook.Utils.input_validation import validate_console_switcher_query

    with pytest.raises(ValueError):
        validate_console_switcher_query(query)
    controller = _controller()
    await controller.refresh()
    await controller.search("needle")
    before = controller.state
    generation = controller._generation
    _Service.search_calls.clear()
    with pytest.raises(ValueError):
        await controller.search(query)
    assert controller.state is before
    assert controller._generation == generation
    assert _Service.search_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query, expected", [(" " + "é" * 510 + " ", "é" * 510), ("  needle  ", "needle")]
)
async def test_character_query_validation_preserves_bounded_trimmed_keyword(
    query, expected
):
    from tldw_chatbook.Utils.input_validation import validate_console_switcher_query

    assert validate_console_switcher_query(query) == query
    controller = _controller()
    _Service.search_calls.clear()
    await controller.search(query)
    assert controller.state.query == expected
    assert _Service.search_calls == [(expected, 8)]


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["x" * 513, " " * 513, None, 42])
@pytest.mark.parametrize("previous_query", ["", "needle"])
async def test_widget_query_validation_preserves_search_and_clear(
    invalid, previous_query, monkeypatch
):
    from textual.widgets import Input

    activated = []

    async def activate(request, _cancel):
        activated.append(request)

    controller = _controller(activate_target=activate)
    app = _CharacterIdentityApp(controller)
    async with app.run_test(size=(80, 35)) as pilot:
        await pilot.pause()
        await controller.search(previous_query)
        await pilot.pause()
        widget = app.query_one(ConsoleCharacterContext)
        field = widget.query_one("#console-character-search", Input)
        field.focus()
        before = controller.state
        _Service.search_calls.clear()
        feedback = []
        monkeypatch.setattr(
            widget, "notify", lambda message, **kwargs: feedback.append(message)
        )
        if isinstance(invalid, str):
            field.value = invalid
        else:
            widget._search_changed(Input.Changed(field, invalid))
        await pilot.pause()
        assert controller.state is before
        assert _Service.search_calls == []
        assert len(feedback) == 1 and "512" in feedback[0] and len(feedback[0]) < 100
        assert invalid is None or str(invalid) not in feedback[0]
        assert field.value == previous_query == controller.state.query
        await pilot.press("enter")
        await pilot.pause()
        assert activated == []
        field.value = "  next  "
        await pilot.pause()
        assert controller.state.query == "next"
        assert _Service.search_calls == [("next", 8)]
        field = widget.query_one("#console-character-search", Input)
        field.focus()
        await pilot.press("escape")
        await pilot.pause()
        assert controller.state.query == ""
        assert len(widget.query(".console-character-group")) == 4


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_character_mount_loads_groups_without_duplicate_cold_resume_worker(
    monkeypatch,
):
    from tldw_chatbook.UI.Console_Modules.wiring import (
        _sync_character_context_presentation,
    )

    revision = [7]
    database = SimpleNamespace(
        get_local_authority_id=lambda: "authority",
        get_character_conversation_search_revision=lambda: revision[0],
    )
    original_build = chat_screen_module.build_console_controllers
    original_resume = chat_screen_module.ChatScreen.on_screen_resume
    original_worker = chat_screen_module.ChatScreen.run_worker
    refresh_workers = []
    recent_loads = []
    resuming = False

    class MountService(_Service):
        def recent_groups(self, *, group_limit, row_limit):
            recent_loads.append(revision[0])
            return super().recent_groups(group_limit=group_limit, row_limit=row_limit)

    def build(screen, *args, **kwargs):
        original_build(screen, *args, **kwargs)
        screen._character_context = _controller(
            database_accessor=lambda: database,
            service_factory=MountService,
            state_changed=lambda state: _sync_character_context_presentation(
                screen, state
            ),
        )

    def resume(screen):
        nonlocal resuming
        resuming = True
        try:
            original_resume(screen)
        finally:
            resuming = False

    def run_worker(screen, work, *args, **kwargs):
        if resuming and kwargs.get("group") == "console-character-context-refresh":
            refresh_workers.append(work)
        return original_worker(screen, work, *args, **kwargs)

    monkeypatch.setattr(chat_screen_module, "build_console_controllers", build)
    monkeypatch.setattr(chat_screen_module.ChatScreen, "on_screen_resume", resume)
    monkeypatch.setattr(chat_screen_module.ChatScreen, "run_worker", run_worker)
    async with make_console_pilot(size=(120, 50)) as pilot:
        screen = pilot.app.screen

        async def settled_groups() -> int:
            # sync_state recomposes on a spawned task; a state published just
            # before the poll wakes is not in the DOM yet (flaky on dev too).
            widget = screen.query_one(ConsoleCharacterContext)
            for _ in range(40):
                if not widget._render_tasks:
                    break
                await pilot.pause(0.05)
            return len(screen.query(".console-character-group"))

        for _ in range(40):
            if screen._character_context.state.groups:
                break
            await pilot.pause(0.05)
        assert await settled_groups() == 4
        assert screen._character_context.state.scope_fingerprint.data_revision == 7
        # Until the mount's own resume has run, ours folds into it and starts no read.
        for _ in range(200):
            if screen._console_attach_reconciled:
                break
            await pilot.pause(0.05)
        assert screen._console_attach_reconciled
        assert refresh_workers == []
        assert recent_loads == [7]
        revision[0] = 8
        screen.on_screen_resume()
        for _ in range(40):
            await pilot.pause(0.05)
            if screen._character_context.state.scope_fingerprint.data_revision == 8:
                break
        assert len(refresh_workers) == 1
        assert screen._character_context.state.scope_fingerprint.data_revision == 8
        assert await settled_groups() == 4
        assert recent_loads == [7, 8]


@pytest.mark.asyncio
async def test_resume_read_queues_behind_a_running_passive_read(monkeypatch) -> None:
    """A Console return mid-read still gets its forced-fresh Character read."""
    from tldw_chatbook.UI.Console_Modules import character_context, wiring

    order: list[str] = []
    passive_done = asyncio.Event()
    started: list[asyncio.Task] = []
    screen = SimpleNamespace(
        is_attached=True,
        app=SimpleNamespace(_exit=False),
        _character_context=SimpleNamespace(
            state=SimpleNamespace(phase=ConsoleCharacterOperationPhase.REFRESHING)
        ),
        run_worker=lambda work, **_kwargs: started.append(asyncio.ensure_future(work())),
    )

    async def wait_passive():
        await passive_done.wait()
        order.append("passive")

    screen.workers = [
        SimpleNamespace(
            node=screen,
            group="console-character-context-refresh",
            is_finished=False,
            wait=wait_passive,
        )
    ]

    async def resume_read(_controller, _screen):
        order.append("resume")

    monkeypatch.setattr(character_context, "character_view_resume_work", resume_read)
    wiring.request_console_character_context_refresh(screen)
    assert started == []  # passive reads still coalesce
    wiring.request_console_character_context_refresh(screen, resumed=True)
    assert len(started) == 1
    await asyncio.sleep(0)
    assert order == []
    passive_done.set()
    await started[0]
    assert order == ["passive", "resume"]


@pytest.mark.asyncio
async def test_cancelled_resume_read_does_not_run_after_its_wait(monkeypatch) -> None:
    """Quit's drain cancels a queued resume read; Worker.wait() must not hide it."""
    from textual.worker import WorkerCancelled

    from tldw_chatbook.UI.Console_Modules import character_context, wiring

    reads: list[str] = []
    started: list[asyncio.Task] = []
    waiting = asyncio.Event()
    screen = SimpleNamespace(
        is_attached=True,
        app=SimpleNamespace(_exit=False),
        _character_context=SimpleNamespace(
            state=SimpleNamespace(phase=ConsoleCharacterOperationPhase.REFRESHING)
        ),
        run_worker=lambda work, **_kwargs: started.append(asyncio.ensure_future(work())),
    )

    async def wait_like_textual():
        waiting.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise WorkerCancelled("cancelled") from None  # Worker.wait()'s shape

    screen.workers = [
        SimpleNamespace(
            node=screen,
            group="console-character-context-refresh",
            is_finished=False,
            wait=wait_like_textual,
        )
    ]

    async def resume_read(_controller, _screen):
        reads.append("resume")

    monkeypatch.setattr(character_context, "character_view_resume_work", resume_read)
    wiring.request_console_character_context_refresh(screen, resumed=True)
    await waiting.wait()
    started[0].cancel()
    with pytest.raises(asyncio.CancelledError):
        await started[0]
    assert reads == []


def test_accordion_keeps_at_most_one_stable_typed_key_expanded() -> None:
    controller = _controller()
    controller._publish(ConsoleCharacterContextState(groups=_groups()))

    controller.toggle_group(_groups()[1].key)
    assert controller.state.expanded_key == ResolvedLocalCharacterKey("authority", 2)
    controller.toggle_group(_groups()[2].key)
    assert controller.state.expanded_key == ResolvedLocalCharacterKey("authority", 3)
    controller.toggle_group(_groups()[2].key)
    assert controller.state.expanded_key is None


def test_character_disclosure_new_explicit_and_legacy_rules() -> None:
    key = ConsoleRailPreferenceKey("global", "layout", "key")

    assert (
        build_console_rail_state(
            preference_key=key,
            stored_preferences={},
            character_context_exists=True,
        ).character_open
        is True
    )


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_canonical_writer_persists_first_use_close_reopen_and_legacy(
    monkeypatch,
) -> None:
    from copy import deepcopy

    from Tests.UI.test_console_inspector_compact_access import (
        _stored_rail_preferences,
    )

    key = ConsoleRailPreferenceKey("global", "layout", "key")

    async with make_console_pilot(size=(120, 40)) as pilot:
        screen = pilot.app.screen
        app = screen.app_instance
        screen._character_context._publish(
            ConsoleCharacterContextState(groups=_groups(), data_revision=7)
        )
        await pilot.pause()
        assert screen._current_console_rail_state().character_open is True

        screen._toggle_console_rail_section("character", next_open=False)
        stored = _stored_rail_preferences(app)
        assert stored["character_open"] is False
        assert stored[CONSOLE_CHARACTER_DISCLOSURE_EXPLICIT_KEY] is True
        assert screen._current_console_rail_state().character_open is False

        screen._toggle_console_rail_section("character", next_open=True)
        stored = _stored_rail_preferences(app)
        assert stored["character_open"] is True
        assert stored[CONSOLE_CHARACTER_DISCLOSURE_EXPLICIT_KEY] is True

        rail_key = next(iter(app.app_config["console"]["rail_state"]))
        legacy = deepcopy(stored)
        legacy["character_open"] = False
        legacy.pop(CONSOLE_CHARACTER_DISCLOSURE_EXPLICIT_KEY)
        app.app_config["console"]["rail_state"][rail_key] = legacy
        screen._toggle_console_rail_section("details", next_open=True)
        stored = _stored_rail_preferences(app)
        assert stored["character_open"] is False
        assert CONSOLE_CHARACTER_DISCLOSURE_EXPLICIT_KEY not in stored

        writes: list[dict[str, bool]] = []
        monkeypatch.setattr(
            type(screen),
            "_save_console_rail_preferences",
            lambda _screen, _key, payload, **_kwargs: writes.append(dict(payload)),
        )
        await pilot.resize_terminal(52, 20)
        await pilot.pause(0.2)
        assert writes == []
    assert (
        build_console_rail_state(
            preference_key=key,
            stored_preferences={
                "character_open": False,
                CONSOLE_CHARACTER_DISCLOSURE_EXPLICIT_KEY: True,
            },
            character_context_exists=True,
        ).character_open
        is False
    )
    assert (
        build_console_rail_state(
            preference_key=key,
            stored_preferences={"character_open": True},
            character_context_exists=False,
            available_columns=52,
        ).character_open
        is True
    )
    assert "character_open" not in serialize_console_rail_stored_preferences(None)
    assert (
        serialize_console_rail_stored_preferences(
            {CONSOLE_CHARACTER_DISCLOSURE_EXPLICIT_KEY: True}
        )["character_open"]
        is False
    )


class _CharacterApp(App):
    def __init__(self, controller, state):
        super().__init__()
        self.controller = controller
        self.state = state
        controller._publish(state)

    def compose(self) -> ComposeResult:
        widget = ConsoleCharacterContext(self.controller)
        widget._state = self.state
        yield widget


class _CharacterIdentityApp(App):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.identity = Static()

    def compose(self) -> ComposeResult:
        yield self.identity
        widget = ConsoleCharacterContext(
            self.controller,
            identity_state=self.identity,
        )
        self.controller._state_changed = widget.sync_state
        yield widget


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("current", "open_conversation_id", "groups", "expected"),
    [
        (
            None,
            "ordinary-open",
            _groups(),
            "No current character · Local · No open chat",
        ),
        (
            (9, "Zero"),
            None,
            (
                CharacterConversationGroup(
                    ResolvedLocalCharacterKey("authority", 9),
                    "Zero",
                    (),
                    0,
                    True,
                ),
            ),
            "Zero · Local · No open chat",
        ),
        ((1, "Saved"), None, _groups(), "Saved · Local · No open chat"),
        ((1, "Open"), "1-1", _groups(), "Open · Local · Open"),
    ],
)
async def test_identity_line_uses_only_owner_current_and_exact_open_state(
    current,
    open_conversation_id,
    groups,
    expected,
) -> None:
    class IdentityService(_Service):
        def recent_groups(self, *, group_limit: int, row_limit: int):
            return groups[:group_limit]

    controller = _controller(
        current_character_accessor=lambda: current,
        open_conversation_accessor=lambda: open_conversation_id,
        service_factory=IdentityService,
    )
    app = _CharacterIdentityApp(controller)
    async with app.run_test(size=(80, 35)) as pilot:
        await controller.refresh()
        await pilot.pause()
        assert str(app.identity.render()) == expected
        visual = app.identity.visual
        widget = app.query_one(ConsoleCharacterContext)
        app.identity.tooltip = "stale tooltip"
        for _ in range(3):
            widget._sync_identity_line()
        assert app.identity.visual is visual
        assert app.identity.tooltip == expected


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_production_avatar_repaint_never_overwrites_identity_variants(
    monkeypatch,
) -> None:
    from tldw_chatbook.UI.Console_Modules import wiring

    variants = (
        (None, "", "No current character · Local · No open chat"),
        ((9, "Zero"), "", "Zero · Local · No open chat"),
        ((1, "Saved"), "", "Saved · Local · No open chat"),
        ((1, "Open"), "1-1", "Open · Local · Open"),
    )
    async with make_console_pilot(size=(120, 40)) as pilot:
        screen = pilot.app.screen
        # The identity line lives in the Character body, which renders only
        # while it can be seen (TASK-35970); open it so every variant shows.
        if not screen.query_one("#console-rail-section-body-character").display:
            from Tests.UI.test_console_left_rail import _click_rail_toggle

            await _click_rail_toggle(pilot, "character")
        # A background check would rightly replace each pushed scope with the
        # Console's real one: hold new checks and let a running one finish.
        monkeypatch.setattr(
            wiring, "request_console_character_context_refresh", lambda *_a, **_k: None
        )
        for worker in list(screen.workers):
            if worker.group == "console-character-context-refresh":
                await worker.wait()
        for current, open_id, expected in variants:
            character_id = None if current is None else current[0]
            character_label = "" if current is None else current[1]
            state = replace(
                screen._character_context.state,
                scope_fingerprint=ConsoleCharacterScopeFingerprint(
                    database_identity=1,
                    data_authority_id="authority",
                    data_revision=7,
                    current_character_id=character_id,
                    current_character_label=character_label,
                    open_conversation_id=open_id,
                ),
            )
            screen._character_context._publish(state)
            await pilot.pause()

            await screen._render_character_avatar_into_section(
                spec=None,
                name="Avatar painter must not own identity",
                manual_label="Happy",
                is_current=lambda: True,
            )
            await pilot.pause()

            identity = screen.query_one("#console-character-identity", Static)
            assert str(identity.renderable) == expected


def test_character_picker_invalidates_context_before_current_mutation() -> None:
    calls: list[str] = []

    async def apply(_choice) -> None:
        calls.append("mutated")

    def run_worker(coroutine, **_kwargs) -> None:
        calls.append("scheduled")
        coroutine.close()

    screen = SimpleNamespace(
        _character_context=SimpleNamespace(
            invalidate_scope=lambda: calls.append("invalidated")
        ),
        _character=SimpleNamespace(_apply_console_character_choice_async=apply),
        run_worker=run_worker,
    )

    chat_screen_module.ChatScreen._apply_console_character_choice(
        screen,
        SimpleNamespace(),
    )

    assert calls == ["invalidated", "scheduled"]


@pytest.mark.asyncio
async def test_start_current_invalidates_context_before_current_mutation() -> None:
    calls: list[tuple[str, bool]] = []
    controller = None

    async def start(_key, _database, _name: str, _guard) -> None:
        assert controller is not None
        calls.append(("mutated", controller.state.scope_fingerprint is None))

    controller = _controller(start_console=start)
    await controller.refresh()
    group = _groups()[0]

    await controller.start_current(group)

    assert calls == [("mutated", True)]


@pytest.mark.asyncio
async def test_mounted_widget_has_four_headers_five_rows_and_no_future_handoff_copy() -> (
    None
):
    state = ConsoleCharacterContextState(
        groups=_groups(), expanded_key=_groups()[0].key, data_revision=7
    )
    app = _CharacterApp(_controller(), state)
    async with app.run_test(size=(72, 35)) as pilot:
        await pilot.pause()
        assert len(app.screen.query(".console-character-group")) == 4
        assert len(app.screen.query(".console-character-row")) == 5
        assert "Continue search in Character chats" not in str(app.screen.render())
        assert "View all 9 in Roleplay" in str(
            app.screen.query_one(
                f"#{ConsoleCharacterContext.action_dom_id('view-all', _groups()[0].key)}"
            ).label
        )


@pytest.mark.asyncio
async def test_unavailable_row_is_repair_only_and_zero_chat_current_can_start() -> None:
    unresolved = UnresolvedConversationKey("authority", "lost")
    unavailable = CharacterConversationGroup(
        unresolved,
        "Chats with unavailable characters",
        (
            CharacterConversationRow.unavailable(
                unresolved,
                reason=UnavailableCharacterReason.MISSING_CARD,
                character_label="Historical Ada",
                title="Lost chat",
                last_modified="2026-09-03T12:00:00Z",
                created_at="2026-09-01T00:00:00Z",
            ),
        ),
        1,
        False,
    )
    current = CharacterConversationGroup(
        ResolvedLocalCharacterKey("authority", 1), "Ada", (), 0, True
    )
    state = ConsoleCharacterContextState(
        groups=(current, unavailable), expanded_key=current.key
    )
    app = _CharacterApp(_controller(), state)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.controller._publish(state)
        app.screen.query_one(ConsoleCharacterContext).sync_state(state)
        await pilot.pause()
        assert app.screen.query_one(
            f"#{ConsoleCharacterContext.action_dom_id('start', current.key)}"
        )
        assert "No chats with Ada yet" == str(
            app.screen.query_one(".console-character-empty").renderable
        )
        assert not app.screen.query(
            f"#{ConsoleCharacterContext.action_dom_id('view-all', current.key)}"
        )
        await pilot.click(f"#{ConsoleCharacterContext.group_dom_id(unavailable.key)}")
        await pilot.pause()
        assert "Card missing" in str(
            app.screen.query_one(
                f"#{ConsoleCharacterContext.row_dom_id(unavailable.rows[0].row_key)}"
            ).label
        )
        assert "View all 1 in Library" in str(
            app.screen.query_one(
                f"#{ConsoleCharacterContext.action_dom_id('view-all', unavailable.key)}"
            ).label
        )


@pytest.mark.asyncio
async def test_controller_routes_only_typed_activation_roleplay_and_repair() -> None:
    activations: list[CharacterConversationActivationRequest] = []
    roleplay: list[RoleplayCharacterConversationLink] = []
    repairs: list[LibraryCharacterRepairContext] = []
    inspections: list[LibraryUnavailableConversationInspection] = []
    unavailable_browses: list[LibraryUnavailableConversationsBrowse] = []

    async def activate(request, _cancel):
        activations.append(request)
        return ConsoleConversationActivationResult(
            ConsoleActivationResultKind.OPENED,
            request.target,
            True,
        )

    controller = _controller(
        activate_target=activate,
        navigate_roleplay=roleplay.append,
        navigate_repair=repairs.append,
        navigate_inspection=inspections.append,
        navigate_unavailable_browse=unavailable_browses.append,
        service_factory=type(
            "CandidateService",
            (_Service,),
            {
                "repair_candidates": lambda self, _key, *, limit=20: (
                    CharacterRepairPage(
                        (
                            CharacterRepairCandidate(
                                ResolvedLocalCharacterKey("authority", 7),
                                "Replacement",
                                1,
                            ),
                        ),
                        1,
                        None,
                    )
                )
            },
        ),
    )
    controller._publish(
        ConsoleCharacterContextState(
            groups=_groups(),
            expanded_key=_groups()[0].key,
            data_revision=7,
        )
    )
    target = _groups()[0].rows[0].target
    assert target is not None

    await controller.activate(target)
    await controller.view_group(_groups()[0])
    unresolved = UnresolvedConversationKey("authority", "lost")
    await controller.open_unavailable(unresolved, row_key="lost-row")
    await controller.repair_unavailable(unresolved, row_key="lost-row")
    unavailable_group = CharacterConversationGroup(
        unresolved,
        "Chats with unavailable characters",
        (
            CharacterConversationRow.unavailable(
                unresolved,
                reason=UnavailableCharacterReason.MISSING_CARD,
                character_label="Historical Ada",
                title="Lost chat",
                last_modified="2026-09-03T12:00:00Z",
                created_at="2026-09-01T00:00:00Z",
            ),
        ),
        9,
        False,
    )
    controller.select_unavailable(unavailable_group.rows[0].row_key)
    await controller.view_group(unavailable_group)

    assert activations == [
        CharacterConversationActivationRequest(target, "authority", 7)
    ]
    assert roleplay == [
        RoleplayCharacterConversationLink(
            character=_groups()[0].key,
            return_target=RoleplayReturnTarget.console_context_character(),
        )
    ]
    assert inspections == [
        LibraryUnavailableConversationInspection(
            unresolved=unresolved,
            return_target=RoleplayReturnTarget.console_context_character(),
        )
    ]
    assert repairs == [
        LibraryCharacterRepairContext(
            unresolved=unresolved,
            expected_conversation_version=3,
            historical_display_snapshot="Historical Ada",
            return_target=RoleplayReturnTarget.console_context_character(),
        )
    ]
    assert unavailable_browses == [
        LibraryUnavailableConversationsBrowse(
            selected=unresolved,
            return_target=RoleplayReturnTarget.console_context_character(),
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("resolved", [False, True])
@pytest.mark.parametrize("accepted", [False, True])
async def test_switcher_recovery_uses_exact_task3_inspection_and_return_anchor(
    resolved: bool,
    accepted: bool,
) -> None:
    from tldw_chatbook.Constants import LIBRARY_NAV_CONTEXT_CHARACTER_INSPECTION
    from tldw_chatbook.UI.Navigation.character_conversation_navigation import (
        deserialize_library_unavailable_inspection,
    )

    controller = _controller()
    messages = []
    posted = asyncio.Event()

    def post_message(message):
        messages.append(message)
        posted.set()
        return True

    unresolved = UnresolvedConversationKey("authority", "lost")
    target = LocalCharacterConversationTarget(
        ResolvedLocalCharacterKey("authority", 7), "lost"
    )
    result = ConsoleSwitcherCharacterResult(
        row_key="exact-row",
        target=target if resolved else None,
        unresolved=None if resolved else unresolved,
        character_label="Historical Ada",
        title="Lost chat",
        relative_time="1d",
        absolute_time="Updated 2026-09-03 12:00 UTC",
        selected_excerpt="",
    )
    owner = SimpleNamespace(_character_context=controller, post_message=post_message)
    recovery = asyncio.create_task(
        chat_screen_module.ChatScreen._open_console_character_library(owner, result)
    )
    waiting = asyncio.create_task(posted.wait())
    try:
        await asyncio.wait({recovery, waiting}, return_when=asyncio.FIRST_COMPLETED)
        assert posted.is_set(), "Recovery must dispatch completion-aware navigation"
        assert not recovery.done(), "Posting does not prove route acceptance"
        message = messages[0]
        assert deserialize_library_unavailable_inspection(
            message.screen_context[LIBRARY_NAV_CONTEXT_CHARACTER_INSPECTION]
        ) == LibraryUnavailableConversationInspection(
            unresolved, RoleplayReturnTarget.console_context_character()
        )
        message.report_completion(accepted)
        message.report_completion(not accepted)
        assert await recovery is accepted
    finally:
        for task in (recovery, waiting):
            if not task.done():
                task.cancel()
        await asyncio.gather(recovery, waiting, return_exceptions=True)


@pytest.mark.asyncio
async def test_scope_fingerprint_refreshes_current_profile_revision_and_activation() -> (
    None
):
    calls: list[ResolvedLocalCharacterKey | None] = []
    current = {"value": (1, "Ada")}
    database = SimpleNamespace(
        authority="authority",
        revision=7,
        get_local_authority_id=lambda: database.authority,
        get_character_conversation_search_revision=lambda: database.revision,
    )

    class ScopeService(_Service):
        def recent_groups(self, *, group_limit: int, row_limit: int):
            calls.append(self.current_character)
            return _groups()[:group_limit]

    controller = _controller(
        database_accessor=lambda: database,
        current_character_accessor=lambda: current["value"],
        service_factory=ScopeService,
    )
    await controller.refresh_if_scope_changed()
    await controller.refresh_if_scope_changed()
    assert len(calls) == 1

    current["value"] = (2, "Bea")
    await controller.refresh_if_scope_changed()
    database.revision = 8
    await controller.refresh_if_scope_changed()
    database.authority = "authority-2"
    await controller.refresh_if_scope_changed()
    assert [key.character_id if key else None for key in calls] == [1, 2, 2, 2]
    assert controller.state.scope_fingerprint is not None
    assert controller.state.scope_fingerprint.data_authority_id == "authority-2"

    target = LocalCharacterConversationTarget(
        ResolvedLocalCharacterKey("authority-2", 2), "after-open"
    )
    controller._publish(
        replace(controller.state, data_revision=8, scope_fingerprint=None)
    )
    await controller.activate(target, row_key="activation-row")
    assert len(calls) == 5


@pytest.mark.asyncio
async def test_scope_capture_retries_when_database_switches_during_revision_read() -> (
    None
):
    """Catch a pre-await database identity being committed after profile switch."""

    entered = threading.Event()
    release = threading.Event()

    class Database:
        def __init__(self, authority: str, *, block: bool = False) -> None:
            self.authority = authority
            self.block = block

        def get_local_authority_id(self) -> str:
            if self.block:
                entered.set()
                assert release.wait(2)
            return self.authority

        def get_character_conversation_search_revision(self) -> int:
            return 7

    old = Database("old-authority")
    new = Database("new-authority")
    active = {"database": old}
    calls: list[str] = []

    class ScopeService(_Service):
        def __init__(self, database, *, current_character=None):
            super().__init__(database, current_character=current_character)
            calls.append(database.authority)

    controller = _controller(
        database_accessor=lambda: active["database"],
        service_factory=ScopeService,
    )
    await controller.refresh()
    old.block = True
    pending = asyncio.create_task(controller.refresh_if_scope_changed())
    assert await asyncio.to_thread(entered.wait, 2)
    active["database"] = new
    release.set()

    assert await pending is True
    assert controller.state.scope_fingerprint is not None
    assert controller.state.scope_fingerprint.data_authority_id == "new-authority"
    assert calls[-1] == "new-authority"


@pytest.mark.asyncio
async def test_scope_capture_retries_when_current_character_switches_during_read() -> (
    None
):
    """Catch a pre-await character identity being retained after session switch."""

    entered = threading.Event()
    release = threading.Event()

    class Database:
        block = False

        def get_local_authority_id(self) -> str:
            if self.block:
                entered.set()
                assert release.wait(2)
            return "authority"

        def get_character_conversation_search_revision(self) -> int:
            return 7

    database = Database()
    current = {"value": (1, "Ada")}
    calls: list[int | None] = []

    class ScopeService(_Service):
        def recent_groups(self, *, group_limit: int, row_limit: int):
            calls.append(
                None
                if self.current_character is None
                else self.current_character.character_id
            )
            return _groups()[:group_limit]

    controller = _controller(
        database_accessor=lambda: database,
        current_character_accessor=lambda: current["value"],
        service_factory=ScopeService,
    )
    await controller.refresh()
    database.block = True
    pending = asyncio.create_task(controller.refresh_if_scope_changed())
    assert await asyncio.to_thread(entered.wait, 2)
    current["value"] = (2, "Bea")
    release.set()

    assert await pending is True
    assert controller.state.scope_fingerprint is not None
    assert controller.state.scope_fingerprint.current_character_id == 2
    assert calls[-1] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mutated_member", ["authority", "revision"])
async def test_scope_capture_retries_same_handle_metadata_mutation_across_await(
    mutated_member: str,
) -> None:
    """Every database-owned fingerprint member is recaptured after the await."""

    entered = threading.Event()
    release = threading.Event()

    class Database:
        authority = "old-authority"
        revision = 7
        block_member = ""
        blocked_once = False

        def _read(self, member: str):
            value = getattr(self, member)
            if self.block_member == member and not self.blocked_once:
                self.blocked_once = True
                entered.set()
                assert release.wait(2)
            return value

        def get_local_authority_id(self) -> str:
            return str(self._read("authority"))

        def get_character_conversation_search_revision(self) -> int:
            return int(self._read("revision"))

    database = Database()
    controller = _controller(database_accessor=lambda: database)
    await controller.refresh()
    database.block_member = mutated_member
    database.blocked_once = False
    pending = asyncio.create_task(controller.refresh_if_scope_changed())
    assert await asyncio.to_thread(entered.wait, 2)
    if mutated_member == "authority":
        database.authority = "new-authority"
    else:
        database.revision = 8
    release.set()

    assert await pending is True
    assert controller.state.scope_fingerprint is not None
    assert controller.state.scope_fingerprint.data_authority_id == database.authority
    assert controller.state.scope_fingerprint.data_revision == database.revision


@pytest.mark.asyncio
async def test_character_scope_retires_cold_handles_without_wal_truncation(
    tmp_path, monkeypatch
) -> None:
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(tmp_path / "character-scope.sqlite", "character-scope")
    try:
        expected = (
            db.get_local_authority_id(),
            db.get_character_conversation_search_revision(),
        )
        main_connection = db.get_connection()
        statements: list[str] = []
        connections = {}
        get_connection = db.get_connection

        def observe_connection():
            connection = get_connection()
            connection.set_trace_callback(statements.append)
            connections[id(connection)] = connection
            return connection

        monkeypatch.setattr(db, "get_connection", observe_connection)
        fingerprint = await _controller(database_accessor=lambda: db)._fingerprint()
        assert (fingerprint.data_authority_id, fingerprint.data_revision) == expected
        # Dev reads the before/after scope pair on one cold handle (TASK-35961).
        assert len(connections) == 1
        assert db.registered_connection_count() == 1
        assert main_connection.execute("SELECT 1").fetchone()[0] == 1
        assert not any(
            "wal_checkpoint" in statement.lower() for statement in statements
        )
    finally:
        with db.quiesce_connections(timeout_seconds=5):
            pass
        assert db.registered_connection_count() == 0


@pytest.mark.asyncio
async def test_stable_scope_metadata_exception_settles_idle_retryable_error() -> None:
    class Database:
        fail = False

        def get_local_authority_id(self) -> str:
            if self.fail:
                raise RuntimeError("metadata unavailable")
            return "authority"

        def get_character_conversation_search_revision(self) -> int:
            return 7

    database = Database()
    controller = _controller(database_accessor=lambda: database)
    await controller.refresh()
    database.fail = True

    await controller.refresh()

    assert controller.state.phase is ConsoleCharacterOperationPhase.IDLE
    assert controller.state.loading is False
    assert controller.state.error == "Could not load local character chats · Retry"


@pytest.mark.asyncio
async def test_search_scope_metadata_exception_settles_idle_retryable_error() -> None:
    """A stable metadata failure cannot leave Keyword search latched busy."""

    class Database:
        fail = False

        def get_local_authority_id(self) -> str:
            if self.fail:
                raise RuntimeError("metadata unavailable")
            return "authority"

        def get_character_conversation_search_revision(self) -> int:
            return 7

    database = Database()
    controller = _controller(database_accessor=lambda: database)
    await controller.refresh()
    groups = controller.state.groups
    database.fail = True

    await controller.search("needle")

    assert controller.state.phase is ConsoleCharacterOperationPhase.IDLE
    assert controller.state.loading is False
    assert controller.state.operation_row_key == ""
    assert controller.state.error == "Could not search local character chats · Retry"
    assert controller.state.query == "needle"
    assert controller.state.search_rows == ()
    assert controller.state.groups == groups


@pytest.mark.asyncio
async def test_repair_scope_metadata_exception_settles_idle_retryable_error() -> None:
    """A stable metadata failure cannot leave Library repair latched busy."""

    class Database:
        fail = False

        def get_local_authority_id(self) -> str:
            if self.fail:
                raise RuntimeError("metadata unavailable")
            return "authority"

        def get_character_conversation_search_revision(self) -> int:
            return 7

    database = Database()
    controller = _controller(database_accessor=lambda: database)
    await controller.refresh()
    previous_details = controller.state.unavailable_details
    database.fail = True

    repaired = await controller.repair_unavailable(
        UnresolvedConversationKey("authority", "lost"),
        row_key="lost-row",
    )

    assert repaired is False
    assert controller.state.phase is ConsoleCharacterOperationPhase.IDLE
    assert controller.state.loading is False
    assert controller.state.operation_row_key == ""
    assert controller.state.error == "Could not refresh Library details · Retry"
    assert controller.state.unavailable_details == previous_details


@pytest.mark.asyncio
async def test_replaced_closed_database_error_never_paints_new_profile() -> None:
    """Catch an exception from a replaced handle becoming the new profile's error."""

    entered = threading.Event()
    release = threading.Event()

    class OldDatabase:
        closed = False

        def get_local_authority_id(self) -> str:
            entered.set()
            assert release.wait(2)
            if self.closed:
                raise RuntimeError("closed old database")
            return "old-authority"

        def get_character_conversation_search_revision(self) -> int:
            return 7

    new = SimpleNamespace(
        authority="new-authority",
        get_local_authority_id=lambda: "new-authority",
        get_character_conversation_search_revision=lambda: 8,
    )
    old = OldDatabase()
    active = {"database": old}
    controller = _controller(database_accessor=lambda: active["database"])
    pending = asyncio.create_task(controller.refresh())
    assert await asyncio.to_thread(entered.wait, 2)
    active["database"] = new
    old.closed = True
    release.set()

    await pending
    assert controller.state.error == ""
    assert controller.state.scope_fingerprint is not None
    assert controller.state.scope_fingerprint.data_authority_id == "new-authority"


@pytest.mark.asyncio
async def test_semantic_focus_survives_reorder_and_falls_back_to_group() -> None:
    groups = _groups()[:2]
    state = ConsoleCharacterContextState(
        groups=groups,
        expanded_key=groups[0].key,
        data_revision=7,
    )
    app = _CharacterApp(_controller(), state)
    async with app.run_test(size=(80, 35)) as pilot:
        await pilot.pause()
        row_key = groups[0].rows[1].row_key
        row = app.screen.query_one(f"#{ConsoleCharacterContext.row_dom_id(row_key)}")
        row.focus()
        await pilot.pause()
        reordered_group = replace(
            groups[0], rows=(groups[0].rows[1], groups[0].rows[0], *groups[0].rows[2:])
        )
        reordered = ConsoleCharacterContextState(
            groups=(groups[1], reordered_group),
            expanded_key=reordered_group.key,
            data_revision=8,
        )
        app.screen.query_one(ConsoleCharacterContext).sync_state(reordered)
        await pilot.pause()
        assert getattr(
            app.screen.focused, "id", None
        ) == ConsoleCharacterContext.row_dom_id(row_key)

        disappeared = replace(
            reordered, groups=(groups[1], replace(reordered_group, rows=()))
        )
        app.screen.query_one(ConsoleCharacterContext).sync_state(disappeared)
        await pilot.pause()
        assert getattr(
            app.screen.focused, "id", None
        ) == ConsoleCharacterContext.group_dom_id(reordered_group.key)


@pytest.mark.asyncio
async def test_unavailable_detail_reason_exact_open_and_candidate_gated_repair() -> (
    None
):
    unresolved = UnresolvedConversationKey("authority", "lost")
    row = CharacterConversationRow.unavailable(
        unresolved,
        reason=UnavailableCharacterReason.DELETED_CARD,
        character_label="Historical Ada",
        title="Lost chat",
        last_modified="2026-09-03T12:00:00Z",
        created_at="2026-09-01T00:00:00Z",
    )
    group = CharacterConversationGroup(
        unresolved, "Chats with unavailable characters", (row,), 1, False
    )
    context = LibraryCharacterRepairContext(
        unresolved=unresolved,
        expected_conversation_version=3,
        historical_display_snapshot="Historical Ada",
        return_target=RoleplayReturnTarget.console_context_character(),
    )
    inspections: list[LibraryUnavailableConversationInspection] = []
    state = ConsoleCharacterContextState(
        groups=(group,),
        expanded_key=unresolved,
        unavailable_details=(
            ConsoleCharacterUnavailableDetail(
                row_key=row.row_key,
                reason_copy="Card deleted",
                context=context,
                candidate_count=0,
            ),
        ),
        selected_unavailable_row_key=row.row_key,
    )
    controller = _controller(navigate_inspection=inspections.append)
    app = _CharacterApp(controller, state)
    async with app.run_test(size=(80, 35)) as pilot:
        await pilot.pause()
        controller._publish(state)
        app.screen.query_one(ConsoleCharacterContext).sync_state(state)
        await pilot.pause()
        assert (
            str(
                app.screen.query_one("#console-character-unavailable-reason").renderable
            )
            == "Card deleted"
        )
        assert app.screen.query_one("#console-character-open-library")
        assert not app.screen.query("#console-character-repair-library")
        app.screen.query_one("#console-character-open-library", Button).press()
        await pilot.pause()
        assert inspections == [
            LibraryUnavailableConversationInspection(
                unresolved=unresolved,
                return_target=RoleplayReturnTarget.console_context_character(),
            )
        ]

    candidate = CharacterRepairCandidate(
        ResolvedLocalCharacterKey("authority", 7), "Replacement", 1
    )

    class CandidateService(_Service):
        def repair_candidates(self, _key, *, limit=20):
            assert limit == 20
            return CharacterRepairPage((candidate,), 27, 1)

    controller = _controller(service_factory=CandidateService)
    controller._publish(replace(state, unavailable_details=()))
    await controller.refresh_unavailable_details((group,))
    assert controller.state.unavailable_details[0].candidate_count == 27
    repairs = []
    controller._navigate_repair = repairs.append
    assert await controller.repair_unavailable(unresolved, row_key=row.row_key)
    assert controller.state.unavailable_details[0].candidate_count == 27
    assert repairs[0].unresolved == unresolved


@pytest.mark.asyncio
async def test_opening_phase_preserves_row_blocks_duplicates_and_escape_cancels() -> (
    None
):
    entered = asyncio.Event()
    release = asyncio.Event()
    cancellations: list[asyncio.Event] = []

    async def activate(request, cancellation):
        cancellations.append(cancellation)
        entered.set()
        await release.wait()
        return ConsoleConversationActivationResult(
            ConsoleActivationResultKind.CANCELLED_PRECOMMIT
            if cancellation.is_set()
            else ConsoleActivationResultKind.OPENED,
            request.target,
            False,
        )

    state = ConsoleCharacterContextState(
        groups=_groups(), expanded_key=_groups()[0].key, data_revision=7
    )
    controller = _controller(activate_target=activate)
    app = _CharacterApp(controller, state)
    async with app.run_test(size=(80, 35)) as pilot:
        await pilot.pause()
        controller._publish(state)
        app.screen.query_one(ConsoleCharacterContext).sync_state(state)
        await pilot.pause()
        row = app.screen.query_one(
            f"#{ConsoleCharacterContext.row_dom_id(_groups()[0].rows[0].row_key)}"
        )
        row.focus()
        await pilot.pause()
        target = _groups()[0].rows[0].target
        assert target is not None
        pending = asyncio.create_task(
            controller.activate(target, row_key=_groups()[0].rows[0].row_key)
        )
        await asyncio.wait_for(entered.wait(), timeout=1)
        app.screen.query_one(ConsoleCharacterContext).sync_state(controller.state)
        await pilot.pause()
        opening = app.screen.query_one(
            f"#{ConsoleCharacterContext.row_dom_id(_groups()[0].rows[0].row_key)}"
        )
        assert controller.state.phase is ConsoleCharacterOperationPhase.OPENING
        assert "Opening…" in str(opening.label)
        assert opening.has_class("-opening")
        assert app.screen.focused is opening
        duplicate = await controller.activate(
            target, row_key=_groups()[0].rows[0].row_key
        )
        assert duplicate.kind is ConsoleActivationResultKind.FAILED
        assert len(cancellations) == 1
        await pilot.press("escape")
        assert cancellations[0].is_set()
        release.set()
        await pending
        await pilot.pause()
        assert controller.state.phase is ConsoleCharacterOperationPhase.IDLE


@pytest.mark.asyncio
async def test_opening_search_result_escape_preserves_query_rows_and_focus() -> None:
    """Catch cancellation falling through into idle search clearing."""

    entered = asyncio.Event()
    release = asyncio.Event()
    cancellations: list[asyncio.Event] = []

    async def activate(request, cancellation):
        cancellations.append(cancellation)
        entered.set()
        await release.wait()
        return ConsoleConversationActivationResult(
            ConsoleActivationResultKind.CANCELLED_PRECOMMIT,
            request.target,
            False,
        )

    rows = tuple(_resolved(1, f"search-{index}") for index in range(2))
    state = ConsoleCharacterContextState(
        groups=_groups(),
        query="needle",
        search_rows=rows,
        data_revision=7,
    )
    controller = _controller(activate_target=activate)
    state = replace(state, scope_fingerprint=await controller._fingerprint())
    app = _CharacterApp(controller, state)
    async with app.run_test(size=(80, 35)) as pilot:
        widget = app.screen.query_one(ConsoleCharacterContext)
        controller._state_changed = widget.sync_state
        controller._publish(state)
        await pilot.pause()
        row_id = ConsoleCharacterContext.row_dom_id(rows[0].row_key)
        row = app.screen.query_one(f"#{row_id}", Button)
        row.focus()
        row.press()
        await asyncio.wait_for(entered.wait(), timeout=1)
        await pilot.pause()

        await pilot.press("escape")
        await pilot.pause()

        assert cancellations[0].is_set()
        assert controller.state.phase is ConsoleCharacterOperationPhase.OPENING
        assert controller.state.query == "needle"
        assert controller.state.search_rows == rows
        assert getattr(app.screen.focused, "id", None) == row_id

        release.set()
        for _ in range(40):
            if controller.state.phase is ConsoleCharacterOperationPhase.IDLE:
                break
            await pilot.pause(0.05)
        assert controller.state.query == "needle"
        assert controller.state.search_rows == rows
        assert getattr(app.screen.focused, "id", None) == row_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query", [None, 42, "x" * 201, " " * 201, "bad\x00query", "bad\x7fquery"]
)
async def test_switcher_keyword_page_rejects_invalid_query_before_scope_read(query):
    def forbidden_database_read():
        pytest.fail("Invalid query must not read the Data Profile")

    controller = _controller(database_accessor=forbidden_database_read)
    with pytest.raises(ValueError):
        await controller.keyword_page(query=query, offset=0, limit=50)


@pytest.mark.asyncio
async def test_switcher_keyword_page_preserves_separate_snapshot_and_live_revision():
    from tldw_chatbook.Character_Chat.character_conversation_navigation import (
        CharacterKeywordSnapshot,
    )

    snapshot = CharacterKeywordSnapshot("old-corpus", 1, 3, "2026-09-01T00:00:00Z")

    class RetainedSnapshotService(_Service):
        def keyword_search(self, query, *, offset, limit):
            assert (query, offset, limit) == ("needle", 0, 50)
            return CharacterConversationPage(
                (_resolved(1, "retained"),),
                1,
                None,
                7,
                CharacterKeywordIndexStatus.READY,
                snapshot,
            )

    controller = _controller(service_factory=RetainedSnapshotService)
    page = await controller.keyword_page(query="needle", offset=0, limit=50)
    assert page.keyword_snapshot == snapshot
    assert page.data_revision == 7
    assert page.rows[0].target.conversation_id == "retained"


def test_dormant_typed_query_handoff_is_default_false() -> None:
    handed_off: list[ConsoleCharacterQueryHandoff] = []
    controller = _controller(query_handoff=handed_off.append)
    assert controller.handoff_query("needle") is False
    assert handed_off == []

    controller = _controller(
        query_handoff_capability=ConsoleCharacterQueryHandoffCapability(True),
        query_handoff=handed_off.append,
    )
    assert controller.handoff_query("needle") is True
    assert handed_off == [ConsoleCharacterQueryHandoff("needle")]


def test_query_handoff_rejects_oversize_without_blank_substitution() -> None:
    handed_off: list[ConsoleCharacterQueryHandoff] = []
    controller = _controller(
        query_handoff_capability=ConsoleCharacterQueryHandoffCapability(True),
        query_handoff=handed_off.append,
    )

    assert controller.handoff_query("x" * 201) is False
    assert handed_off == []
    assert "200" in controller.state.error


@pytest.mark.asyncio
async def test_context_search_input_matches_switcher_query_limit() -> None:
    controller = _controller()
    app = _CharacterApp(controller, ConsoleCharacterContextState())

    async with app.run_test(size=(80, 35)) as pilot:
        await pilot.pause()
        search = app.screen.query_one(f"#{CONSOLE_CHARACTER_SEARCH_ID}", Input)
        assert search.max_length == CONSOLE_SWITCHER_QUERY_MAX_LENGTH


@pytest.mark.asyncio
async def test_newer_search_generation_fences_late_activation_presentation() -> None:
    release = asyncio.Event()

    async def activate(request, _cancel):
        await release.wait()
        return ConsoleConversationActivationResult(
            ConsoleActivationResultKind.OPENED,
            request.target,
            True,
        )

    controller = _controller(activate_target=activate)
    controller._publish(ConsoleCharacterContextState(groups=_groups(), data_revision=7))
    target = _groups()[0].rows[0].target
    assert target is not None
    pending = asyncio.create_task(controller.activate(target))
    await asyncio.sleep(0)
    await controller.search("newer")
    release.set()
    await pending

    assert controller.state.query == "newer"
    assert controller.state.error == ""
    assert len(controller.state.search_rows) == 8


@pytest.mark.asyncio
async def test_search_reports_index_build_instead_of_false_empty_success() -> None:
    class _BuildingService(_Service):
        def ensure_keyword_index(self):
            return CharacterKeywordIndexStatus.BUILDING

        def keyword_search(self, query: str, *, limit: int):
            return CharacterConversationPage(
                rows=(),
                total=0,
                next_cursor=None,
                data_revision=7,
                keyword_status=CharacterKeywordIndexStatus.BUILDING,
            )

    controller = _controller(service_factory=_BuildingService)
    await controller.search("needle")

    assert controller.state.search_rows == ()
    assert controller.state.error == "Character chat search is rebuilding · Retry"
    assert controller.state.keyword_status is CharacterKeywordIndexStatus.BUILDING


@pytest.mark.asyncio
async def test_browse_reports_missing_local_database_instead_of_false_empty() -> None:
    controller = _controller(database_accessor=lambda: None)

    await controller.refresh()

    assert controller.state.groups == ()
    assert controller.state.error == "Local character data is unavailable · Retry"


@pytest.mark.asyncio
async def test_pointer_selects_then_double_click_and_enter_activate_exact_row() -> None:
    opened: list[LocalCharacterConversationTarget] = []

    async def activate(request, _cancel):
        opened.append(request.target)
        return ConsoleConversationActivationResult(
            ConsoleActivationResultKind.OPENED,
            request.target,
            True,
        )

    state = ConsoleCharacterContextState(
        groups=_groups(), expanded_key=_groups()[0].key, data_revision=7
    )
    app = _CharacterApp(_controller(activate_target=activate), state)
    async with app.run_test(size=(72, 35)) as pilot:
        await pilot.pause()
        app.controller._publish(state)
        app.screen.query_one(ConsoleCharacterContext).sync_state(state)
        await pilot.pause()
        row = app.screen.query_one(
            f"#{ConsoleCharacterContext.row_dom_id(_groups()[0].rows[0].row_key)}"
        )
        assert await pilot.click(row)
        await pilot.pause()
        assert opened == []
        assert await pilot.click(row, times=2)
        await pilot.pause()
        assert opened == [row.character_row.target]

        second = app.screen.query_one(
            f"#{ConsoleCharacterContext.row_dom_id(_groups()[0].rows[1].row_key)}"
        )
        second.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert opened[-1] == second.character_row.target

        header = app.screen.query_one(
            f"#{ConsoleCharacterContext.group_dom_id(_groups()[0].key)}"
        )
        header.focus()
        await pilot.press("left")
        await pilot.pause()
        assert app.controller.state.expanded_key is None
        await pilot.press("right")
        await pilot.pause()
        assert app.controller.state.expanded_key == _groups()[0].key

        second = app.screen.query_one(
            f"#{ConsoleCharacterContext.row_dom_id(_groups()[0].rows[1].row_key)}"
        )
        second.focus()
        await pilot.press("space")
        await pilot.pause()
        assert opened[-1] == second.character_row.target


def _revisioned_controller(**overrides):
    """A controller whose fake database revision a test can move."""
    revision = [7]
    database = SimpleNamespace(
        get_local_authority_id=lambda: "authority",
        get_character_conversation_search_revision=lambda: revision[0],
    )
    return _controller(database_accessor=lambda: database, **overrides), revision


@pytest.mark.asyncio
async def test_background_refresh_reruns_the_open_search_and_keeps_browse_position() -> (
    None
):
    """A reload while a finished search shows used to drop query and rows."""
    controller, revision = _revisioned_controller()
    await controller.refresh()
    key = _groups()[1].key
    controller.toggle_group(key)
    focus = ConsoleCharacterFocusIdentity("group", group_key=key)
    controller.capture_browse(focus=focus, scroll_offset=6)
    await controller.search("needle")
    _Service.search_calls.clear()

    revision[0] = 8
    assert await controller.refresh_if_scope_changed()

    assert controller.state.query == "needle"
    assert len(controller.state.search_rows) == 8
    # Read again for the new revision: activation admits a row by this exact
    # revision, so older rows must never be published under it.
    assert _Service.search_calls == [("needle", CONSOLE_CHARACTER_SEARCH_LIMIT)]
    assert controller.state.data_revision == 8
    assert controller.state.phase is ConsoleCharacterOperationPhase.IDLE

    await controller.search("")
    assert controller.state.search_rows == ()
    assert controller.state.expanded_key == key
    assert controller.state.restore_focus == focus
    assert controller.state.restore_scroll_offset == 6


@pytest.mark.asyncio
async def test_background_refresh_offers_retry_while_the_keyword_index_rebuilds() -> (
    None
):
    status = [CharacterKeywordIndexStatus.READY]

    class RebuildingService(_Service):
        def keyword_search(self, query, *, limit):
            return replace(
                super().keyword_search(query, limit=limit), keyword_status=status[0]
            )

    controller, revision = _revisioned_controller(service_factory=RebuildingService)
    await controller.refresh()
    await controller.search("needle")

    status[0] = CharacterKeywordIndexStatus.BUILDING
    revision[0] = 8
    assert await controller.refresh_if_scope_changed()

    assert controller.state.query == "needle"
    assert controller.state.search_rows == ()
    assert controller.state.error == "Character chat search is rebuilding · Retry"


@pytest.mark.asyncio
async def test_background_refresh_keeps_the_search_box_text_focus_and_cursor() -> None:
    controller, revision = _revisioned_controller()
    app = _CharacterIdentityApp(controller)

    async def settled(query: str) -> None:
        for _ in range(100):
            await pilot.pause(0.02)
            state = controller.state
            widget = app.screen.query_one(ConsoleCharacterContext)
            if (
                state.query == query
                and state.phase is ConsoleCharacterOperationPhase.IDLE
                and state.groups
                and not widget._render_tasks
                and app.focused in widget.query(Input)
            ):
                return
        raise AssertionError(
            f"did not settle on {query!r}: query={controller.state.query!r} "
            f"phase={controller.state.phase} focused={app.focused!r}"
        )

    async with app.run_test(size=(80, 45)) as pilot:
        await settled("")  # the mount focuses the search box
        await pilot.press("n")
        await settled("n")
        await pilot.press("e")
        await settled("ne")
        await pilot.press("space")  # the query is trimmed; the box is not
        await settled("ne")

        revision[0] = 8
        assert await controller.refresh_if_scope_changed()
        await settled("ne")
        await pilot.pause()

        assert app.screen.query_one("#console-character-search", Input).value == "ne "
        assert len(app.screen.query(".console-character-search-row")) == 8

        await pilot.press("e")
        await settled("ne e")


@pytest.mark.asyncio
async def test_a_failed_search_rerun_keeps_the_reloaded_groups_and_its_own_retry() -> (
    None
):
    broken = [False]

    class LockedService(_Service):
        def keyword_search(self, query, *, limit):
            if broken[0]:
                raise RuntimeError("database is locked")
            return super().keyword_search(query, limit=limit)

        def recent_groups(self, *, group_limit, row_limit):
            groups = super().recent_groups(group_limit=group_limit, row_limit=row_limit)
            return groups[:2] if broken[0] else groups

    controller, revision = _revisioned_controller(service_factory=LockedService)
    await controller.refresh()
    await controller.search("needle")

    broken[0] = True
    revision[0] = 8
    assert await controller.refresh_if_scope_changed()

    assert len(controller.state.groups) == 2  # the groups that did load
    assert controller.state.query == "needle"
    assert controller.state.search_rows == ()
    assert controller.state.error == "Could not search local character chats · Retry"

    broken[0] = False
    await controller.search(controller.state.query)  # what Retry runs
    assert len(controller.state.search_rows) == 8
    assert controller.state.error == ""


@pytest.mark.asyncio
async def test_a_search_over_moved_data_still_lets_the_next_check_reload_groups() -> (
    None
):
    controller, revision = _revisioned_controller()
    await controller.refresh()
    revision[0] = 8  # a chat is saved before the next check
    await controller.search("needle")
    assert controller.state.data_revision == 8
    _Service.recent_calls.clear()

    assert await controller.refresh_if_scope_changed()

    assert len(_Service.recent_calls) == 1
    assert controller.state.query == "needle"
    assert len(controller.state.search_rows) == 8
    assert not await controller.refresh_if_scope_changed()


@pytest.mark.asyncio
async def test_clearing_a_search_over_moved_data_keeps_the_groups_own_revision() -> (
    None
):
    controller, revision = _revisioned_controller()
    await controller.refresh()
    revision[0] = 8
    await controller.search("needle")

    await controller.search("")

    # The groups were read at 7; activation must not admit them as 8.
    assert controller.state.data_revision == 7


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["inspect", "repair", "details"])
async def test_an_unavailable_chat_read_over_moved_data_still_reloads_the_groups(
    operation,
) -> None:
    """These read a fresh scope but no groups, and published it as the groups' own."""

    class CandidateService(_Service):
        def repair_candidates(self, _key, *, limit=20):
            candidate = CharacterRepairCandidate(
                ResolvedLocalCharacterKey("authority", 7), "Replacement", 1
            )
            return CharacterRepairPage((candidate,), 1, None)

    controller, revision = _revisioned_controller(service_factory=CandidateService)
    await controller.refresh()
    revision[0] = 8  # a chat is saved before the next check
    key = UnresolvedConversationKey("authority", "lost")
    lost = CharacterConversationRow.unavailable(
        key,
        reason=UnavailableCharacterReason.DELETED_CARD,
        character_label="Historical Ada",
        title="Lost chat",
        last_modified="2026-09-03T12:00:00Z",
        created_at="2026-09-01T00:00:00Z",
    )
    if operation == "inspect":
        assert await controller.open_unavailable(key, row_key="lost-row")
    elif operation == "repair":
        assert await controller.repair_unavailable(key, row_key="lost-row")
    else:
        await controller.refresh_unavailable_details(
            (CharacterConversationGroup(key, "Unavailable", (lost,), 1, False),)
        )
        assert controller.state.unavailable_details[0].candidate_count == 1

    await controller.search("needle")
    await controller.search("")
    # The groups were read at 7; activation must not admit them as 8.
    assert controller.state.data_revision == 7

    _Service.recent_calls.clear()
    assert await controller.refresh_if_scope_changed()
    assert len(_Service.recent_calls) == 1
    assert controller.state.data_revision == 8
    assert not await controller.refresh_if_scope_changed()  # settled: no reload loop


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["open_unavailable", "repair_unavailable"])
@pytest.mark.parametrize("now", [7, 8])
async def test_a_failed_detour_does_not_relabel_the_listed_groups(
    operation, now
) -> None:
    """The failure drops the scope; clearing a search took the search's revision."""
    controller, revision = _revisioned_controller()
    await controller.refresh()
    revision[0] = now
    await controller.search("needle")
    assert controller.state.data_revision == now
    foreign = UnresolvedConversationKey("another profile", "lost")
    assert not await getattr(controller, operation)(foreign, row_key="lost-row")
    assert controller.state.scope_fingerprint is None

    await controller.search("")
    # Read at 7: refused if a chat was saved since, still openable if none was.
    assert controller.state.data_revision == 7
    assert await controller.refresh_if_scope_changed()
    assert controller.state.data_revision == now


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["", "other"])
async def test_a_query_changed_during_the_rerun_discards_the_reload(query) -> None:
    entered, release = threading.Event(), threading.Event()
    hold = [False]

    class SlowService(_Service):
        def keyword_search(self, query, *, limit):
            if hold[0] and query == "needle":
                entered.set()
                assert release.wait(10)
            return super().keyword_search(query, limit=limit)

    controller, revision = _revisioned_controller(service_factory=SlowService)
    await controller.refresh()
    await controller.search("needle")
    hold[0] = True
    revision[0] = 8
    reload = asyncio.create_task(controller.refresh_if_scope_changed())
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        await controller.search(query)
        newer = controller.state
    finally:
        release.set()
    await reload

    assert controller.state is newer
    assert controller.state.query == query


@pytest.mark.asyncio
async def test_a_revision_moved_during_the_rerun_is_searched_again() -> None:
    revision = [7]

    class MovingService(_Service):
        def keyword_search(self, query, *, limit):
            if revision[0] == 8:
                revision[0] = 9
            return super().keyword_search(query, limit=limit)

    controller, moved = _revisioned_controller(service_factory=MovingService)
    revision = moved
    await controller.refresh()
    await controller.search("needle")
    _Service.search_calls.clear()

    revision[0] = 8
    assert await controller.refresh_if_scope_changed()

    assert len(_Service.search_calls) == 2
    assert controller.state.data_revision == 9
    assert len(controller.state.search_rows) == 8


@pytest.mark.asyncio
async def test_opening_a_result_keeps_the_search_open() -> None:
    controller, _revision = _revisioned_controller()
    await controller.refresh()
    await controller.search("needle")
    row = controller.state.search_rows[0]

    result = await controller.activate(row.target, row_key=row.row_key)

    assert result.kind is ConsoleActivationResultKind.OPENED
    assert controller.state.query == "needle"
    assert len(controller.state.search_rows) == 8


@pytest.mark.asyncio
async def test_clearing_opens_a_live_group_when_the_expanded_one_left() -> None:
    kept = [4]

    class ShrinkingService(_Service):
        def recent_groups(self, *, group_limit, row_limit):
            return super().recent_groups(group_limit=kept[0], row_limit=row_limit)

    controller, revision = _revisioned_controller(service_factory=ShrinkingService)
    await controller.refresh()
    controller.toggle_group(_groups()[3].key)
    controller.capture_browse(focus=None, scroll_offset=0)
    await controller.search("needle")

    kept[0] = 2
    revision[0] = 8
    assert await controller.refresh_if_scope_changed()
    await controller.search("")

    assert controller.state.expanded_key == _groups()[0].key


@pytest.mark.asyncio
async def test_a_vanished_result_returns_focus_and_escape_clears_spaces() -> None:
    rows = tuple(_resolved(1, f"search-{index}") for index in range(2))
    state = ConsoleCharacterContextState(
        groups=_groups(), query="needle", search_rows=rows, data_revision=7
    )
    controller = _controller()
    app = _CharacterApp(controller, state)
    async with app.run_test(size=(80, 45)) as pilot:
        widget = app.screen.query_one(ConsoleCharacterContext)

        async def rendered(state: ConsoleCharacterContextState) -> None:
            controller._publish(state)
            widget.sync_state(state)
            for _ in range(100):
                await pilot.pause(0.02)
                if not widget._render_tasks:
                    return
            raise AssertionError("the browser did not finish rendering")

        await rendered(replace(state, data_revision=8))
        row = app.screen.query_one(f"#{widget.row_dom_id(rows[1].row_key)}")
        row.focus()
        await pilot.pause()

        await rendered(replace(state, search_rows=rows[:1], data_revision=9))
        search = app.screen.query_one("#console-character-search", Input)
        assert app.focused is search

        search.value = "   "
        await pilot.pause(0.1)
        await rendered(replace(state, query="", search_rows=(), data_revision=10))
        search = app.screen.query_one("#console-character-search", Input)
        assert search.value == "   "
        search.focus()
        await pilot.press("escape")
        await pilot.pause(0.1)
        assert app.screen.query_one("#console-character-search", Input).value == ""


@pytest.mark.asyncio
async def test_a_search_refreshed_while_hidden_shows_its_results_on_opening() -> None:
    controller, revision = _revisioned_controller()
    app = _CharacterIdentityApp(controller)
    async with app.run_test(size=(80, 45)) as pilot:
        widget = app.screen.query_one(ConsoleCharacterContext)
        await controller.search("needle")
        widget.display = False
        revision[0] = 8
        assert await controller.refresh_if_scope_changed()
        widget.display = True
        for _ in range(100):
            await pilot.pause(0.02)
            if not widget._render_tasks and not widget._render_deferred:
                break
        assert app.screen.query_one("#console-character-search", Input).value == (
            "needle"
        )
        assert len(app.screen.query(".console-character-search-row")) == 8


@pytest.fixture
def held_index_build(tmp_path, monkeypatch):
    """A real one-chat profile whose first Keyword build waits for a release."""
    from Tests.DB.test_character_conversation_search_projection import _card, _chat
    from tldw_chatbook.Character_Chat.character_conversation_navigation import (
        CharacterConversationNavigationService,
    )
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.character_conversation_search import (
        CharacterConversationSearchRepository as Repository,
    )

    db = CharactersRAGDB(tmp_path / "held.sqlite", client_id="held")
    _chat(
        db,
        conversation_id="lit",
        character_id=_card(db, "Keeper"),
        title="Lighthouse",
        content="the lantern is lit",
        modified="2026-09-01T00:00:00Z",
    )
    started, release, expired = (threading.Event() for _ in range(3))
    reads: list[str] = []
    store = Repository._replace_documents
    find = CharacterConversationNavigationService.keyword_search

    def held_store(self, *args, **kwargs):
        started.set()
        if not release.wait(60):
            expired.set()
            raise AssertionError("the held build was never released")
        return store(self, *args, **kwargs)

    def recorded_find(self, query, **kwargs):
        reads.append(query)
        return find(self, query, **kwargs)

    monkeypatch.setattr(Repository, "_replace_documents", held_store)
    monkeypatch.setattr(
        CharacterConversationNavigationService, "keyword_search", recorded_find
    )
    current = [(1, "Character 1")]
    controller = _controller(
        database_accessor=lambda: db,
        current_character_accessor=lambda: current[0],
        service_factory=CharacterConversationNavigationService,
    )
    try:
        yield SimpleNamespace(
            controller=controller,
            started=started,
            release=release,
            expired=expired,
            reads=reads,
            current=current,
            database=db,
        )
    finally:
        release.set()
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("latest", ["lantern", ""])
async def test_the_last_query_settles_after_the_index_build_it_overlapped(
    held_index_build, latest
) -> None:
    """TASK-49281: it stayed on "rebuilding · Retry" once the index was ready."""
    held = held_index_build
    controller = held.controller
    first = asyncio.create_task(controller.search("l"))
    assert await asyncio.to_thread(held.started.wait, 20)
    waiting = asyncio.create_task(controller.search("lan"))
    await asyncio.wait({waiting}, timeout=0.5)
    last = asyncio.create_task(controller.search(latest))
    await asyncio.wait({last}, timeout=0.5)
    held.release.set()
    await asyncio.gather(first, waiting, last)

    state = controller.state
    assert (state.query, state.error) == (latest, "")
    assert state.phase is ConsoleCharacterOperationPhase.IDLE
    assert [row.title for row in state.search_rows] == (
        ["Lighthouse"] if latest else []
    )
    # The query replaced while it waited is never read.
    assert held.reads == (["l", "lantern"] if latest else ["l"])


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", ["building", "waiting"])
async def test_a_cancelled_search_lets_the_next_one_run_after_the_build(
    held_index_build, cancelled
) -> None:
    held = held_index_build
    controller = held.controller
    building = asyncio.create_task(controller.search("l"))
    assert await asyncio.to_thread(held.started.wait, 20)
    waiting = asyncio.create_task(controller.search("lan"))
    await asyncio.wait({waiting}, timeout=0.5)
    (building if cancelled == "building" else waiting).cancel()
    last = asyncio.create_task(controller.search("lantern"))
    await asyncio.wait({last}, timeout=0.5)
    # A cancelled build still owns the database until its thread returns.
    assert not last.done()
    held.release.set()
    await asyncio.gather(building, waiting, return_exceptions=True)
    await asyncio.wait_for(last, 20)

    assert controller.state.error == ""
    assert [row.title for row in controller.state.search_rows] == ["Lighthouse"]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["rail", "switcher"])
async def test_a_waiting_search_reads_only_the_scope_it_finds_after_the_build(
    held_index_build, route
) -> None:
    held = held_index_build
    controller = held.controller
    building = asyncio.create_task(controller.search("l"))
    assert await asyncio.to_thread(held.started.wait, 20)
    waiting = asyncio.create_task(
        controller.search("lantern")
        if route == "rail"
        else controller.keyword_page(query="lantern", offset=0, limit=8)
    )
    for _ in range(400):  # until it queues behind the build
        if controller._keyword_search_lock._waiters:
            break
        await asyncio.sleep(0.05)
    assert controller._keyword_search_lock._waiters
    held.current[0] = (2, "Character 2")
    held.release.set()
    page = (await asyncio.gather(building, waiting))[1]

    rows = controller.state.search_rows if route == "rail" else page.rows
    assert [row.title for row in rows] == ["Lighthouse"]
    # A read for the scope from before the wait would only be thrown away.
    assert held.reads.count("lantern") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("greeting_saved", [False, True])
async def test_choosing_a_character_during_the_build_keeps_the_search(
    held_index_build, greeting_saved
) -> None:
    """TASK-49281: the refresh met the build and left "rebuilding · Retry"."""
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.UI.Console_Modules.character_context import (
        character_presentation_work,
    )

    held = held_index_build
    controller = held.controller
    store = ConsoleChatStore()
    store.create_session(session_id="session", workspace_id="workspace")
    screen = SimpleNamespace(
        app_instance=SimpleNamespace(chachanotes_db=held.database, app_config={}),
        _console_chat_store=store,
        _console_chat_tearing_down=False,
    )
    search = asyncio.create_task(controller.search("lantern"))
    assert await asyncio.to_thread(held.started.wait, 20)
    controller.invalidate_scope()  # what the character picker does first
    if greeting_saved:  # moves the revision, so the running build is refused
        await asyncio.to_thread(
            held.database.add_message,
            {"conversation_id": "lit", "sender": "Keeper", "content": "Welcome"},
        )
    refresh = asyncio.create_task(character_presentation_work(controller, screen))
    for _ in range(400):
        if controller.state.groups:
            break
        await asyncio.sleep(0.05)
    assert controller.state.groups  # the panel does not wait for the build
    held.release.set()
    await asyncio.wait_for(asyncio.gather(search, refresh), 20)

    state = controller.state
    assert (state.query, state.error) == ("lantern", "")
    assert state.phase is ConsoleCharacterOperationPhase.IDLE
    assert [row.title for row in state.search_rows] == ["Lighthouse"]
