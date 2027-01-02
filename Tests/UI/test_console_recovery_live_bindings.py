"""ADR-220: actual region callbacks resolve the current screen at action time."""

from types import SimpleNamespace
import pytest

pytestmark = pytest.mark.bootstrap_profile
from tldw_chatbook.Chat.console_turn_preparation import (
    ConsolePreparationPauseKind,
    ConsoleTurnPreparationState,
)
from tldw_chatbook.UI.Console_Modules.wiring import build_console_controllers
from tldw_chatbook.UI.Screens import chat_screen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action,draft,cleared,shown",
    [
        ("cancel", "", True, "held"),
        ("cancel", "new draft", True, "held"),
        ("cancel", "", False, "held"),
        ("send_without_compacting", "", True, "held"),
        # TASK-33621.20: a tab switch while Cancel ran leaves the composer on
        # another conversation, which never receives this one's message.
        ("cancel", "", True, "other"),
    ],
)
async def test_region_recovery_callbacks_read_live_screen_and_preserve_order(
    monkeypatch, action, draft, cleared, shown
):
    screen = chat_screen.ChatScreen.__new__(chat_screen.ChatScreen)
    screen.app_instance = SimpleNamespace()
    build_console_controllers(
        screen,
        resume_screen_is_torn_down=lambda: chat_screen._console_screen_is_torn_down(
            screen
        ),
        read_resume_asyncio=lambda: chat_screen.asyncio,
        resume_isawaitable=lambda result: chat_screen.inspect.isawaitable(result),
        read_resume_logger=lambda: chat_screen.logger,
        display_pricing_catalog=lambda: chat_screen.spend.pricing_catalog_for_display(screen, chat_screen.get_pricing_catalog),
        build_cost_snapshot=lambda *args, **kwargs: chat_screen.build_cost_snapshot(*args, **kwargs),
        build_context_estimate=lambda *args, **kwargs: chat_screen.build_console_context_estimate(*args, **kwargs),
        estimate_tokens_locally=lambda *args, **kwargs: chat_screen._estimate_tokens_locally(*args, **kwargs),
        cost_ttl_seconds=lambda: chat_screen.CONSOLE_COST_TTL_TICK_SECONDS,
        estimate_ttl_seconds=lambda: chat_screen.CONSOLE_SETTINGS_ESTIMATE_TTL_SECONDS,
        rag_source_types_accessor=lambda: (),
        rag_top_k_accessor=lambda: 8,
        read_trace_recovery_dispatch=lambda: (
            chat_screen.dispatch_trace_call_recovery_action
        ),
        read_trace_recovery_state=lambda: chat_screen.trace_call_recovery_state,
    )
    events = []
    hold = [object()]
    held = SimpleNamespace(
        preparation_id="p",
        executed_draft="held draft",
        session_id="held",
        input_draft_revision=7,
        transient_user_message_id=None,
        state=ConsoleTurnPreparationState.PAUSED,
        pause_kind=ConsolePreparationPauseKind.CONTEXT_COMPACTION,
    )

    def preparation():
        events.append("held")
        return held

    def context_hold(_):
        return hold[0]

    read_sessions = []
    original_inputs = SimpleNamespace(draft_revision=7)

    def session_inputs(session_id):
        read_sessions.append(session_id)
        assert session_id == "held"
        return original_inputs

    store = SimpleNamespace(
        active_session_id="held",
        preparation_by_id=lambda _id: held if hold[0] is not None else None,
        session_input_snapshot=session_inputs,
        session_draft=lambda _id: draft,
        durable_acceptance_fingerprint_for=lambda _id: None,
    )
    # TASK-67411: the hold's unsent turn is kept; Cancel gives it back.
    settled_turn = []

    def return_turn(_id, *, expected_draft_revision=None):
        settled_turn.append("returned")
        return SimpleNamespace(draft="held draft")

    runtime = SimpleNamespace(
        return_turn_recovery_to_draft=return_turn,
        unhold_turn_recoveries_for_preparation=lambda _id: settled_turn.append(
            "offered"
        ),
    )
    message = object()
    controller = SimpleNamespace(
        provider_continuation_recovery_message=lambda: message,
        provider_continuation_replay_available=lambda: True,
        trace_call_recovery_preparation=preparation,
        context_compaction_hold=context_hold,
        store=store,
    )
    screen._console_chat_controller = controller
    screen._ensure_console_chat_controller = lambda: controller
    screen._console_terminal_open = False
    region = screen._build_console_center()
    callback = region._on_trace_recovery_action
    state_callback = region._trace_recovery_state_builder
    assert callback.__self__ is screen._session
    assert callback.__func__ is type(screen._session)._dispatch_console_trace_recovery
    assert state_callback.__self__ is screen._session
    assert (
        state_callback.__func__ is type(screen._session)._console_trace_recovery_state
    )
    started = lambda: None

    async def finished():
        return None

    screen._start_console_transcript_sync_timer = started
    screen._sync_native_console_chat_ui = finished
    loaded = []
    composer = SimpleNamespace(draft_text=lambda: draft, load_draft=loaded.append)
    screen._console_composer_or_none = lambda: (events.append("composer"), composer)[1]
    screen._session._console_visible_draft_session_id = "held"
    screen._session._console_runtime_accessor = lambda: runtime
    screen._session._sync_console_session_draft = lambda: None
    result = object()

    async def dispatch(actual_controller, actual_action, preparation_id, **kwargs):
        events.append("dispatch")
        assert actual_controller is controller
        assert (actual_action, preparation_id) == (action, "p")
        on_result = kwargs.pop("on_result")
        assert callable(on_result)
        assert kwargs == {
            "on_started": started,
            "on_finished": finished,
            "restore_draft": True,
        }
        on_result(result)
        if cleared:
            hold[0] = None
        # The conversation the composer shows when the action ends.
        store.active_session_id = shown
        screen._session._console_visible_draft_session_id = shown
        return result

    monkeypatch.setattr(chat_screen, "dispatch_trace_call_recovery_action", dispatch)
    assert await callback(action, "p") is result
    assert events[:3] == ["held", "dispatch", "composer"]
    assert read_sessions == ["held"]
    assert loaded == (
        ["held draft"]
        if action == "cancel" and cleared and not draft and shown == "held"
        else []
    )
    # Still paused: the card keeps it. Otherwise it goes back once, or is offered.
    assert settled_turn == (
        []
        if not cleared
        else ["returned"]
        if action == "cancel" and not draft
        else ["offered"]
    )
    state = object()

    def project(actual_preparation, *, context_hold, provider_contact=None):
        assert actual_preparation is held
        assert provider_contact is None
        assert context_hold is hold[0]
        return state

    monkeypatch.setattr(chat_screen, "trace_call_recovery_state", project)
    # Passive state reads take the installed controller without ensuring it.
    live = [controller]
    monkeypatch.setattr(
        chat_screen.ChatScreen,
        "_console_chat_controller",
        property(lambda _screen: live[0]),
    )
    screen._ensure_console_chat_controller = lambda: pytest.fail(
        "the recovery state read ensured a live controller"
    )
    assert state_callback() is state
    # Continuation readers must never ensure a controller, including first display.
    for builder, expected, absent in (
        (region._recovery_message_builder, message, None),
        (region._recovery_replay_available_builder, True, False),
    ):
        live[0] = controller
        screen._ensure_console_chat_controller = lambda: pytest.fail(
            "passive continuation must not initialize a controller"
        )
        assert builder() is expected
        live[0] = None
        assert builder() is absent

    from tldw_chatbook.UI.Console_Modules.provider_continuation_recovery import (
        trace_call_recovery_state,
    )

    monkeypatch.setattr(chat_screen, "trace_call_recovery_state", trace_call_recovery_state)
    assert state_callback() is None


def test_passive_recovery_before_controller_creation_has_no_state():
    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController

    session = ConsoleSessionController.__new__(ConsoleSessionController)
    session._current_chat_controller_accessor = lambda: None
    session._ensure_console_chat_controller_fn = lambda: pytest.fail(
        "passive recovery must not initialize a controller"
    )
    session._read_trace_recovery_state = lambda: chat_screen.trace_call_recovery_state
    assert session._console_trace_recovery_state() is None

@pytest.mark.asyncio
async def test_transcript_sync_reads_recovery_after_ensuring_the_controller(monkeypatch):
    """The transcript sync sets up the controller before projecting recovery."""
    from tldw_chatbook.UI.Console_Modules import console_spend_projection

    class Stop(Exception):
        pass

    screen = chat_screen.ChatScreen.__new__(chat_screen.ChatScreen)
    screen._change_review_projection = None
    live = SimpleNamespace(controller=None)
    events = []
    monkeypatch.setattr(
        chat_screen.ChatScreen,
        "_console_chat_controller",
        property(lambda _screen: live.controller),
    )
    monkeypatch.setattr(
        chat_screen.ChatScreen,
        "_console_chat_store",
        property(lambda _screen: SimpleNamespace(active_session_id="s")),
    )
    monkeypatch.setattr(
        console_spend_projection, "console_transcript_context_inputs", lambda *_a: None
    )
    screen.query_one = lambda *_a, **_k: object()

    def ensure():
        events.append("ensure")
        live.controller = object()
        return live.controller

    def sync_recovery():
        events.append(("recovery", live.controller is not None))
        raise Stop  # the rest of the transcript pipeline is not under test

    screen._ensure_console_chat_controller = ensure
    screen._console_transcript_region_or_none = lambda: SimpleNamespace(
        sync_recovery=sync_recovery
    )
    with pytest.raises(Stop):
        await screen._sync_native_console_transcript()
    assert events == ["ensure", ("recovery", True)]
