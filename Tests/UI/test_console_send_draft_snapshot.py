"""TASK-340: Enter must snapshot the draft synchronously at the keypress.

The Console Enter branch posts a ``Button.Pressed`` message and the send
handler used to read ``composer.draft_text()`` only when that message was
finally processed — printable keys handled in between mutated the draft and
were folded into the sent message (UX review finding
j6-send-captures-late-keystrokes). These tests deliver Enter synchronously
via ``ChatScreen.on_key`` and interleave typing before the message pump runs,
which is exactly the interleave a fast typist produces.
The side-question test also keeps a follow-up draft editable while a reply streams.
"""

import asyncio
from dataclasses import replace

import pytest
from textual.events import Key
from textual.widgets import Button, TextArea

from Tests.UI.library_quit_guard_support import _NotesProfile
from Tests.UI.pump_probe import console_attach_ended
from Tests.UI.background_signals import await_background_task
from Tests.UI.console_fixture_ownership import (
    owned_console_apps as owned_console_apps,  # noqa: PLC0414 - pytest fixture export
)
from Tests.UI.test_console_native_chat_flow import (
    BlockedGateway,
    _configure_native_ready_console,
    _build_console_send_test_app,
    _persist_console_provider_config,
    _select_llamacpp_console,
)
from Tests.UI.test_console_send_acknowledgement import (
    build,
    eager_tasks,
    ready_console,
    until,
)
from Tests.UI.test_console_send_admission_off_pump import (
    _record_notices,
    _sent_or_queued,
)
from Tests.UI.test_console_send_resend_guard import _idle, _speak_send
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
    _visible_text,
)
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleRunState,
    ConsoleRunStatus,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult
from tldw_chatbook.Chat.console_library_destination import resolve_console_destination
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
)
from tldw_chatbook.Widgets.Console import ConsoleComposerBar

# Mounted Console tests retain the configuration admitted at collection time.
pytestmark = pytest.mark.bootstrap_profile


DUMMY_OPENAI_API_KEY = "DUMMY_OPENAI_API_KEY"


async def _wait_for_text(console, pilot, needle: str, tries: int = 40) -> None:
    for _ in range(tries):
        if needle in _visible_text(console):
            return
        await pilot.pause(0.05)
    raise AssertionError(f"timed out waiting for {needle!r}")


def _ready_openai_app(monkeypatch, reply: str):
    app = _build_console_send_test_app()
    # This in-memory composer harness has no durable trace repository.
    # Exercise ordinary sending with the supported capture-off setting.
    from tldw_chatbook import config as config_module

    assert config_module.save_settings_to_cli_config(
        {"console": {"exchange_capture": False}}
    )
    _persist_console_provider_config(
        app,
        provider="openai",
        model="gpt-4.1",
        provider_settings={"api_key": DUMMY_OPENAI_API_KEY},
    )

    def fake_chat_api_call(**_kwargs):
        return reply

    monkeypatch.setattr(
        "tldw_chatbook.Chat.Chat_Functions.chat_api_call",
        fake_chat_api_call,
    )
    return app


def _press_enter_synchronously(console) -> None:
    """Deliver Enter to the screen key handler without pumping messages."""
    console.on_key(Key(key="enter", character="\r"))


def _capture_scheduled_sends(monkeypatch) -> list:
    """Hold each visible send at its hand-off instead of starting it.

    Enter paints its "Sending…" acknowledgement first (TASK-33620.5), then
    hands the send to ``_start_send``, which runs it as a task no pump awaits
    (TASK-33620.15). Held there, ``await scheduled[i]()`` runs it.
    """
    from tldw_chatbook.UI.Console_Modules import send_acknowledgement

    scheduled: list = []
    monkeypatch.setattr(
        send_acknowledgement,
        "_start_send",
        lambda _screen, send: scheduled.append(send),
    )
    return scheduled


async def _until_scheduled(pilot, scheduled: list, count: int = 1) -> None:
    for _ in range(150):
        if len(scheduled) >= count:
            return
        await pilot.pause(0.02)
    raise AssertionError(f"Enter scheduled {len(scheduled)} send(s), not {count}")


def _record_launches(monkeypatch, console, after=None) -> list[str]:
    """Record the turn each ordinary send's launch hands to the runtime.

    TASK-43748: these tests wrapped the inline ``_launch_chain``, which a
    managed Console runtime refuses ("Console preparation source unavailable",
    11d71e5db5), so the send never reached the patched submit. A send now
    prepares off the UI pump in ``_launch_chain_async``. Wrapping it keeps the
    send on the ordinary dispatch, as a patched send gate already does.

    Args:
        monkeypatch: Restores the queue's launch.
        console: The mounted Console screen.
        after: Run once the turn is in custody, before the draft commit.
    """
    queue = console._prompt_queue
    original = queue._launch_chain_async
    turn_ids: list[str] = []

    async def record(*args, **kwargs):
        turn_id = await original(*args, **kwargs)
        if after is not None:
            after()
        turn_ids.append(turn_id)
        return turn_id

    monkeypatch.setattr(queue, "_launch_chain_async", record)
    return turn_ids


def _record_context_sessions(monkeypatch) -> list[str]:
    """Record the session each send's turn configuration is prepared for.

    TASK-43748: these tests spied on the session controller's synchronous
    builder. A send now prepares through the async capture, which takes the
    stock builder only, so the spy refused every send (11d71e5db5).
    """
    from tldw_chatbook.UI.Console_Modules import wiring

    original = wiring._capture_console_configuration_async
    sessions: list[str] = []

    async def record(screen, session_id, *args, **kwargs):
        sessions.append(session_id)
        return await original(screen, session_id, *args, **kwargs)

    monkeypatch.setattr(wiring, "_capture_console_configuration_async", record)
    return sessions


def test_composer_captured_revision_is_non_destructive_until_custody_commit() -> None:
    composer = ConsoleComposerBar()
    composer.load_draft("accepted revision")

    captured = composer.capture_draft_for_send()

    assert captured is not None
    assert captured.text == "accepted revision"
    assert composer.draft_text() == "accepted revision"

    composer.insert_text("newer typing")
    composer.commit_captured_draft(captured)

    assert composer.draft_text() == "newer typing"


def test_composer_commit_refuses_a_retyped_identical_captured_revision() -> None:
    """A replacement draft must not be mistaken for the accepted revision."""
    composer = ConsoleComposerBar()
    composer.load_draft("accepted revision")

    captured = composer.capture_draft_for_send()
    assert captured is not None

    composer.clear_draft()
    composer.insert_text("accepted revision")

    assert composer.commit_captured_draft(captured) is False
    assert composer.draft_text() == "accepted revision"


@pytest.mark.asyncio
async def test_console_custody_snapshots_draft_before_late_keystrokes(monkeypatch):
    app = _ready_openai_app(monkeypatch, "snapshot reply")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()
        composer.load_draft("line one")
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )
        controller = console._ensure_console_chat_controller()
        received: dict[str, object] = {}

        async def submit_spy(draft, **kwargs):
            received["draft"] = draft
            received.update(kwargs)
            kwargs["custody_acceptance_hook"]()
            return ConsoleSubmitResult(accepted=True, should_clear_draft=True)

        async def run_chain(*, session_id, initial_turn):
            received["chain_session_id"] = session_id
            return await initial_turn()

        monkeypatch.setattr(controller, "submit_draft", submit_spy)
        monkeypatch.setattr(controller, "run_prompt_chain", run_chain)
        turn_ids = _record_launches(monkeypatch, console)
        stash = composer.capture_draft_for_send()
        assert await console._dispatch_console_draft_send(stash.text, stash=stash)
        # Keystrokes arriving before the Button.Pressed message is processed:
        composer.insert_text("line two")

        assert turn_ids
        await console._console_runtime().wait_for_turn(turn_ids[0])

        assert received["draft"] == "line one"
        assert received["chain_session_id"] == received["session_id"]
        # The late keystrokes belong to the NEXT draft — and the
        # accepted-submit clear must not eat them either.
        assert composer.draft_text() == "line two"


@pytest.mark.asyncio
async def test_mouse_send_completion_preserves_text_typed_after_acceptance(monkeypatch):
    """The real Send button commits its capture without erasing newer typing."""

    app = _ready_openai_app(monkeypatch, "unused")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        controller = console._ensure_console_chat_controller()
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )
        store = controller.store
        session = store.ensure_session()
        store.switch_session(session.id)
        console._session._sync_console_session_draft()
        composer.load_draft("original mouse draft")
        store.set_session_draft(session.id, composer.draft_text())

        async def accept_custody(draft, **kwargs):
            assert draft == "original mouse draft"
            assert kwargs["session_id"] == session.id
            kwargs["custody_acceptance_hook"]()
            return ConsoleSubmitResult(accepted=True, should_clear_draft=True)

        async def run_chain(*, session_id, initial_turn):
            assert session_id == session.id
            return await initial_turn()

        monkeypatch.setattr(controller, "submit_draft", accept_custody)
        monkeypatch.setattr(controller, "run_prompt_chain", run_chain)
        # Typing can land after the mouse capture but before the
        # synchronous custody callback commits that exact revision.
        turn_ids = _record_launches(
            monkeypatch, console, after=lambda: composer.insert_text("newer draft")
        )

        dispatch_sessions: list[str | None] = []
        original_dispatch = console._prompt_queue.dispatch

        async def record_dispatch(draft, *, session_id=None, stash=None):
            dispatch_sessions.append(session_id)
            return await original_dispatch(draft, session_id=session_id, stash=stash)

        monkeypatch.setattr(console._prompt_queue, "dispatch", record_dispatch)

        send_button = console.query_one("#console-send-message", Button)
        assert await console.handle_console_send_message(Button.Pressed(send_button))
        assert turn_ids
        await console._console_runtime().wait_for_turn(turn_ids[0])

        assert composer.draft_text() == "newer draft"
        assert store.session_draft(session.id) == "newer draft"
        assert dispatch_sessions == [session.id]


@pytest.mark.asyncio
async def test_console_pre_durable_failure_keeps_newer_typing_and_recovery():
    app = _build_console_send_test_app()
    _configure_native_ready_console(app, model="test-model")
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = BlockedGateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()
        composer.load_draft("keep me")

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )
        turn_ids = _record_launches(monkeypatch, console)
        stash = composer.capture_draft_for_send()
        assert await console._dispatch_console_draft_send(stash.text, stash=stash)
        composer.insert_text("!")
        with pytest.raises(RuntimeError, match="refused before durable"):
            await console._console_runtime().wait_for_turn(turn_ids[0])

        recovery = console._console_runtime().recoveries_for_session(
            console._ensure_console_chat_store().active_session_id
        )
        assert [entry.draft for entry in recovery] == ["keep me"]
        assert composer.draft_text() == "!"
        monkeypatch.undo()


@pytest.mark.asyncio
async def test_console_unknown_command_hint_restores_draft(monkeypatch):
    app = _ready_openai_app(monkeypatch, "never sent")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()
        composer.load_draft("/nosuchcommand")

        _press_enter_synchronously(console)
        await pilot.pause()
        await pilot.pause()

        # The unknown-command hint path must put the draft back so the
        # armed second-Enter flow still compares against the same text.
        assert composer.draft_text() == "/nosuchcommand"


@pytest.mark.asyncio
async def test_console_armed_unknown_tokenless_send_snapshots_before_skill_await(
    monkeypatch,
):
    """Skill parsing retains the captured send and preserves later typing.

    ``handle_console_send_message`` is called directly, the tokenless path
    the spoken "Console, send." takes. The edit lands as the held skill read
    returns: one handled while the read is pending would disarm the command
    (``ChatScreen._on_console_composer_draft_changed``) before the send
    resumes. The received path's live-vs-stash check
    (``wiring.receive_console_visible_intent``) no longer refuses it with
    "Draft changed; Send again." (TASK-38689, owner decision 2026-11-03:
    TASK-340 wins). Nothing is isolated: hook review runs live, and with no
    hooks configured nothing is reviewed, so it does not re-check the draft.
    """

    app = _ready_openai_app(monkeypatch, "unused")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        # Arm the send only once the attach has ended and the Console's
        # queue has drained, so no attach work runs inside the measured send.
        await console_attach_ended(console)
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        console._session._sync_console_session_draft()
        armed = "/nosuchcommand"
        composer.load_draft(armed)
        store.set_session_draft(session.id, armed)
        console._console_unknown_send_armed = armed
        assert console._console_runtime().view is console

        entered = asyncio.Event()
        release = asyncio.Event()

        async def delayed_skill_context():
            entered.set()
            await release.wait()
            composer.insert_text(" suffix")  # Typed as the skill read returns.
            return object()

        async def no_blocked_match(_name, _summaries):
            return False

        monkeypatch.setattr(
            console._skill, "_fetch_console_skill_context", delayed_skill_context
        )
        monkeypatch.setattr(
            console._skill, "_console_skill_blocked_summaries", lambda _context: ()
        )
        monkeypatch.setattr(
            console._skill,
            "_console_skill_blocked_match_response",
            no_blocked_match,
        )
        requests: list[object] = []
        notices: list[str] = []
        monkeypatch.setattr(
            app, "notify", lambda message, **_kwargs: notices.append(str(message))
        )

        def record_accept(request):
            requests.append(request)
            return request.turn_id

        monkeypatch.setattr(console._console_runtime(), "accept_turn", record_accept)
        send_button = console.query_one("#console-send-message", Button)
        send_task = asyncio.create_task(
            console.handle_console_send_message(Button.Pressed(send_button))
        )

        await entered.wait()
        release.set()

        assert await send_task, notices
        assert len(requests) == 1
        assert requests[0].draft == armed
        assert composer.draft_text() == " suffix"
        assert store.session_draft(session.id) == " suffix"


ARMED = "/nosuchcommand"


async def _speak_armed_send(
    monkeypatch,
    host,
    pilot,
    gateway,
    as_read_returns,
    *,
    exercise_background_reads: bool = False,
):
    """Speak "Console, send." on an armed unknown command; wait for its ack.

    The tokenless send captures the draft, then awaits the skill context.
    as_read_returns(composer) runs once in that spoken worker as the held
    read returns, before the draft-change handler can disarm the command.
    Other skill consumers receive the same valid empty context without
    claiming the gate or editing the draft. Hook review remains live.

    Returns:
        The console, composer, store, session id, spoken acks and notices.
    """
    from textual.worker import get_current_worker

    from tldw_chatbook.UI.Console_Modules.hooks import in_worker_task

    console, composer = await ready_console(host, pilot, gateway)
    store = console._ensure_console_chat_store()
    session_id = store.active_session_id
    entered, release = asyncio.Event(), asyncio.Event()
    claimed, applied = [], []

    async def held_skill_context():
        if entered.is_set() or not in_worker_task():
            return {}
        worker = get_current_worker()
        if worker.group != "console-voice-send-test":
            return {}
        claimed.append(worker)
        entered.set()
        await release.wait()
        as_read_returns(composer)
        applied.append(worker)
        return {}

    async def no_blocked_match(_name, _summaries):
        if exercise_background_reads:
            # This is still the spoken worker, after its first read returned.
            assert await held_skill_context() == {}
            assert applied == claimed
        return False

    monkeypatch.setattr(
        console._skill, "_fetch_console_skill_context", held_skill_context
    )
    monkeypatch.setattr(
        console._skill, "_console_skill_blocked_summaries", lambda _c: ()
    )
    monkeypatch.setattr(
        console._skill, "_console_skill_blocked_match_response", no_blocked_match
    )
    spoken: list[str] = []
    monkeypatch.setattr(console, "_speak_status", spoken.append)
    notices = _record_notices(host)
    gateway.validation_release.set()

    try:
        if exercise_background_reads:
            draft_before = composer.draft_text()
            background = console.run_worker(
                console._skill._refresh_console_skill_candidates(),
                group="console-skill-discovery",
                exit_on_error=False,
            )
            await until(lambda: background.is_finished)
            await background.wait()
            assert not entered.is_set() and not claimed and not applied
            assert composer.draft_text() == draft_before
        composer.load_draft(ARMED)
        store.set_session_draft(session_id, ARMED)
        console._console_unknown_send_armed = ARMED
        worker = _speak_send(console, session_id)
        await until(entered.is_set)
        # Eager workers can reach the read before _speak_send returns.
        assert claimed == [worker]
        release.set()
        await until(lambda: bool(spoken))
        assert applied == [worker]
        return console, composer, store, session_id, spoken, notices
    finally:
        release.set()


@pytest.mark.asyncio
async def test_spoken_send_sends_its_capture_and_keeps_text_typed_after_it(
    monkeypatch,
):
    """TASK-38689: a tokenless send edited after its capture is sent, not refused.

    The edit lands as the skill read returns (``_speak_armed_send``). On dev
    the wiring's live-vs-stash check then refused with "Draft changed; Send
    again." and nothing was sent. Owner decision 2026-11-03 (TASK-340 wins):
    the captured text reaches the provider and the edit stays as the next
    draft.
    """
    host, gateway, _timeline = build()
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            (
                console,
                composer,
                store,
                session_id,
                spoken,
                notices,
            ) = await _speak_armed_send(
                monkeypatch, host, pilot, gateway, lambda c: c.insert_text("x")
            )
            assert spoken == ["Sent."], notices
            try:
                await until(lambda: gateway.stream_calls == 1)
            except AssertionError as error:
                controller = console._ensure_console_chat_controller()
                error.add_note(repr(controller.run_state_for(session_id)))
                raise
            await _idle(host, console, pilot, session_id)

            assert _sent_or_queued(console, session_id) == [ARMED]
            assert gateway.stream_calls == 1
            assert composer.draft_text() == "x"
            assert store.session_draft(session_id) == "x"
            assert "Draft changed; Send again." not in notices


@pytest.mark.asyncio
async def test_spoken_send_skill_read_ignores_background_and_repeated_fetches(
    monkeypatch,
):
    """A popup refresh cannot claim the spoken edit or consume it twice."""
    host, gateway, _timeline = build()
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            (
                console,
                composer,
                store,
                session_id,
                spoken,
                notices,
            ) = await _speak_armed_send(
                monkeypatch,
                host,
                pilot,
                gateway,
                lambda c: c.insert_text("x"),
                exercise_background_reads=True,
            )
            assert spoken == ["Sent."], notices
            try:
                await until(lambda: gateway.stream_calls == 1)
            except AssertionError as error:
                controller = console._ensure_console_chat_controller()
                error.add_note(repr(controller.run_state_for(session_id)))
                raise
            await _idle(host, console, pilot, session_id)
            assert _sent_or_queued(console, session_id) == [ARMED]
            assert gateway.stream_calls == 1
            assert composer.draft_text() == "x"
            assert store.session_draft(session_id) == "x"
            assert "Draft changed; Send again." not in notices


@pytest.mark.asyncio
async def test_spoken_send_of_a_capture_another_send_took_is_not_sent_again(
    monkeypatch,
):
    """TASK-38689 review: a capture another send already took stays unsent.

    Another send captures and commits the same draft as the spoken send's
    skill read returns, so the spoken send's capture is spent. The wiring's
    old refusal of any composer change covered this; declining alone sent
    the draft a second time through the ordinary dispatch. A spent capture
    is still not sent: "Not sent." and no provider call. No "Unknown command"
    row either, so "Not sent." comes from the spent-capture check, not from
    a disarmed command's hint.
    """

    def another_send_takes_it(composer):
        assert composer.commit_captured_draft(composer.capture_draft_for_send())

    host, gateway, _timeline = build()
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            (
                console,
                composer,
                store,
                session_id,
                spoken,
                notices,
            ) = await _speak_armed_send(
                monkeypatch, host, pilot, gateway, another_send_takes_it
            )
            assert spoken == ["Not sent."], notices
            await _idle(host, console, pilot, session_id)

            assert gateway.stream_calls == 0
            assert _sent_or_queued(console, session_id) == []
            assert composer.draft_text() == ""
            system_rows = [
                message.content
                for message in store.messages_for_session(session_id)
                if message.role.value == "system"
            ]
            assert not any(row.startswith("Unknown command") for row in system_rows), (
                system_rows
            )


@pytest.mark.asyncio
async def test_console_blocked_send_retains_exact_recovery_after_runtime_custody(
    monkeypatch,
):
    app = _build_console_send_test_app()
    _configure_native_ready_console(app, model="test-model")
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = BlockedGateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()
        composer.insert_text_as_paste("pasted payload " * 20)
        composer.insert_text(" tail")
        # TASK-33622.1: this used to unfurl the token fully first (collapsed
        # -> confirm -> expanded), because Enter only sent once no token was
        # left to step. Enter always sends now (owner decision 2026-10-30),
        # so the collapsed draft sends as it is, in full.
        assert not composer.has_pending_paste_confirmation()
        assert composer.has_paste_segments()
        expected = composer.draft_text()
        turn_ids = _record_launches(monkeypatch, console)

        stash = composer.capture_draft_for_send()
        assert stash is not None
        assert await console._dispatch_console_draft_send(stash.text, stash=stash)
        assert turn_ids
        with pytest.raises(RuntimeError, match="refused before durable"):
            await console._console_runtime().wait_for_turn(turn_ids[0])

        session_id = console._ensure_console_chat_store().active_session_id
        recovery = console._console_runtime().recoveries_for_session(session_id)
        assert [entry.draft for entry in recovery] == [expected]
        assert composer.draft_text() == ""


@pytest.mark.asyncio
async def test_console_double_enter_sends_once_and_loses_nothing(monkeypatch):
    """A second Enter before the first Pressed handler runs must not
    overwrite the pending stash with None (that ate the message)."""
    app = _ready_openai_app(monkeypatch, "unused")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        monkeypatch.setattr(console, "_console_setup_modal_blocking", lambda: False)
        monkeypatch.setattr(
            console, "_should_capture_console_input", lambda _composer: True
        )
        monkeypatch.setattr(console, "_console_command_popup_or_none", lambda: None)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()
        controller = console._ensure_console_chat_controller()
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )
        entered = asyncio.Event()
        release = asyncio.Event()
        submitted: list[str] = []

        async def submit_once(draft, **kwargs):
            submitted.append(draft)
            entered.set()
            await release.wait()
            kwargs["custody_acceptance_hook"]()
            return ConsoleSubmitResult(accepted=True, should_clear_draft=True)

        async def run_chain(*, session_id, initial_turn):
            return await initial_turn()

        monkeypatch.setattr(controller, "submit_draft", submit_once)
        monkeypatch.setattr(controller, "run_prompt_chain", run_chain)
        turn_ids = _record_launches(monkeypatch, console)
        composer.load_draft("line one")

        _press_enter_synchronously(console)
        _press_enter_synchronously(console)

        # The send prepares off the UI pump before custody (TASK-43748).
        await until(entered.is_set)
        assert len(turn_ids) == 1

        release.set()
        await console._console_runtime().wait_for_turn(turn_ids[0])

        store = console._ensure_console_chat_store()
        assert submitted == ["line one"]
        assert store.active_session_id is not None
        assert composer.draft_text() == ""


@pytest.mark.asyncio
async def test_console_submit_exception_retains_exact_recovery_and_keeps_app_alive(
    monkeypatch,
):
    """A post-custody exception retains the draft without overwriting UI."""
    app = _ready_openai_app(monkeypatch, "never used")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()
        controller = console._ensure_console_chat_controller()

        async def exploding_submit(draft, **kwargs):
            raise RuntimeError("provider imploded")

        monkeypatch.setattr(controller, "submit_draft", exploding_submit)
        # The dispatch that takes custody before the submit (TASK-43748): a
        # received send keeps its text in the composer until it is accepted
        # (TASK-33621.20), so its refusal never cleared the composer.
        _record_launches(monkeypatch, console)
        composer.load_draft("precious draft")

        _press_enter_synchronously(console)
        runtime = console._console_runtime()
        # The send prepares off the UI pump before its turn runs (TASK-43748).
        await until(
            lambda: runtime.recoveries_for_session(controller.store.active_session_id)
        )

        assert composer.draft_text() == ""
        (recovery,) = runtime.recoveries_for_session(controller.store.active_session_id)
        assert recovery.draft == "precious draft"
        runtime.restore_turn_recovery(recovery.turn_id)
        console._prompt_queue._load_recovered_turn(recovery.session_id)
        assert composer.draft_text() == "precious draft"
        # App survived the worker exception (queries still work).
        assert console.query_one("#console-native-composer", ConsoleComposerBar)


# ---------------------------------------------------------------------------
# TASK-4 (D2 fix wave): the swallowed send -- resolve the session at
# dispatch, no silent refusals, guard the no-op press.
#
# Fresh-profile arrangement below: no active session before the send, the
# gap the historical "" sentinel exploited. Additive beside the six tests
# above, which all assume an active session already exists.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_console_fresh_profile_first_send_resolves_real_session_not_sentinel(
    monkeypatch,
):
    """A send with no active chat at Enter never uses the "" sentinel.

    Enter's acknowledgement asks the Console for a sync, which gives the
    store an active chat and shows it. A send whose chat check runs after
    that is refused by name with its text kept in its chat (TASK-43748).
    The test holds the send until that sync has shown the new chat
    (TASK-45537): which ran first used to be left to the event loop, and a
    send admitted first goes out to the composer's chat instead, as the
    unbound-composer guard intends (`refuse_send_from_unbound_composer`).
    """
    app = _ready_openai_app(monkeypatch, "unused")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        monkeypatch.setattr(console, "_console_setup_modal_blocking", lambda: False)
        monkeypatch.setattr(
            console, "_should_capture_console_input", lambda _composer: True
        )
        monkeypatch.setattr(console, "_console_command_popup_or_none", lambda: None)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()

        store = console._ensure_console_chat_store()
        owning_session_id = console._console_visible_draft_session_id
        assert owning_session_id is not None

        groups: list[str] = []
        real_run_worker = console.run_worker

        def spying_run_worker(work, **kwargs):
            groups.append(kwargs.get("group", ""))
            return real_run_worker(work, **kwargs)

        monkeypatch.setattr(console, "run_worker", spying_run_worker)
        controller = console._ensure_console_chat_controller()
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )
        submitted: list[tuple[str, str]] = []

        async def submit_once(draft, **kwargs):
            submitted.append((draft, kwargs["session_id"]))
            kwargs["custody_acceptance_hook"]()
            return ConsoleSubmitResult(accepted=True, should_clear_draft=True)

        async def run_chain(*, session_id, initial_turn):
            return await initial_turn()

        monkeypatch.setattr(controller, "submit_draft", submit_once)
        monkeypatch.setattr(controller, "run_prompt_chain", run_chain)
        turn_ids = _record_launches(monkeypatch, console)
        scheduled = _capture_scheduled_sends(monkeypatch)
        notices: list[tuple[str, str]] = []
        console.app_instance.notify = lambda message, **kwargs: notices.append(
            (str(message), kwargs.get("severity", ""))
        )

        composer.load_draft("hello fresh")
        # A send waits for the one-time tools check (TASK-43755); let it land.
        await until(
            lambda: not console.app_instance._full_agent_tools_check_pending(),
            timeout=60,
        )
        # Fresh-profile arrangement: no active session at the moment Enter
        # is pressed (whatever the mount-time sync worker created so far is
        # deliberately orphaned here -- the point is the STORE STATE at
        # Enter, not how a real user would reach it). Set last, with no
        # await before Enter: `_ensure_console_chat_controller` above
        # re-derives the provider selection, which creates and activates a
        # blank chat, so a store nulled before it had an active chat again
        # at Enter (TASK-45537).
        assert console._console_visible_draft_session_id == owning_session_id
        store.active_session_id = None
        _press_enter_synchronously(console)
        await until(lambda: scheduled)
        # TASK-43748 (round 31 review, A2): the Console's own sync gives the
        # store an active chat and shows it, so the send is refused by name.
        # The send is held at its hand-off until that sync has shown the new
        # chat (TASK-45537): left to the event loop, the sync landed before
        # the send's chat check on Windows (7 of 7 probes) and after its
        # admission in two Linux CI runs, where the send went out to the
        # composer's chat and this wait for a notice timed out.
        await until(
            lambda: (
                console._console_visible_draft_session_id
                not in (None, owning_session_id)
            )
        )
        assert len(scheduled) == 1
        assert await scheduled[0]() is False
        assert console._console_pending_send is None
        # Pinned: nothing goes out, under the "" id or any other; the
        # refusal is not silent; the text stays in its chat.
        await pilot.pause(0.3)
        assert submitted == [] and turn_ids == []
        assert notices == [
            (
                "Console chat changed before send; the draft was kept in its "
                "original chat.",
                "warning",
            )
        ]
        assert store.session_draft(owning_session_id) == "hello fresh"
        assert store.active_session_id not in (None, "", owning_session_id)
        # Admission never creates a screen-owned console-run worker.
        assert [g for g in groups if g.startswith("console-run-")] == []


@pytest.mark.asyncio
async def test_console_active_run_queues_without_a_screen_worker(monkeypatch):
    """An accepted active turn routes the next draft to its runtime-owned queue."""
    app = _ready_openai_app(monkeypatch, "unused")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        # The faked active run below stands for an earlier send, which only
        # follows a settled attach. Queued before it, the send captures the
        # still-cold skill sources as a deferred capture, and sealing the
        # queued capture refuses with "Original queued skill preparation
        # changed; send again." (TASK-40714 review).
        await until(
            lambda: (
                console._console_attach_reconciled
                and not console._console_attach_reconcile_running
            )
        )
        # The earlier accepted turn also follows its original trust discovery.
        await until(lambda: console._skill._console_skill_refresh_serial > 0)
        for worker in tuple(host.workers):
            if worker.node is console and worker.group == "console-skill-discovery":
                await await_background_task(
                    worker._task, what="the original Console skill discovery"
                )
                # Textual's Task can swallow cancellation; keep its Worker outcome.
                await worker.wait()

        controller = console._ensure_console_chat_controller()
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )
        store = controller.store
        session = store.ensure_session()
        initial_snapshot = controller.prompt_queue_registry.snapshot(session.id)
        began = controller.prompt_queue_registry.begin_chain(
            session.id,
            context_epoch=store.conversation_context_epoch(session.id),
            expected_revision=initial_snapshot.revision,
        )
        assert began.applied
        accepted_activity = replace(
            controller.activity_for(session.id),
            occupies_slot=True,
            accepted_live_turn=True,
        )
        monkeypatch.setattr(
            controller,
            "activity_for",
            lambda target_session_id: (
                accepted_activity
                if target_session_id == session.id
                else controller.prompt_queue_coordinator.activity(target_session_id)
            ),
        )
        # Simulate the race `_active_run_rejection` defends against: by the
        # time the dispatched worker's `submit_draft` actually runs, another
        # send already put this session's run state into STREAMING.
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.STREAMING, "already streaming"),
            session_id=session.id,
        )

        result = await console._dispatch_console_draft_send("hello")

        assert result is True
        snapshot = controller.prompt_queue_registry.snapshot(session.id)
        assert [entry.preview for entry in snapshot.entries] == ["hello"]


@pytest.mark.asyncio
async def test_console_synchronous_custody_refusal_notifies_and_keeps_draft(
    monkeypatch,
):
    """A refusal before runtime custody leaves the captured revision live."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("keep me")
        stash = composer.capture_draft_for_send()
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )

        def refuse(_draft: str, _session_id: str) -> str:
            raise RuntimeError("Console session is closed.")

        monkeypatch.setattr(console._prompt_queue, "_launch_chain", refuse)

        notices: list[tuple[str, str]] = []
        console.app_instance.notify = lambda message, **kwargs: notices.append(
            (str(message), kwargs.get("severity", ""))
        )

        sent = await console._dispatch_console_draft_send("keep me", stash=stash)

        assert sent is False
        assert notices == [("Console session is closed.", "warning")]
        assert composer.draft_text() == "keep me"


@pytest.mark.asyncio
async def test_console_deleted_owner_refuses_and_keeps_captured_inputs(monkeypatch):
    """A session deleted during admission becomes the normal custody refusal."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("keep deleted owner draft")
        stash = composer.capture_draft_for_send()
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        attachment = PendingAttachment(
            "/private/deleted-owner.png",
            "deleted-owner.png",
            "image",
            "attachment",
            data=b"private attachment",
        )
        assert store.add_pending_attachment(session.id, attachment)
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )
        controller = console._ensure_console_chat_controller()

        def delete_owner(_session_id: str) -> None:
            store.close_session(session.id)
            return None

        monkeypatch.setattr(controller, "send_refusal_copy", delete_owner)
        notices: list[tuple[str, str]] = []
        console.app_instance.notify = lambda message, **kwargs: notices.append(
            (str(message), kwargs.get("severity", ""))
        )

        sent = await console._dispatch_console_draft_send(
            stash.text, stash=stash, session_id=session.id
        )

        assert sent is False
        assert notices == [("Console session is closed.", "warning")]
        assert composer.draft_text() == "keep deleted owner draft"
        assert session.pending_attachments == [attachment]


@pytest.mark.asyncio
async def test_console_valid_owner_internal_key_error_is_not_a_custody_refusal(
    monkeypatch,
):
    """A valid owner's unrelated admission defect must remain observable."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("keep valid owner draft")
        stash = composer.capture_draft_for_send()
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        attachment = PendingAttachment(
            "/private/valid-owner.png",
            "valid-owner.png",
            "image",
            "attachment",
            data=b"private attachment",
        )
        assert store.add_pending_attachment(session.id, attachment)
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )
        monkeypatch.setattr(
            console._ensure_console_chat_controller(),
            "send_refusal_copy",
            lambda _session_id: None,
        )

        def fail_internal_context(_session_id: str) -> None:
            raise KeyError("internal settings lookup")

        monkeypatch.setattr(
            console._session,
            "_build_console_turn_execution_context",
            fail_internal_context,
        )

        with pytest.raises(KeyError, match="internal settings lookup"):
            await console._dispatch_console_draft_send(
                stash.text, stash=stash, session_id=session.id
            )

        assert composer.draft_text() == "keep valid owner draft"
        assert store.pending_attachments(session.id) == [attachment]


@pytest.mark.asyncio
async def test_console_hidden_send_keeps_draft_and_unblocks_next_send(
    monkeypatch,
):
    """A hidden Send keeps its capture live and does not latch Enter."""
    app = _ready_openai_app(monkeypatch, "unused")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        monkeypatch.setattr(console, "_console_setup_modal_blocking", lambda: False)
        monkeypatch.setattr(
            console, "_should_capture_console_input", lambda _composer: True
        )
        monkeypatch.setattr(console, "_console_command_popup_or_none", lambda: None)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()
        controller = console._ensure_console_chat_controller()
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )
        entered = asyncio.Event()
        release = asyncio.Event()
        submitted: list[str] = []

        async def submit_once(draft, **kwargs):
            submitted.append(draft)
            entered.set()
            await release.wait()
            kwargs["custody_acceptance_hook"]()
            return ConsoleSubmitResult(accepted=True, should_clear_draft=True)

        async def run_chain(*, session_id, initial_turn):
            return await initial_turn()

        monkeypatch.setattr(controller, "submit_draft", submit_once)
        monkeypatch.setattr(controller, "run_prompt_chain", run_chain)
        turn_ids = _record_launches(monkeypatch, console)
        composer.load_draft("no-op test")

        send_button = console.query_one("#console-send-message", Button)
        send_button.styles.display = "none"

        _press_enter_synchronously(console)
        await pilot.pause()

        assert composer.draft_text() == "no-op test"
        assert console._console_pending_send is None
        assert turn_ids == []

        send_button.styles.display = "block"
        _press_enter_synchronously(console)
        # The send prepares off the UI pump before custody (TASK-43748).
        await until(entered.is_set)
        assert len(turn_ids) == 1

        release.set()
        await console._console_runtime().wait_for_turn(turn_ids[0])

        assert submitted == ["no-op test"]
        assert composer.draft_text() == ""


@pytest.mark.asyncio
async def test_console_deferred_enter_refuses_after_owning_session_changes(
    monkeypatch,
):
    """A delayed A callback must never borrow B's config or attachments."""

    app = _ready_openai_app(monkeypatch, "unused")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        monkeypatch.setattr(console, "_console_setup_modal_blocking", lambda: False)
        monkeypatch.setattr(
            console, "_should_capture_console_input", lambda _composer: True
        )
        monkeypatch.setattr(console, "_console_command_popup_or_none", lambda: None)
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()

        store = console._ensure_console_chat_store()
        session_a = store.ensure_session()
        console._session._sync_console_session_draft()
        composer.load_draft("draft for A")
        store.set_session_draft(session_a.id, "draft for A")

        scheduled = _capture_scheduled_sends(monkeypatch)
        context_sessions: list[str] = []
        original_context = console._session._build_console_turn_execution_context

        def record_context(session_id: str):
            context_sessions.append(session_id)
            return original_context(session_id)

        monkeypatch.setattr(
            console._session, "_build_console_turn_execution_context", record_context
        )
        accepted_sessions: list[str] = []
        runtime = console._console_runtime()
        original_accept = runtime.accept_turn

        def record_accept(request, **kwargs):
            accepted_sessions.append(request.session_id)
            return original_accept(request, **kwargs)

        monkeypatch.setattr(runtime, "accept_turn", record_accept)

        _press_enter_synchronously(console)
        await _until_scheduled(pilot, scheduled)

        session_b = store.create_session(title="Session B")
        store.set_session_draft(session_b.id, "draft for B")
        console._session._sync_console_session_draft()
        assert composer.draft_text() == "draft for B"

        assert await scheduled[0]() is False

        assert context_sessions == []
        assert accepted_sessions == []
        assert console._console_pending_send is None
        assert store.session_draft(session_a.id) == "draft for A"
        assert store.session_draft(session_b.id) == "draft for B"
        assert composer.draft_text() == "draft for B"


@pytest.mark.asyncio
async def test_console_same_session_send_waits_for_pending_enter_token(monkeypatch):
    """A tokenless A send cannot race A's already-scheduled Enter send."""

    app = _ready_openai_app(monkeypatch, "unused")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        monkeypatch.setattr(console, "_console_setup_modal_blocking", lambda: False)
        monkeypatch.setattr(
            console, "_should_capture_console_input", lambda _composer: True
        )
        monkeypatch.setattr(console, "_console_command_popup_or_none", lambda: None)
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()

        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        console._session._sync_console_session_draft()
        composer.load_draft("one A draft")
        store.set_session_draft(session.id, composer.draft_text())

        scheduled = _capture_scheduled_sends(monkeypatch)
        context_sessions = _record_context_sessions(monkeypatch)
        requests: list[object] = []
        runtime = console._console_runtime()
        original_accept = runtime.accept_turn

        def record_accept(request, **kwargs):
            requests.append(request)
            return original_accept(request, **kwargs)

        monkeypatch.setattr(runtime, "accept_turn", record_accept)

        _press_enter_synchronously(console)
        await _until_scheduled(pilot, scheduled)
        pending = console._console_pending_send
        send_button = console.query_one("#console-send-message", Button)

        assert not await console.handle_console_send_message(
            Button.Pressed(send_button)
        )
        assert context_sessions == []
        assert requests == []
        assert console._console_pending_send is pending

        assert await scheduled[0]()
        assert context_sessions == [session.id]
        assert len(requests) == 1
        assert requests[0].draft == "one A draft"
        assert console._console_pending_send is None


@pytest.mark.asyncio
async def test_console_mouse_send_cannot_claim_another_sessions_pending_enter(
    monkeypatch,
):
    """B sends its live draft while A's scheduled capture remains A-owned."""

    app = _ready_openai_app(monkeypatch, "unused")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        monkeypatch.setattr(console, "_console_setup_modal_blocking", lambda: False)
        monkeypatch.setattr(
            console, "_should_capture_console_input", lambda _composer: True
        )
        monkeypatch.setattr(console, "_console_command_popup_or_none", lambda: None)
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()

        store = console._ensure_console_chat_store()
        session_a = store.ensure_session()
        console._session._sync_console_session_draft()
        composer.load_draft("draft for A")
        store.set_session_draft(session_a.id, "draft for A")

        scheduled = _capture_scheduled_sends(monkeypatch)
        context_sessions = _record_context_sessions(monkeypatch)
        attachment_sessions: list[str] = []
        original_pending_attachments = store.pending_attachments

        def record_pending_attachments(session_id: str):
            attachment_sessions.append(session_id)
            return original_pending_attachments(session_id)

        requests: list[object] = []
        runtime = console._console_runtime()
        original_accept = runtime.accept_turn

        def record_accept(request, **kwargs):
            requests.append(request)
            return original_accept(request, **kwargs)

        monkeypatch.setattr(runtime, "accept_turn", record_accept)

        _press_enter_synchronously(console)
        await _until_scheduled(pilot, scheduled)

        session_b = store.create_session(title="Session B")
        store.set_session_draft(session_b.id, "draft for B")
        console._session._sync_console_session_draft()
        # From B's send on (A's acknowledgement paint read A's own state).
        monkeypatch.setattr(store, "pending_attachments", record_pending_attachments)
        send_button = console.query_one("#console-send-message", Button)

        assert await console.handle_console_send_message(Button.Pressed(send_button))
        assert len(requests) == 1
        request = requests[0]
        assert request.session_id == session_b.id
        assert request.draft == "draft for B"
        assert context_sessions == [session_b.id]
        # Current dev's question/image send guard also reads attachments;
        # every read must still use B, never the pending Enter's owner A.
        assert attachment_sessions and set(attachment_sessions) == {session_b.id}
        assert store.session_draft(session_a.id) == "draft for A"
        assert console._console_pending_send is not None

        assert await scheduled[0]() is False
        assert len(requests) == 1
        assert console._console_pending_send is None

        # The A callback claimed only A's token and released the Enter gate.
        composer.load_draft("next draft for B")
        store.set_session_draft(session_b.id, composer.draft_text())
        _press_enter_synchronously(console)
        await _until_scheduled(pilot, scheduled, count=2)


@pytest.mark.asyncio
async def test_console_session_switch_during_admission_does_not_commit_into_new_view(
    monkeypatch,
):
    app = _ready_openai_app(monkeypatch, "unused")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        monkeypatch.setattr(
            console._prompt_queue, "_blocked_reason_accessor", lambda: ""
        )
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        session_a = store.ensure_session()
        console._session._sync_console_session_draft()
        composer.load_draft("accepted A revision")
        store.set_session_draft(session_a.id, "accepted A revision")
        session_b = store.create_session(title="Session B", activate=False)
        store.set_session_draft(session_b.id, "untouched B draft")
        stash = composer.capture_draft_for_send()
        assert stash is not None

        def admit_then_switch(draft: str, session_id: str) -> str:
            assert draft == "accepted A revision"
            assert session_id == session_a.id
            store.switch_session(session_b.id)
            console._session._sync_console_session_draft()
            return "turn-a"

        monkeypatch.setattr(console._prompt_queue, "_launch_chain", admit_then_switch)

        assert await console._dispatch_console_draft_send(
            stash.text, stash=stash, session_id=session_a.id
        )

        assert console._console_visible_draft_session_id == session_b.id
        assert composer.draft_text() == "untouched B draft"
        assert store.session_draft(session_b.id) == "untouched B draft"


@pytest.mark.asyncio
async def test_console_enter_schedules_visible_send_without_a_watchdog(monkeypatch):
    """Enter hands its capture to one scheduled send; no timer releases it.

    The send is painted "Sending…" first (TASK-33620.5): its frame-length
    hand-off hops dispatch the send and never release the capture.
    """
    host, gateway, _timeline = build()

    async with host.run_test(size=(160, 48)) as pilot:
        console, composer = await ready_console(host, pilot, gateway)
        composer.load_draft("scheduled directly")
        send_button = console.query_one("#console-send-message", Button)
        await until(lambda: send_button.display and not send_button.disabled)
        scheduled = _capture_scheduled_sends(monkeypatch)

        _press_enter_synchronously(console)
        pending = console._console_pending_send
        assert pending is not None
        await _until_scheduled(pilot, scheduled)
        await pilot.pause(0.3)

        assert len(scheduled) == 1
        assert console._console_pending_send is pending
        assert composer.draft_text() == "scheduled directly"


async def _finish_test_custody(console):
    """Finish the one turn a custody dispatch accepted.

    TASK-43748: the three tests below were flaky because a stock Send took
    either route. The received route holds the send for its hook review in a
    worker (the dispatch returns False, TASK-33621.28) and keeps its text in
    the composer until it is accepted (TASK-33621.20); the dispatch they pin
    takes custody first and clears the captured draft then. ``_record_launches``
    keeps them on that dispatch.
    """
    runtime = console._console_runtime()
    record = next(iter(runtime._turn_custody.values()))
    try:
        await runtime.wait_for_turn(record.turn_id)
    except RuntimeError as exc:
        assert "refused before durable acceptance" in str(exc)
    await asyncio.sleep(0)
    return runtime, record.turn_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "keyboard,late_text",
    [(False, ""), (False, "new draft"), (True, ""), (True, "new draft")],
)
async def test_setup_refusal_after_custody_preserves_exact_recovery(
    monkeypatch, keyboard, late_text
):
    app = _ready_openai_app(monkeypatch, "never used")
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        controller = console._ensure_console_chat_controller()
        store = controller.store
        session = store.ensure_session()
        console._session._sync_console_session_draft()
        composer.load_draft("original draft")
        stash = composer.capture_draft_for_send()

        async def refuse_after_setup(*, session_id, initial_turn):
            if late_text:
                composer.insert_text(late_text)
                store.set_session_draft(session_id, late_text)
            return ConsoleSubmitResult(False, False, "Setup cancelled")

        monkeypatch.setattr(controller, "run_prompt_chain", refuse_after_setup)
        _record_launches(monkeypatch, console)  # see _finish_test_custody
        if keyboard:
            assert await console._dispatch_console_draft_send(
                "original draft", stash=stash, session_id=session.id
            )
        else:
            assert await console.handle_console_send_message(
                Button.Pressed(console.query_one("#console-send-message", Button))
            )
        runtime, turn_id = await _finish_test_custody(console)
        assert composer.draft_text() == late_text
        (recovery,) = runtime.recoveries_for_session(session.id)
        assert recovery.turn_id == turn_id
        assert recovery.draft == "original draft"
        if late_text:
            with pytest.raises(RuntimeError, match="live draft changed"):
                runtime.restore_turn_recovery(turn_id)
            assert composer.draft_text() == late_text
            assert runtime.recoveries_for_session(session.id) == (recovery,)
        else:
            runtime.restore_turn_recovery(turn_id)
            console._prompt_queue._load_recovered_turn(session.id)
            assert composer.draft_text() == "original draft"
            assert runtime.recoveries_for_session(session.id) == ()


@pytest.mark.asyncio
async def test_refusal_recovery_restore_never_overwrites_another_visible_owner(
    monkeypatch,
):
    app = _ready_openai_app(monkeypatch, "never used")
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        controller = console._ensure_console_chat_controller()
        store = controller.store
        session = store.ensure_session()
        console._session._sync_console_session_draft()
        composer.load_draft("A private draft")
        stash = composer.capture_draft_for_send()
        other = None

        async def refuse_after_setup(*, session_id, initial_turn):
            nonlocal other
            other = store.create_session(title="B")
            store.set_session_draft(other.id, "B private draft")
            console._session._sync_console_session_draft()
            return ConsoleSubmitResult(False, False, "Setup cancelled")

        monkeypatch.setattr(controller, "run_prompt_chain", refuse_after_setup)
        _record_launches(monkeypatch, console)  # see _finish_test_custody
        assert await console._dispatch_console_draft_send(
            "A private draft", stash=stash, session_id=session.id
        )
        runtime, turn_id = await _finish_test_custody(console)
        assert composer.draft_text() == "B private draft"
        runtime.restore_turn_recovery(turn_id)
        assert store.session_draft(session.id) == "A private draft"
        assert store.session_draft(other.id) == "B private draft"
        assert composer.draft_text() == "B private draft"
        # The test switched the visible chat to B on purpose; let that
        # widget swap finish before the app shuts down. Under load it was
        # still pruning children when _shutdown gathered their tasks, which
        # raised CancelledError after every assertion had passed (r31 review 2).
        await pilot.pause()
        await _wait_for_selector(console, pilot, "#console-native-composer")


@pytest.mark.asyncio
@pytest.mark.parametrize("keyboard", [False, True])
@pytest.mark.parametrize("durable", [False, True])
async def test_custody_refusal_recovery_respects_durable_acceptance_and_undo(
    monkeypatch, keyboard, durable
):
    app = _ready_openai_app(monkeypatch, "never used")
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        controller = console._ensure_console_chat_controller()
        session = controller.store.ensure_session()
        console._session._sync_console_session_draft()
        composer.insert_text("original")
        composer.insert_text(" draft")
        composer.insert_text(" extra")
        assert composer.undo()
        stash = composer.capture_draft_for_send()

        async def refuse(draft, **kwargs):
            if durable:
                kwargs["custody_acceptance_hook"]()
            return ConsoleSubmitResult(False, False, "Setup result")

        async def run_chain(*, session_id, initial_turn):
            return await initial_turn()

        monkeypatch.setattr(controller, "submit_draft", refuse)
        monkeypatch.setattr(controller, "run_prompt_chain", run_chain)
        _record_launches(monkeypatch, console)  # see _finish_test_custody
        if keyboard:
            assert await console._dispatch_console_draft_send(
                "original draft", stash=stash, session_id=session.id
            )
        else:
            assert await console.handle_console_send_message(
                Button.Pressed(console.query_one("#console-send-message", Button))
            )
        runtime, turn_id = await _finish_test_custody(console)
        assert composer.draft_text() == ""
        assert not composer.undo()
        assert not composer.redo()
        if durable:
            assert runtime.recoveries_for_session(session.id) == ()
        else:
            runtime.restore_turn_recovery(turn_id)
            console._prompt_queue._load_recovered_turn(session.id)
            assert composer.draft_text() == "original draft"
            # Explicit recovery is a new draft; consumed edits never leak back
            # through the old send revision's undo/redo history.
            assert not composer.redo()


@pytest.mark.asyncio
async def test_console_queued_send_made_before_attach_finishes_is_not_refused(
    monkeypatch,
):
    """TASK-41309: a REAL streaming run, a queued Send, attach still pending."""
    from Tests.UI.test_console_native_chat_flow import WaitingGateway
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    gateway = WaitingGateway()
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: gateway
    release_attach = asyncio.Event()
    real_attach = ChatScreen._reconcile_console_after_attach

    async def slow_attach(self):
        await release_attach.wait()
        return await real_attach(self)

    monkeypatch.setattr(ChatScreen, "_reconcile_console_after_attach", slow_attach)
    # Observe the sealed handoff the queued turn will later claim, and prove
    # the seal refuses any copy but the one the runtime stamped for the queue:
    # a changed copy, and (TASK-41649) a structurally equal one.
    from contextlib import contextmanager

    from tldw_chatbook.Chat import console_configuration_preparation as prep

    real_seal = prep.seal_pending_queue_capture
    observed: list = []

    @contextmanager
    def spy(controller, session, configuration):
        raw = prep._mcp_capture_witness.get()
        for bad in (
            replace(configuration, rag_defaults={"top_k": 99}),
            replace(configuration),
        ):
            with pytest.raises(RuntimeError, match="skill preparation changed"):
                with real_seal(controller, session, bad):
                    pass
        prep._mcp_capture_witness.set((*raw[:-4], None, *raw[-3:]))
        try:
            with pytest.raises(RuntimeError, match="skill preparation changed"):
                with real_seal(controller, session, configuration):
                    pass
        finally:
            prep._mcp_capture_witness.set(raw)
        with real_seal(controller, session, configuration):
            transfer = prep._mcp_capture_witness.get()
            observed.append((configuration, transfer.witness[-4], transfer.witness[-5]))
            yield

    monkeypatch.setattr(prep, "seal_pending_queue_capture", spy)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("first")
        console.query_one("#console-send-message", Button).press()
        await asyncio.wait_for(gateway.started.wait(), timeout=10)
        assert not console._console_attach_reconciled  # attach still pending
        controller = console._ensure_console_chat_controller()
        session_id = controller.store.active_session_id
        result = await asyncio.wait_for(
            console._dispatch_console_draft_send("second"), timeout=20
        )
        assert result is True
        await pilot.pause(0.3)
        snapshot = controller.prompt_queue_registry.snapshot(session_id)
        assert [e.preview for e in snapshot.entries] == ["second"]
        # The sealed original is the dispatcher's copy, so the ordinary tree's
        # `record.request.configuration is original` custody check holds.
        (copy, sealed_original, deferred), = observed
        assert sealed_original is copy and copy.skill_capture_pending
        assert deferred is not None
        release_attach.set()
        gateway.release.set()
        await until(lambda: console._console_attach_reconciled)


@pytest.mark.asyncio
async def test_console_send_the_tools_check_outlasts_is_refused_by_name(monkeypatch):
    """TASK-43755: past the hold's bound the send says why and keeps its draft.

    Owner decision 2026-12-03, "Hold until the check lands": a send waits for
    the one-time Full agent tools check (its boot worker can write config).
    One that outlasts ``SEND_HOLD_SECONDS`` is refused before it captures
    anything, never sent to fail as "Response recovery failed".
    """
    from tldw_chatbook.Agents import full_agent_tools_upgrade as upgrade
    from tldw_chatbook.Utils.boot_worker_policy import StaggeredBootWorkerGate

    app = _ready_openai_app(monkeypatch, "never sent")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        stuck = StaggeredBootWorkerGate(("full_agent_tools_upgrade",), 1)
        stuck.admit()  # the check is running and does not land
        monkeypatch.setattr(console.app_instance, "_boot_worker_gate", stuck)
        monkeypatch.setattr(upgrade, "SEND_HOLD_SECONDS", 0.3, raising=False)
        notices: list[tuple[str, str]] = []
        console.app_instance.notify = lambda message, **kwargs: notices.append(
            (str(message), kwargs.get("severity", ""))
        )
        composer.load_draft("held draft")
        stash = composer.capture_draft_for_send()

        assert await console._dispatch_console_draft_send(stash.text, stash=stash) is False
        assert notices == [
            (
                "Agent tools are still being set up. Your draft was kept; "
                "send again in a moment.",
                "warning",
            )
        ]
        assert composer.draft_text() == "held draft"
        assert not console._console_runtime().has_custodied_turns()


class _SideQuestionGateway(ConsoleProviderGateway):
    def __init__(self):
        super().__init__()
        self.primary_started = asyncio.Event()
        self.finish_primary = asyncio.Event()
        self.calls = []

    async def resolve_for_send(self, selection):
        resolution = ConsoleProviderResolution(
            provider=selection.provider,
            base_url=selection.base_url or "http://127.0.0.1:9099",
            model=selection.explicit_model
            or selection.configured_model
            or "local-model",
            execution_key="llama_cpp",
            readiness_key="llama_cpp",
            ready=True,
        )
        return replace(
            resolution, resolved_destination=resolve_console_destination(resolution)
        )

    async def stream_chat(self, resolution, messages, **kwargs):
        if before_dispatch := kwargs.get("before_provider_dispatch"):
            await before_dispatch()
        self.calls.append(getattr(messages, "messages", messages))
        if len(self.calls) == 1:
            yield "The local option costs less."
            self.primary_started.set()
            await self.finish_primary.wait()
            yield " It also works offline."
        else:
            yield "The local option avoids a subscription."


@pytest.fixture
def notes_profile(tmp_path):
    profile = _NotesProfile(tmp_path)
    try:
        yield profile
    finally:
        profile.interop.close_all_user_connections()
        profile.db.close()


@pytest.mark.asyncio
async def test_side_question_during_main_reply_can_save_note_and_extend_existing_draft(
    notes_profile,
):
    gateway = _SideQuestionGateway()
    app = _build_console_send_test_app()
    _configure_native_ready_console(app)
    app.notes_scope_service = notes_profile.scope_service
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)
    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one(ConsoleComposerBar)
        composer.load_draft("Compare subscription and local options")
        console.query_one("#console-send-message", Button).press()
        try:
            # Cold profile setup and the real SQLite commit precede the first delta.
            await asyncio.wait_for(gateway.primary_started.wait(), timeout=90)
            await _wait_for_text(
                console, pilot, "The local option costs less.", tries=80
            )
            composer.load_draft("An existing follow-up")
            await pilot.click("#console-composer-menu")
            await _wait_for_selector(
                host.screen, pilot, "#console-command-drawer-row-side-question"
            )
            host.screen.query_one(
                "#console-command-drawer-row-side-question"
            ).scroll_visible(animate=False)
            await pilot.pause()
            await pilot.click("#console-command-drawer-row-side-question")
            await pilot.pause()
            side = host.screen
            side.query_one(
                "#console-side-chat-prompt", TextArea
            ).text = "Why did you favor it?"
            await pilot.click("#console-side-chat-send")
            await until(lambda: len(gateway.calls) == 2)
            sent = str(gateway.calls[1])
            assert "Compare subscription and local options" in sent
            assert "The local option costs less." in sent
            assert "Why did you favor it?" in sent
            assert "An existing follow-up" not in sent
            keep = side.query_one("#console-side-chat-add-to-draft", Button)
            await until(lambda: keep.visible and keep.display and not keep.disabled)
            await pilot.click("#console-side-chat-create-note")
            await until(
                lambda: any(
                    "The local option avoids a subscription." in body
                    for _, body in notes_profile.rows()
                )
            )
            saved = [
                body
                for _, body in notes_profile.rows()
                if "avoids a subscription." in body
            ]
            assert len(saved) == 1
            body, provenance = saved[0].rsplit("\n\n— ", 1)
            assert body == "The local option avoids a subscription."
            assert provenance.startswith("Side question answer, ")
            assert host.screen is side
            assert composer.draft_text() == "An existing follow-up"
            await until(lambda: not keep.disabled)
            await pilot.click("#console-side-chat-add-to-draft")
            await until(lambda: "avoids a subscription" in composer.draft_text())
            assert composer.draft_text().startswith("An existing follow-up")
            store = console._ensure_console_chat_store()
            gateway.finish_primary.set()
            await until(
                lambda: any(
                    "It also works offline." in row.content
                    for row in store.iter_read_only_messages_newest_first(
                        store.active_session_id
                    )
                )
            )
            assert host.screen is side
            await pilot.press("escape")
            await _wait_for_text(console, pilot, "It also works offline.", tries=80)
            history = store.messages_for_session(store.active_session_id)
            assert all(
                "avoids a subscription" not in message.content for message in history
            )
            assert len(gateway.calls) == 2
        finally:
            gateway.finish_primary.set()
