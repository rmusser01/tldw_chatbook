"""TASK-67411: a send held for compaction loses nothing.

The hold's card owned the send, and no unsent turn was kept beside it. Once
the card's Send without compacting (or the Retry after a failed save) was
refused, the question was deleted together with its image, and its text too
when a follow-up had been typed meanwhile. Cancel lost the image as well.

Stock received-intent path: real ChatScreen, runtime, controller, store and a
file-backed database. Only the token count and the provider call are doubles.
"""

from __future__ import annotations

import contextlib
import functools
import threading

import pytest
from textual.widgets import Button

from Tests.Chat.console_controller_factory import bound_app
from Tests.UI.test_console_received_intent_feedback import (
    _received_console_case,
    _send,
    _until,
)
from Tests.UI.test_console_send_admission_off_pump import _allow_second_turns
from Tests.UI.test_console_stop_during_failed_commit import (
    _hold_then_fail_commit,
    _png,
    _turn_ended,
)
from tldw_chatbook import config as config_module
from tldw_chatbook import emergency_stop
from tldw_chatbook.Chat import Chat_Functions
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Chat.console_remote_commands import (
    REVISION_FIELDS,
    ConsoleRemoteCommands,
)
from tldw_chatbook.Chat.console_remote_models import ConsoleHostIdentity, ConsoleTarget
from tldw_chatbook.Chat.console_turn_preparation import (
    ConsolePreparationPauseKind,
    ContextCompactionHold,
)
from tldw_chatbook.Web_Server.served_console_app import (
    _load_console_configuration_metadata,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

FOLLOW_UP = "Typed meanwhile"
TYPED = "Typed before speaking"
SPOKEN = "A spoken question"
follow_ups = pytest.mark.parametrize(
    "follow_up", [False, True], ids=["alone", "follow-up"]
)


def _paused_for(case, kind: ConsolePreparationPauseKind) -> bool:
    paused = case.store.preparation_for_session(case.session.id)
    return paused is not None and paused.pause_kind is kind


async def _press(case, name: str) -> None:
    button = case.console.query_one(f"#console-trace-{name}", Button)
    assert await _until(lambda: button.display and not button.disabled, 10)
    button.press()


async def _type(case, text: str) -> None:
    case.composer.load_draft(text)
    assert await _until(lambda: case.store.session_draft(case.session.id) == text, 5)


async def _send_from_phone(case, typed: str = TYPED) -> None:
    """Send from a paired phone while the composer holds ``typed``."""
    await _type(case, typed)
    session, case.draft = case.session, "Sent from the phone"
    host = ConsoleHostIdentity(server_epoch="epoch", console_id="console")
    await ConsoleRemoteCommands(
        case.runtime,
        host,
        configuration_metadata_loader=_load_console_configuration_metadata,
    ).send(
        ConsoleTarget(
            **host.model_dump(),
            session_id=session.id,
            incarnation_id=session.incarnation_id,
        ),
        case.draft,
        "phone-send",
        expected_revisions={key: getattr(session, key) for key in REVISION_FIELDS},
    )


async def _speak(case, typed: str = TYPED) -> None:
    """Hand a spoken turn to the runtime while the composer holds ``typed``."""
    await _type(case, typed)
    session_id = case.session.id
    # Direct worker capture requires the real lazy sources to be ready.
    await bound_app(case.controller).ensure_local_skill_trust_service()
    _, context = await case.controller._capture_and_resolve_turn_execution_context(
        session_id,
        await case.controller.capture_turn_configuration_snapshot(
            session_id,
            context_provider=case.console._session._build_console_turn_execution_context,
        ),
    )
    case.draft = SPOKEN  # what this send carries
    case.controller.submit_accepted_voice_turn(SPOKEN, context)


async def _send_feedback(case, typed: str = TYPED) -> None:
    """Send selection feedback, written in its own box, over ``typed``."""
    await _type(case, typed)
    case.draft = "Feedback on the reply"
    await case.console._review_selection._dispatch_prompt(case.draft)


@contextlib.asynccontextmanager
async def _held_case(monkeypatch, name: str, follow_up: bool, *, send=None):
    """Hold a send with an image; yield ``(case, image)`` with its card shown."""
    async with _received_console_case(monkeypatch, name, durable=True) as case:
        assert config_module.save_setting_to_cli_config(
            "console", "exchange_capture", False
        )
        _allow_second_turns(case.host)
        case.probe.release.set()
        store, session_id = case.store, case.session.id

        async def over_the_trigger(**_kwargs):
            return ContextCompactionHold(session_id, 900, 800, 1000, False), None

        monkeypatch.setattr(
            case.controller, "_assess_context_compaction", over_the_trigger
        )
        image = PendingAttachment(
            "/held.png",
            "held.png",
            "image",
            "attachment",
            data=_png(),
            mime_type="image/png",
        )
        assert store.add_pending_attachment(session_id, image)
        if send is not None:
            await send(case)
        else:
            _send(case, "enter")
        kind = ConsolePreparationPauseKind.CONTEXT_COMPACTION
        assert await _until(lambda: _paused_for(case, kind), 20)
        assert await _until(lambda: _turn_ended(case), 15)
        if send is not None:  # admitted without the composer's own repaint
            await case.console._sync_native_console_chat_ui()
        # The send took the image; its card, not the shelf, offers the turn.
        assert store.pending_attachments(session_id) == []
        assert case.runtime.recoveries_for_session(session_id) == ()
        (kept,) = case.runtime._turn_recoveries.values()
        assert (kept.draft, kept.attachments) == (case.draft, (image,))
        if follow_up:
            case.composer.load_draft(FOLLOW_UP)
            assert await _until(lambda: store.session_draft(session_id) == FOLLOW_UP, 5)
        yield case, image


async def _assert_on_the_shelf(case, image, composer_text: str) -> None:
    store, session_id = case.store, case.session.id
    assert await _until(
        lambda: bool(case.runtime.recoveries_for_session(session_id)), 15
    ), case.controller.run_state_for(session_id)
    (entry,) = case.runtime.recoveries_for_session(session_id)
    assert (entry.draft, entry.attachments) == (case.draft, (image,))
    assert store.preparation_for_session(session_id) is None
    assert await _until(lambda: case.composer.draft_text() == composer_text, 5)
    assert store.session_draft(session_id) == composer_text
    assert case.provider_calls == []


@follow_ups
@pytest.mark.parametrize("route", ["first-press", "retry"])
async def test_a_held_send_refused_on_its_way_out_is_on_the_shelf(
    monkeypatch, route, follow_up
):
    """The emergency stop refuses the resumed send, or the Retry of its save."""
    async with _held_case(monkeypatch, f"hold-{route}-{follow_up}", follow_up) as (
        case,
        image,
    ):
        button = "send-uncompacted"
        if route == "retry":
            _entered, release = _hold_then_fail_commit(
                monkeypatch, case.store, "inside its reservation"
            )
            release.set()
            await _press(case, button)
            kind = ConsolePreparationPauseKind.PERSISTENCE
            assert await _until(lambda: _paused_for(case, kind), 20)
            button = "retry"
            # Paused again: its card still covers it.
            assert case.runtime.recoveries_for_session(case.session.id) == ()
        path = emergency_stop.resolved_emergency_stop_path()
        emergency_stop.set_emergency_stop(path)
        try:
            await _press(case, button)
            await _assert_on_the_shelf(
                case, image, FOLLOW_UP if follow_up else case.draft
            )
        finally:
            emergency_stop.clear_emergency_stop(path)
        if not follow_up:
            (entry,) = case.runtime.recoveries_for_session(case.session.id)
            case.runtime.restore_turn_recovery(entry.turn_id)
            assert case.store.pending_attachments(case.session.id) == [image]


@follow_ups
@pytest.mark.parametrize(
    "send",
    [None, functools.partial(_send_feedback, typed="")],
    ids=["composer", "feedback-empty-composer"],
)
async def test_cancel_on_the_hold_card_gives_back_the_message_and_its_image(
    monkeypatch, send, follow_up
):
    """Back in the composer, or on the shelf when a follow-up is there.

    TASK-67538: so is review feedback sent while the composer was empty.
    """
    async with _held_case(
        monkeypatch, f"hold-cancel-{bool(send)}-{follow_up}", follow_up, send=send
    ) as (case, image):
        store, session_id = case.store, case.session.id
        await _press(case, "cancel")
        if follow_up:
            await _assert_on_the_shelf(case, image, FOLLOW_UP)
            said = case.controller.run_state_for(session_id).visible_copy
            assert "composer" not in said
            return
        assert await _until(
            lambda: store.pending_attachments(session_id) == [image], 10
        )
        assert case.composer.draft_text() == case.draft
        assert case.runtime._turn_recoveries == {}


async def test_cancel_does_not_offer_a_held_question_the_chat_already_stores(
    monkeypatch,
):
    """Continue answered it, and saving the temporary chat stored it."""
    async with _held_case(monkeypatch, "hold-stored", True) as (case, _image):
        store, session_id = case.store, case.session.id
        held = store.preparation_for_session(session_id)
        question = store._message_or_raise(held.transient_user_message_id)
        question.persisted_message_id = "stored"
        await _press(case, "cancel")
        assert await _until(
            lambda: store.preparation_for_session(session_id) is None, 10
        )
        assert await _until(lambda: case.runtime._turn_recoveries == {}, 10)
        assert case.runtime.recoveries_for_session(session_id) == ()
        assert case.composer.draft_text() == FOLLOW_UP


@follow_ups
async def test_a_refused_held_send_back_on_its_card_keeps_its_image_for_cancel(
    monkeypatch, follow_up
):
    """A send refused before it starts returns to the card, not to the shelf."""
    async with _held_case(monkeypatch, f"hold-back-{follow_up}", follow_up) as (
        case,
        image,
    ):
        store, session_id = case.store, case.session.id
        refused = []

        def capture_busy(_session_id):
            refused.append(True)
            return True

        with monkeypatch.context() as patch:
            patch.setattr(store, "capture_quiescent", capture_busy)
            await _press(case, "send-uncompacted")
            assert await _until(lambda: refused and _turn_ended(case), 15)
            kind = ConsolePreparationPauseKind.CONTEXT_COMPACTION
            assert await _until(lambda: _paused_for(case, kind), 15)
        assert case.runtime.recoveries_for_session(session_id) == ()
        await _press(case, "cancel")
        if follow_up:
            await _assert_on_the_shelf(case, image, FOLLOW_UP)
            return
        assert await _until(
            lambda: store.pending_attachments(session_id) == [image], 10
        )
        assert case.composer.draft_text() == case.draft
        assert case.provider_calls == []


@follow_ups
async def test_a_held_send_that_goes_out_leaves_nothing_on_the_shelf(
    monkeypatch, follow_up
):
    async with _held_case(monkeypatch, f"hold-sent-{follow_up}", follow_up) as (
        case,
        _image,
    ):
        await _press(case, "send-uncompacted")
        assert await _until(lambda: len(case.provider_calls) == 1, 20)
        assert await _until(lambda: case.runtime._turn_recoveries == {}, 20)
        composer_text = FOLLOW_UP if follow_up else ""
        assert await _until(lambda: case.composer.draft_text() == composer_text, 5)


async def test_an_answered_held_send_is_not_offered_when_its_card_is_cut_off(
    monkeypatch,
):
    """Opening the Console terminal ends the card's worker, even mid-reply."""
    async with _held_case(monkeypatch, "hold-cut-off", False) as (case, _image):
        reply = Chat_Functions.chat_api_call
        asked, go_on = threading.Event(), threading.Event()

        def slow_reply(**kwargs):
            asked.set()
            assert go_on.wait(30)
            return reply(**kwargs)

        monkeypatch.setattr(Chat_Functions, "chat_api_call", slow_reply)
        store, session_id = case.store, case.session.id
        try:
            await _press(case, "send-uncompacted")
            assert await _until(asked.is_set, 20)
            (worker,) = [
                worker
                for worker in case.host.workers
                if worker.group.startswith("trace-call-recovery-")
                and not worker.is_finished
            ]
            worker.cancel()
            assert await _until(lambda: worker.is_finished, 15)
        finally:
            go_on.set()
        assert await _until(
            lambda: store.preparation_for_session(session_id) is None, 15
        )
        sent = [
            row
            for row in store.messages_for_session(session_id)
            if row.content == case.draft
        ]
        assert len(sent) == 1 and sent[0].persisted_message_id
        assert case.runtime.recoveries_for_session(session_id) == ()
        assert case.runtime._turn_recoveries == {}


async def test_a_held_send_that_fails_after_its_save_is_not_offered_again(
    monkeypatch,
):
    """It reports a refusal, but the message is in the chat: no second send."""
    async with _held_case(monkeypatch, "hold-fails-saved", False) as (case, _image):
        failed = []

        def fail(*_args, **_kwargs):
            failed.append(True)
            raise RuntimeError("usage write failed")

        mixins = type(case.controller.prompt_mixin_service())
        monkeypatch.setattr(mixins, "publish_accepted_usage", fail)
        await _press(case, "send-uncompacted")
        assert await _until(lambda: failed, 20)
        assert await _until(lambda: case.runtime._turn_recoveries == {}, 10), (
            case.runtime.recoveries_for_session(case.session.id)
        )


async def test_cancel_pressed_just_before_a_tab_switch_loses_nothing(monkeypatch):
    """The press reaches the screen when another chat is already in front."""
    async with _held_case(monkeypatch, "hold-tab-switch", False) as (case, image):
        store, session_id = case.store, case.session.id
        held = store.preparation_for_session(session_id).preparation_id
        store.create_session(workspace_id=case.session.workspace_id)
        assert store.active_session_id != session_id

        await case.console._session._dispatch_console_trace_recovery("cancel", held)

        assert store.preparation_for_session(session_id) is None
        assert store.session_draft(session_id) == case.draft
        assert store.pending_attachments(session_id) == [image]
        assert case.runtime._turn_recoveries == {}


@pytest.mark.parametrize("composer_text", [TYPED, FOLLOW_UP], ids=["before", "after"])
@pytest.mark.parametrize("button", ["send-uncompacted", "cancel"])
@pytest.mark.parametrize("send", [_speak, _send_feedback], ids=["voice", "feedback"])
async def test_a_held_send_from_elsewhere_never_replaces_typed_text(
    monkeypatch, send, button, composer_text
):
    """TASK-67512, TASK-67538: speech and review feedback own no typed draft.

    The refused send wrote its own text over what the user had typed, before
    or after sending. The shelf offers it instead, once.
    """
    async with _held_case(
        monkeypatch, f"hold-{send.__name__}-{button}-{composer_text}", False, send=send
    ) as (case, image):
        if composer_text != TYPED:  # retyping moves the revision, hiding the loss
            await _type(case, composer_text)
        path = emergency_stop.resolved_emergency_stop_path()
        emergency_stop.set_emergency_stop(path)
        try:
            await _press(case, button)
            await _assert_on_the_shelf(case, image, composer_text)
        finally:
            emergency_stop.clear_emergency_stop(path)


@pytest.mark.parametrize(
    ("send", "typed", "left"),
    [
        (_speak, TYPED, TYPED),
        (_send_from_phone, TYPED, TYPED),
        (_speak, "", SPOKEN),
    ],
    ids=["voice", "phone", "voice-empty-composer"],
)
async def test_a_send_from_elsewhere_refused_at_once_keeps_typed_text(
    monkeypatch, send, typed, left
):
    """TASK-67512: no hold needed; the stop was already on."""
    async with _received_console_case(
        monkeypatch, f"stopped-{send.__name__}-{typed}", durable=True
    ) as case:
        case.probe.release.set()
        path = emergency_stop.resolved_emergency_stop_path()
        emergency_stop.set_emergency_stop(path)
        try:
            await send(case, typed)
            session_id = case.session.id
            assert await _until(
                lambda: bool(case.runtime.recoveries_for_session(session_id)), 15
            ), case.controller.run_state_for(session_id)
            (entry,) = case.runtime.recoveries_for_session(session_id)
            assert entry.draft == case.draft
            await case.console._sync_native_console_chat_ui()
            assert case.store.session_draft(session_id) == left
            assert case.composer.draft_text() == left
        finally:
            emergency_stop.clear_emergency_stop(path)


@pytest.mark.parametrize(
    ("send", "left"),
    [
        (_speak, TYPED),
        (_speak, ""),
        (_send_from_phone, TYPED),
        (_send_feedback, TYPED),
        (_send_feedback, ""),
    ],
    ids=["voice", "voice-emptied", "phone", "feedback", "feedback-emptied"],
)
async def test_stop_during_a_failed_save_never_replaces_typed_text(
    monkeypatch, send, left
):
    """TASK-67512, -67538: beside typed text on the shelf; else in the composer."""
    async with _received_console_case(
        monkeypatch, f"stop-save-{send.__name__}-{left}", durable=True
    ) as case:
        assert config_module.save_setting_to_cli_config(
            "console", "exchange_capture", False
        )
        case.probe.release.set()
        store, session_id = case.store, case.session.id
        entered, release = _hold_then_fail_commit(
            monkeypatch, store, "inside its reservation"
        )
        try:
            await send(case)
            assert await _until(entered.is_set, 20)
            if left != TYPED:  # retyping moves the revision, hiding the loss
                await _type(case, left)
            await case.console.action_stop_console_run()
        finally:
            release.set()
        assert await _until(lambda: _turn_ended(case), 15)
        await case.console._sync_native_console_chat_ui()
        assert store.preparation_for_session(session_id) is None
        kept = left or case.draft
        assert await _until(lambda: case.composer.draft_text() == kept, 5)
        assert store.session_draft(session_id) == kept
        shelf = [
            entry.draft for entry in case.runtime.recoveries_for_session(session_id)
        ]
        assert shelf == ([case.draft] if left else [])
        assert case.provider_calls == []
