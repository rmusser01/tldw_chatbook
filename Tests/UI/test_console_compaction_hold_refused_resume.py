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
import threading

import pytest
from textual.widgets import Button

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
from tldw_chatbook.Chat.console_turn_preparation import (
    ConsolePreparationPauseKind,
    ContextCompactionHold,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

FOLLOW_UP = "Typed meanwhile"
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


@contextlib.asynccontextmanager
async def _held_case(monkeypatch, name: str, follow_up: bool):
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
        _send(case, "enter")
        kind = ConsolePreparationPauseKind.CONTEXT_COMPACTION
        assert await _until(lambda: _paused_for(case, kind), 20)
        assert await _until(lambda: _turn_ended(case), 15)
        # The send took the image; its card, not the shelf, offers the turn.
        assert store.pending_attachments(session_id) == []
        assert case.runtime.recoveries_for_session(session_id) == ()
        (kept,) = case.runtime._turn_recoveries.values()
        assert (kept.draft, kept.attachments) == (case.draft, (image,))
        if follow_up:
            case.composer.load_draft(FOLLOW_UP)
            assert await _until(
                lambda: store.session_draft(session_id) == FOLLOW_UP, 5
            )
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
async def test_cancel_on_the_hold_card_gives_back_the_message_and_its_image(
    monkeypatch, follow_up
):
    """Back in the composer, or on the shelf when a follow-up is there."""
    async with _held_case(monkeypatch, f"hold-cancel-{follow_up}", follow_up) as (
        case,
        image,
    ):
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


async def test_cancel_names_the_shelf_when_the_same_text_was_typed_again(
    monkeypatch,
):
    """That text is a newer draft: the message and its image are on the shelf."""
    async with _held_case(monkeypatch, "hold-retyped", False) as (case, image):
        store, session_id = case.store, case.session.id
        for text in ("", case.draft):
            case.composer.load_draft(text)
            assert await _until(lambda: store.session_draft(session_id) == text, 5)
        await _press(case, "cancel")
        await _assert_on_the_shelf(case, image, case.draft)
        said = case.controller.run_state_for(session_id).visible_copy
        assert said == "Held message not sent."


@follow_ups
async def test_cancel_does_not_offer_a_held_question_the_chat_already_stores(
    monkeypatch, follow_up
):
    """Continue answered it, and saving the temporary chat stored it."""
    async with _held_case(monkeypatch, f"hold-stored-{follow_up}", follow_up) as (
        case,
        _image,
    ):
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
        # Left in the composer, the next Enter would send it a second time.
        composer_text = FOLLOW_UP if follow_up else ""
        assert await _until(lambda: case.composer.draft_text() == composer_text, 5)
        assert store.session_draft(session_id) == composer_text
        said = case.controller.run_state_for(session_id).visible_copy
        assert "not sent" not in said and "already in this chat" in said


@follow_ups
async def test_a_refused_retry_back_on_the_hold_card_keeps_the_composer(
    monkeypatch, follow_up
):
    """The Retry took the text out of the composer; the refusal puts it back."""
    async with _held_case(monkeypatch, f"hold-retry-back-{follow_up}", follow_up) as (
        case,
        image,
    ):
        store, session_id = case.store, case.session.id
        _entered, release = _hold_then_fail_commit(
            monkeypatch, store, "inside its reservation"
        )
        release.set()
        await _press(case, "send-uncompacted")
        kind = ConsolePreparationPauseKind.PERSISTENCE
        assert await _until(lambda: _paused_for(case, kind), 20)
        refused = []
        with monkeypatch.context() as patch:
            patch.setattr(
                store, "capture_quiescent", lambda _id: refused.append(True) or True
            )
            await _press(case, "retry")
            kind = ConsolePreparationPauseKind.CONTEXT_COMPACTION
            assert await _until(lambda: refused and _paused_for(case, kind), 20)
        composer_text = FOLLOW_UP if follow_up else case.draft
        assert await _until(lambda: case.composer.draft_text() == composer_text, 10)
        assert store.session_draft(session_id) == composer_text
        assert case.runtime.recoveries_for_session(session_id) == ()
        await _press(case, "cancel")
        if follow_up:
            await _assert_on_the_shelf(case, image, FOLLOW_UP)
            return
        assert await _until(
            lambda: store.pending_attachments(session_id) == [image], 10
        )
        assert case.composer.draft_text() == case.draft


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
