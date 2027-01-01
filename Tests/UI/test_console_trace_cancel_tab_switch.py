"""TASK-68143: Cancel on a trace card never loses the message.

A trace pause comes after the send was saved, so the composer is already empty
and no unsent turn is kept. When the chat tab changed right after the press,
the cancelled message went nowhere. The same happened when a follow-up had been
typed in the composer (TASK-33621.73).

Stock received-intent path: real ChatScreen, runtime, controller, store and a
file-backed database. Only the failing trace step is a double.
"""

from __future__ import annotations

import asyncio
import contextlib

import pytest

from Tests.UI.test_console_blocked_send_recovery import _block_provenance_admission
from Tests.UI.test_console_compaction_hold_refused_resume import _paused_for
from Tests.UI.test_console_received_intent_feedback import (
    _received_console_case,
    _send,
    _until,
)
from Tests.UI.test_console_send_admission_off_pump import _allow_second_turns
from Tests.UI.test_console_stop_during_failed_commit import _png, _turn_ended
from tldw_chatbook import config as config_module
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Chat.console_turn_preparation import ConsolePreparationPauseKind

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

FOLLOW_UP = "Typed meanwhile"
OTHER_DRAFT = "The other chat's own draft"
KINDS = {
    "call": ConsolePreparationPauseKind.TRACE_CALL,
    "provenance": ConsolePreparationPauseKind.TRACE_PROVENANCE,
}
both_cards = pytest.mark.parametrize("card", list(KINDS))
follow_ups = pytest.mark.parametrize(
    "follow_up", [False, True], ids=["alone", "follow-up"]
)


def _image(name: str) -> PendingAttachment:
    return PendingAttachment(
        f"/{name}", name, "image", "attachment", data=_png(), mime_type="image/png"
    )


@contextlib.asynccontextmanager
async def _blocked_case(
    monkeypatch, name: str, card: str, follow_up: bool, images=(), text=True
):
    """Stop a saved send on its trace card; yield ``(case, preparation_id)``."""
    async with _received_console_case(monkeypatch, name, durable=True) as case:
        assert config_module.save_setting_to_cli_config(
            "console", "exchange_capture", True
        )
        _allow_second_turns(case.host)
        case.probe.release.set()
        store, session_id = case.store, case.session.id
        if card == "provenance":
            admission = _block_provenance_admission(monkeypatch)
        else:
            monkeypatch.setattr(
                case.controller, "_build_durable_trace_request", lambda **_kwargs: None
            )
        for image in images:
            assert store.add_pending_attachment(session_id, image)
        if not text:
            case.draft = ""
            case.composer.load_draft("")
            assert await _until(lambda: store.session_draft(session_id) == "", 5)
        _send(case, "enter")
        assert await _until(lambda: _paused_for(case, KINDS[card]), 20)
        assert await _until(lambda: _turn_ended(case), 15)
        # Saved already: the composer is empty and nothing else keeps the text.
        assert await _until(lambda: case.composer.draft_text() == "", 5)
        assert store.session_draft(session_id) == ""
        assert case.runtime._turn_recoveries == {}
        assert store.pending_attachments(session_id) == []
        if card == "provenance":
            admission.blocked = False
        if follow_up:
            case.composer.load_draft(FOLLOW_UP)
            assert await _until(lambda: store.session_draft(session_id) == FOLLOW_UP, 5)
        yield case, store.preparation_for_session(session_id).preparation_id


def _assert_offered_once(case, images=()) -> None:
    (entry,) = case.runtime.recoveries_for_session(case.session.id)
    assert (entry.draft, entry.session_id) == (case.draft, case.session.id)
    assert entry.attachments == tuple(images)


@follow_ups
@both_cards
@pytest.mark.parametrize("moment", ["composer-moved", "composer-still-here"])
async def test_cancel_pressed_just_before_a_tab_switch_loses_nothing(
    monkeypatch, card, follow_up, moment
):
    """The press reaches the screen when another chat is already in front."""
    name = f"trace-{card}-{moment}-{follow_up}"
    async with _blocked_case(monkeypatch, name, card, follow_up) as (case, held):
        store, session_id = case.store, case.session.id
        session = case.console._session
        other = store.create_session(workspace_id=case.session.workspace_id)
        store.set_session_draft(other.id, OTHER_DRAFT)
        if moment == "composer-moved":
            session._bind_composer_to_active_session()
            assert case.composer.draft_text() == OTHER_DRAFT

        await session._dispatch_console_trace_recovery("cancel", held)
        session._sync_console_session_draft()

        assert store.preparation_for_session(session_id) is None
        assert not [
            row
            for row in store.messages_for_session(session_id)
            if row.content == case.draft
        ]
        if follow_up:
            assert store.session_draft(session_id) == FOLLOW_UP
            _assert_offered_once(case)
        else:
            assert store.session_draft(session_id) == case.draft
            assert case.runtime.recoveries_for_session(session_id) == ()
        # Never the other chat's.
        assert store.active_session_id == other.id
        assert store.session_draft(other.id) == OTHER_DRAFT
        assert case.composer.draft_text() == OTHER_DRAFT
        assert case.runtime.recoveries_for_session(other.id) == ()
        assert case.provider_calls == []


@follow_ups
@both_cards
async def test_cancel_on_the_shown_chat_keeps_the_message_and_a_follow_up(
    monkeypatch, card, follow_up
):
    name = f"trace-{card}-shown-{follow_up}"
    async with _blocked_case(monkeypatch, name, card, follow_up) as (case, held):
        store, session_id = case.store, case.session.id
        await case.console._session._dispatch_console_trace_recovery("cancel", held)
        assert store.preparation_for_session(session_id) is None
        expected = FOLLOW_UP if follow_up else case.draft
        assert case.composer.draft_text() == expected
        assert await _until(lambda: store.session_draft(session_id) == expected, 5)
        if not follow_up:
            assert case.runtime.recoveries_for_session(session_id) == ()
            return
        _assert_offered_once(case)
        # Restore hands it back once the composer is free, and only once.
        (entry,) = case.runtime.recoveries_for_session(session_id)
        store.set_session_draft(session_id, "")
        case.runtime.restore_turn_recovery(entry.turn_id)
        assert store.session_draft(session_id) == case.draft
        assert case.runtime._turn_recoveries == {}


@follow_ups
async def test_a_cancel_whose_repaint_is_cut_off_loses_nothing(monkeypatch, follow_up):
    """Opening the Console terminal ends the card's worker during its repaint."""
    name = f"trace-cut-off-{follow_up}"
    async with _blocked_case(monkeypatch, name, "call", follow_up) as (case, held):
        store, session_id = case.store, case.session.id
        session = case.console._session
        repainting = asyncio.Event()

        async def endless_repaint():
            repainting.set()
            await asyncio.Event().wait()

        with monkeypatch.context() as patched:
            patched.setattr(
                session, "_read_trace_recovery_finished", lambda: endless_repaint
            )
            action = asyncio.ensure_future(
                session._dispatch_console_trace_recovery("cancel", held)
            )
            await asyncio.wait_for(repainting.wait(), 10)
            # There already: a key pressed now must not start from an empty box.
            assert case.composer.draft_text() == (
                FOLLOW_UP if follow_up else case.draft
            )
            action.cancel()
            with pytest.raises(asyncio.CancelledError):
                await action
        assert store.preparation_for_session(session_id) is None
        expected = FOLLOW_UP if follow_up else case.draft
        assert store.session_draft(session_id) == case.composer.draft_text() == expected
        if follow_up:
            _assert_offered_once(case)


@follow_ups
async def test_a_composer_emptied_during_the_repaint_stays_empty(
    monkeypatch, follow_up
):
    """Cleared, or sent on: the message must not come back a second time."""
    name = f"trace-emptied-{follow_up}"
    async with _blocked_case(monkeypatch, name, "call", follow_up) as (case, held):
        store, session_id = case.store, case.session.id
        session = case.console._session
        emptied = []

        async def repaint():
            if not emptied:
                emptied.append(case.composer.draft_text())
                case.composer.load_draft("")

        with monkeypatch.context() as patched:
            patched.setattr(session, "_read_trace_recovery_finished", lambda: repaint)
            await session._dispatch_console_trace_recovery("cancel", held)
        assert emptied == [FOLLOW_UP if follow_up else case.draft]
        assert case.composer.draft_text() == store.session_draft(session_id) == ""
        if follow_up:
            _assert_offered_once(case)
        else:
            assert case.runtime._turn_recoveries == {}


async def test_a_refused_cancel_keeps_the_text_on_its_card_only(monkeypatch):
    """The chat database cannot be written: the send stays paused as it was."""
    async with _blocked_case(monkeypatch, "trace-refused", "call", True) as (
        case,
        held,
    ):
        store, session_id = case.store, case.session.id
        dispatch = case.console._session._dispatch_console_trace_recovery
        with monkeypatch.context() as patched:
            patched.setattr(store, "settle_dispatch_recovery", lambda *_a, **_k: False)
            await dispatch("cancel", held)
        assert _paused_for(case, KINDS["call"])
        assert store.session_draft(session_id) == FOLLOW_UP
        assert case.runtime._turn_recoveries == {}
        await dispatch("cancel", held)
        assert store.preparation_for_session(session_id) is None
        _assert_offered_once(case)


@follow_ups
@both_cards
@pytest.mark.parametrize("text", [True, False], ids=["text", "image-only"])
async def test_cancel_gives_the_images_back_with_the_text(
    monkeypatch, card, follow_up, text
):
    """TASK-79127: the question row Cancel deletes was their last copy too."""
    images = (_image("one.png"), _image("two.png"))
    name = f"trace-{card}-images-{follow_up}-{text}"
    async with _blocked_case(
        monkeypatch, name, card, follow_up, images=images, text=text
    ) as (case, held):
        store, session_id = case.store, case.session.id
        await case.console._session._dispatch_console_trace_recovery("cancel", held)

        assert store.preparation_for_session(session_id) is None
        if not follow_up:
            assert case.composer.draft_text() == case.draft
            assert store.pending_attachments(session_id) == list(images)
            assert case.runtime._turn_recoveries == {}
            return
        # They belong to the cancelled message, not to the follow-up.
        assert case.composer.draft_text() == FOLLOW_UP
        assert store.pending_attachments(session_id) == []
        _assert_offered_once(case, images)
        (entry,) = case.runtime.recoveries_for_session(session_id)
        store.set_session_draft(session_id, "")
        case.runtime.restore_turn_recovery(entry.turn_id)
        assert store.session_draft(session_id) == case.draft
        assert store.pending_attachments(session_id) == list(images)
        assert case.runtime._turn_recoveries == {}


@follow_ups
async def test_images_of_a_cancelled_send_never_go_to_another_tab(
    monkeypatch, follow_up
):
    image, others = _image("held.png"), _image("other.png")
    name = f"trace-images-tab-{follow_up}"
    async with _blocked_case(monkeypatch, name, "call", follow_up, images=(image,)) as (
        case,
        held,
    ):
        store, session_id = case.store, case.session.id
        other = store.create_session(workspace_id=case.session.workspace_id)
        assert store.add_pending_attachment(other.id, others)
        await case.console._session._dispatch_console_trace_recovery("cancel", held)

        assert store.active_session_id == other.id
        assert store.pending_attachments(other.id) == [others]
        assert case.runtime.recoveries_for_session(other.id) == ()
        if follow_up:
            assert store.pending_attachments(session_id) == []
            _assert_offered_once(case, (image,))
        else:
            assert store.pending_attachments(session_id) == [image]


async def test_an_image_staged_after_the_press_is_kept_beside_the_returned_one(
    monkeypatch,
):
    image, newer = _image("held.png"), _image("newer.png")
    async with _blocked_case(
        monkeypatch, "trace-images-newer", "call", False, images=(image,)
    ) as (case, held):
        store, session_id = case.store, case.session.id
        assert store.add_pending_attachment(session_id, newer)
        await case.console._session._dispatch_console_trace_recovery("cancel", held)
        assert store.pending_attachments(session_id) == [image, newer]


async def test_a_refused_cancel_gives_no_image_back(monkeypatch):
    """Still paused: its card can send them, so they are offered nowhere else."""
    image = _image("held.png")
    async with _blocked_case(
        monkeypatch, "trace-images-refused", "call", False, images=(image,)
    ) as (case, held):
        store, session_id = case.store, case.session.id
        dispatch = case.console._session._dispatch_console_trace_recovery
        with monkeypatch.context() as patched:
            patched.setattr(store, "settle_dispatch_recovery", lambda *_a, **_k: False)
            await dispatch("cancel", held)
        assert _paused_for(case, KINDS["call"])
        assert store.pending_attachments(session_id) == []
        assert case.runtime._turn_recoveries == {}
        await dispatch("cancel", held)
        assert store.pending_attachments(session_id) == [image]


@both_cards
async def test_images_survive_a_retry_that_stops_on_the_card_again(monkeypatch, card):
    """Retry replaces parts of the saved send; its images stay with it."""
    image = _image("held.png")
    async with _blocked_case(
        monkeypatch, f"trace-{card}-images-retry", card, False, images=(image,)
    ) as (case, held):
        store, session_id = case.store, case.session.id
        dispatch = case.console._session._dispatch_console_trace_recovery
        if card == "provenance":
            monkeypatch.setattr(
                case.controller, "_build_durable_trace_request", lambda **_kwargs: None
            )
        await dispatch("retry", held)
        # A provenance retry gets further, then stops on the other trace card.
        assert await _until(
            lambda: any(_paused_for(case, kind) for kind in KINDS.values()), 20
        )
        assert store.preparation_for_session(session_id).preparation_id == held
        assert store.pending_attachments(session_id) == []
        await dispatch("cancel", held)
        assert store.preparation_for_session(session_id) is None
        assert store.session_draft(session_id) == case.draft
        assert store.pending_attachments(session_id) == [image]
        assert case.provider_calls == []
