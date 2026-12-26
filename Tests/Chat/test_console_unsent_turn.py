"""An unsent turn leaving the shelf releases the send it paused (TASK-33621.20).

Restore and Discard on the unsent-turn shelf must release the exact paused
preparation behind the turn, or the store refuses every later send in the
conversation ("Last send is blocked; resolve it first."). The pre-merge review
found the release covered only Library (RETRIEVAL) pauses: a Send once without
Library or a Retry that met a provider that was not ready re-paused the send
as DESTINATION_CHANGED, and nothing could release it.

Real controller and store; the Library service is never called.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from Tests.Chat.test_console_automatic_library_preparation import (
    _controller_for_preparation,
    _preparation,
)
from tldw_chatbook.Chat.console_turn_preparation import (
    ConsolePreparationPauseKind,
    ConsoleTurnPreparationState,
)
from tldw_chatbook.Chat.console_unsent_turn import (
    card_action_finished,
    card_holds_refusal,
    clear_answered_draft,
    release_unsent_turn_preparation,
    stop_cancelled_send,
    take_draft_for_resend,
)

SESSION = "session-1"
PREPARATION = "preparation-1"


class _UnusedLibrary:
    async def search(self, *_args, **_kwargs):  # pragma: no cover - never called
        raise AssertionError("releasing a paused send must not search")


def _paused(kind: ConsolePreparationPauseKind):
    return _controller_for_preparation(
        _preparation(state=ConsoleTurnPreparationState.PAUSED, pause_kind=kind),
        _UnusedLibrary(),
    )


def _released(store) -> bool:
    current = store.preparation_for_session(SESSION)
    return current is None or current.state is ConsoleTurnPreparationState.CANCELLED


@pytest.mark.parametrize(
    "kind",
    [
        ConsolePreparationPauseKind.RETRIEVAL,
        ConsolePreparationPauseKind.DESTINATION_CHANGED,
        ConsolePreparationPauseKind.PERSISTENCE,
    ],
)
def test_release_cancels_every_pause_the_shelf_can_end(kind):
    controller, store = _paused(kind)

    assert release_unsent_turn_preparation(controller, SESSION, PREPARATION) is True
    assert _released(store)


@pytest.mark.parametrize("draft", ["", "my next question"])
def test_a_discarded_turn_does_not_come_back_as_the_draft(draft):
    """Cancelling writes the sent text into the draft; the release undoes it."""
    controller, store = _paused(ConsolePreparationPauseKind.RETRIEVAL)
    store.set_session_draft(SESSION, draft)

    assert release_unsent_turn_preparation(controller, SESSION, PREPARATION) is True
    assert store.session_draft(SESSION) == draft


def _paused_owning(draft: str = "", **changes):
    """A paused send that owns the draft it was sent from."""
    controller, store = _paused(ConsolePreparationPauseKind.RETRIEVAL)
    paused = store.preparation_for_session(SESSION)
    store.set_session_draft(SESSION, draft or paused.executed_draft)
    revision = store.session_input_snapshot(SESSION).draft_revision
    owned = replace(paused, input_draft_revision=revision, **changes)
    store._preparations_by_session[SESSION] = owned
    store._preparations_by_id[PREPARATION] = owned
    return controller, store, paused.executed_draft


def test_a_resend_takes_its_draft_and_cancel_still_puts_it_back():
    """TASK-33621.143: the emptied draft stays owned by the paused send."""
    controller, store, sent = _paused_owning()

    assert take_draft_for_resend(store, PREPARATION) == sent
    assert store.session_draft(SESSION) == ""
    assert take_draft_for_resend(store, PREPARATION) == ""  # nothing left

    result = controller.cancel_library_preparation(PREPARATION)
    assert store.session_draft(SESSION) == sent
    assert result.cancelled_draft_revision is not None


def test_a_resend_takes_the_text_as_typed_when_the_send_expanded_it():
    """An ``@file`` send runs as other text than the composer shows."""
    _controller, store, _sent = _paused_owning("summarise @notes.md")

    assert take_draft_for_resend(store, PREPARATION) == ""
    typed = "summarise @notes.md"
    assert take_draft_for_resend(store, PREPARATION, typed) == typed
    assert store.session_draft(SESSION) == ""


def test_a_resend_leaves_a_draft_the_user_changed():
    _controller, store, sent = _paused_owning()
    store.set_session_draft(SESSION, "my next question")
    assert take_draft_for_resend(store, PREPARATION) == ""
    assert store.session_draft(SESSION) == "my next question"

    # Changed and typed back: a later draft, however alike.
    store.set_session_draft(SESSION, sent)
    assert take_draft_for_resend(store, PREPARATION) == ""
    assert store.session_draft(SESSION) == sent


@pytest.mark.parametrize(
    "changes",
    [
        {"origin": "agent_chat_start"},
        {"state": ConsoleTurnPreparationState.PREPARING, "pause_kind": None},
    ],
)
def test_only_a_paused_manual_send_moves_its_draft(changes):
    _controller, store, sent = _paused_owning(**changes)

    assert take_draft_for_resend(store, PREPARATION) == ""
    assert take_draft_for_resend(store, "other") == ""
    assert store.session_draft(SESSION) == sent


def test_a_paused_send_the_session_no_longer_holds_moves_nothing():
    _controller, store, sent = _paused_owning()
    del store._preparations_by_session[SESSION]

    assert take_draft_for_resend(store, PREPARATION) == ""
    assert store.session_draft(SESSION) == sent


@pytest.mark.parametrize("interrupted", [False, True])
@pytest.mark.parametrize("follow_up", ["", "my next question"])
def test_a_send_still_unsent_gets_its_text_back_unless_a_follow_up_was_typed(
    interrupted, follow_up
):
    controller, store, sent = _paused_owning()
    taken = take_draft_for_resend(store, PREPARATION)
    if follow_up:
        store.set_session_draft(SESSION, follow_up)

    card_action_finished(
        _Shelf(),
        controller,
        PREPARATION,
        accepted=False,
        return_to_composer=False,
        interrupted=interrupted,
        taken=taken,
    )
    assert store.session_draft(SESSION) == (follow_up or sent)
    # A second Retry takes what came back, and never the follow-up.
    assert take_draft_for_resend(store, PREPARATION) == ("" if follow_up else sent)


def _finish(runtime, controller, taken, **changes):
    values = {"accepted": False, "return_to_composer": False, "taken": taken}
    card_action_finished(runtime, controller, PREPARATION, **(values | changes))


def test_an_accepted_or_ended_send_never_gets_its_text_back():
    controller, store, _sent = _paused_owning()
    taken = take_draft_for_resend(store, PREPARATION)

    _finish(_Shelf(), controller, taken, accepted=True)
    assert store.session_draft(SESSION) == ""

    running = replace(
        store.preparation_by_id(PREPARATION),
        state=ConsoleTurnPreparationState.PREPARING,
        pause_kind=None,
    )
    store._preparations_by_session[SESSION] = running
    store._preparations_by_id[PREPARATION] = running
    _finish(_Shelf(), controller, taken)
    assert store.session_draft(SESSION) == ""


def test_a_follow_up_typed_and_deleted_keeps_the_composer_empty():
    """The draft was used again, so it is no longer this send's to fill."""
    controller, store, _sent = _paused_owning()
    taken = take_draft_for_resend(store, PREPARATION)
    store.set_session_draft(SESSION, "my next question")
    store.set_session_draft(SESSION, "")

    _finish(_Shelf(), controller, taken)
    assert store.session_draft(SESSION) == ""


def test_the_text_comes_back_without_a_runtime():
    controller, store, sent = _paused_owning()
    _finish(None, controller, take_draft_for_resend(store, PREPARATION))
    assert store.session_draft(SESSION) == sent


def test_an_interrupted_action_offers_the_turn_even_if_the_put_back_fails(
    monkeypatch,
):
    controller, store, _sent = _paused_owning()
    taken = take_draft_for_resend(store, PREPARATION)

    def fails(*_args, **_kwargs):
        raise RuntimeError("handoff failed")

    monkeypatch.setattr(store, "move_paused_send_draft", fails)
    shelf = _Shelf()
    with pytest.raises(RuntimeError):
        _finish(shelf, controller, taken, interrupted=True)
    assert shelf.calls == ["unhold"]


def test_a_cancel_after_a_resend_keeps_a_follow_up_typed_meanwhile():
    controller, store, _sent = _paused_owning()
    take_draft_for_resend(store, PREPARATION)
    store.set_session_draft(SESSION, "my next question")

    controller.cancel_library_preparation(PREPARATION)
    assert store.session_draft(SESSION) == "my next question"


@pytest.mark.parametrize(
    "kind",
    [
        ConsolePreparationPauseKind.TRACE_CALL,
        ConsolePreparationPauseKind.TRACE_PROVENANCE,
        ConsolePreparationPauseKind.TEMPORARY_CAPTURE,
        ConsolePreparationPauseKind.CONTEXT_COMPACTION,
    ],
)
def test_pauses_with_their_own_recovery_are_left_to_it(kind):
    controller, store = _paused(kind)

    assert release_unsent_turn_preparation(controller, SESSION, PREPARATION) is False
    assert store.preparation_for_session(SESSION).pause_kind is kind


def test_another_preparation_is_never_released():
    controller, store = _paused(ConsolePreparationPauseKind.DESTINATION_CHANGED)

    assert release_unsent_turn_preparation(controller, SESSION, "other") is False
    assert store.preparation_for_session(SESSION).state is (
        ConsoleTurnPreparationState.PAUSED
    )


def test_a_release_that_fails_still_keeps_the_composers_draft(monkeypatch):
    """Dev's TASK-35992 guarantee, kept through the rebase onto 7700c63a68.

    Dev's shelf release put the composer's draft back in a ``finally``: a
    cancel that wrote the sent text into the draft and then failed in storage
    must not leave that text behind. The failure itself still propagates, so
    the shelf keeps the recovery (dev's
    ``test_recovery_storage_failure_is_nonfatal_and_retains_inputs_in_worker``).
    """
    controller, store = _paused(ConsolePreparationPauseKind.RETRIEVAL)
    store.set_session_draft(SESSION, "my next question")

    def failing_cancel(preparation_id):
        store.set_session_draft(SESSION, "the sent text")
        raise RuntimeError("storage failed")

    monkeypatch.setattr(controller, "cancel_library_preparation", failing_cancel)

    with pytest.raises(RuntimeError, match="storage failed"):
        release_unsent_turn_preparation(controller, SESSION, PREPARATION)
    assert store.session_draft(SESSION) == "my next question"


@pytest.mark.parametrize(
    ("kind", "held"),
    [
        (ConsolePreparationPauseKind.TEMPORARY_CAPTURE, True),
        (ConsolePreparationPauseKind.TRACE_CALL, True),
        (ConsolePreparationPauseKind.TRACE_PROVENANCE, True),
        # TASK-34350's hold records no unsent turn at all; its card gives the
        # text back itself.
        (ConsolePreparationPauseKind.CONTEXT_COMPACTION, False),
        # The shelf's own pauses stay offered there (TASK-33621.20).
        (ConsolePreparationPauseKind.RETRIEVAL, False),
        (ConsolePreparationPauseKind.DESTINATION_CHANGED, False),
    ],
)
def test_only_a_pause_its_card_ends_keeps_its_unsent_turn_off_the_shelf(kind, held):
    """TASK-33621.18: the turn is recorded either way; held only for the card."""
    controller, _store = _paused(kind)

    assert card_holds_refusal(controller, PREPARATION) is held
    assert card_holds_refusal(controller, "other") is False
    assert card_holds_refusal(controller, None) is False


class _Shelf:
    """The runtime's unsent-turn calls a settled card action makes."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def forget_turn_recoveries_for_preparation(self, _preparation_id):
        self.calls.append("forget")

    def return_turn_recovery_to_draft(self, _preparation_id, **_kwargs):
        self.calls.append("return")

    def unhold_turn_recoveries_for_preparation(self, _preparation_id):
        self.calls.append("unhold")


@pytest.mark.parametrize("interrupted", [False, True])
def test_a_capture_pause_stays_on_its_card_after_an_interrupted_action(interrupted):
    """The card is drawn from the pause, so the shelf never takes the turn."""
    controller, _store = _paused(ConsolePreparationPauseKind.TEMPORARY_CAPTURE)
    shelf = _Shelf()

    card_action_finished(
        shelf,
        controller,
        PREPARATION,
        accepted=False,
        return_to_composer=False,
        interrupted=interrupted,
    )

    assert shelf.calls == []


def test_a_library_pause_goes_back_to_the_shelf_after_an_interrupted_action():
    """TASK-33621.20 unchanged: its card may be gone; the shelf offers it."""
    controller, _store = _paused(ConsolePreparationPauseKind.RETRIEVAL)
    shelf = _Shelf()

    card_action_finished(
        shelf,
        controller,
        PREPARATION,
        accepted=False,
        return_to_composer=False,
        interrupted=True,
    )

    assert shelf.calls == ["unhold"]


@pytest.mark.parametrize(
    ("shown", "stored", "sent", "after"),
    [
        # AC#6: the answered prompt goes from the composer and the draft.
        ("Answer me once", "Answer me once", "Answer me once", ("", "")),
        ("Answer me once  ", "Answer me once  ", "Answer me once", ("", "")),
        # A follow-up typed while the card acted is the user's.
        ("And a follow-up", "And a follow-up", "Answer me once", None),
        # The composer shows something other than what was sent (an expanded
        # or prefilled send): never erase text that is not the sent prompt.
        ("/summarize", "/summarize", "Summarize this chat.", None),
        # An attachment-only send answers no prompt.
        ("", "", "", None),
        # Only the composer still held it: the stored draft is left alone.
        ("Answer me once", "something else", "Answer me once", None),
    ],
)
def test_a_card_sent_turn_clears_only_its_own_answered_prompt(
    shown, stored, sent, after
):
    _controller, store = _paused(ConsolePreparationPauseKind.TEMPORARY_CAPTURE)
    store.set_session_draft(SESSION, shown)
    inputs = store.session_input_snapshot(SESSION)
    store.set_session_draft(SESSION, stored)
    cleared = clear_answered_draft(store, SESSION, sent, inputs=inputs)
    expected = bool(after) and shown == stored
    assert cleared is expected
    assert store.session_draft(SESSION) == ("" if expected else stored)


def _stopped(**overrides):
    from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult
    from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus

    fields = {
        "accepted": False,
        "should_clear_draft": False,
        "visible_copy": "Send stopped; nothing was sent.",
        "session_id": SESSION,
        "terminal_status": ConsoleRunStatus.STOPPED,
        "preparation_id": PREPARATION,
        "cancelled_draft_revision": 4,
    }
    fields.update(overrides)
    return ConsoleSubmitResult(**fields)


def test_a_card_action_stopped_over_its_failed_save_settles_as_cancel():
    """TASK-33621.59 review: only Stop's own cancel of this send counts."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus

    assert stop_cancelled_send(_stopped(), SESSION, PREPARATION)
    # A send that went through and was then stopped keeps its answer.
    assert not stop_cancelled_send(_stopped(accepted=True), SESSION, PREPARATION)
    # No draft revision: nothing was given back, so the shelf keeps the turn.
    assert not stop_cancelled_send(
        _stopped(cancelled_draft_revision=None), SESSION, PREPARATION
    )
    # A failed save with no Stop re-pauses for the card instead.
    assert not stop_cancelled_send(
        _stopped(terminal_status=ConsoleRunStatus.BLOCKED), SESSION, PREPARATION
    )
    assert not stop_cancelled_send(_stopped(), SESSION, "another-preparation")
    assert not stop_cancelled_send(_stopped(), "another-session", PREPARATION)
    assert not stop_cancelled_send(None, SESSION, PREPARATION)
