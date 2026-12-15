"""Submission ownership, retry identities, and bounded private retention."""

from __future__ import annotations

import gc
import importlib
import weakref

import pytest

from tldw_chatbook.Chat.reasoning_prefill import make_prefill_value


def state_module():
    name = "tldw_chatbook.Chat.reasoning_prefill_state"
    assert importlib.util.find_spec(name), (
        "Native reasoning reservation state is missing"
    )
    return importlib.import_module(name)


def state():
    return state_module().ReasoningPrefillState()


def test_old_completion_cannot_clear_identical_new_seed():
    owner = state()
    first_revision = owner.set_next(make_prefill_value("  First,\n"))
    old = owner.reserve("turn-a")
    assert owner.begin_attempt("turn-a", "attempt-a")
    assert old.value.text == "  First,\n"
    second_revision = owner.set_next(make_prefill_value("  First,\n"))
    assert second_revision > first_revision
    assert owner.settle(
        "turn-a", attempt_id="attempt-a", outcome="complete", dispatched=True
    )
    newer = owner.reserve("turn-b")
    assert newer.value.text == old.value.text and newer.revision != old.revision
    assert not owner.begin_attempt("turn-a", "resurrect")
    assert owner.reserve("turn-a") is None


def test_two_queued_owners_lease_next_once_and_freeze_pin():
    owner = state()
    owner.set_pinned(make_prefill_value("Pinned"))
    owner.set_next(make_prefill_value("Once"))
    first = owner.reserve("queue-a")
    second = owner.reserve("queue-b")
    assert (first.value.text, second.value.text) == ("Once", "Pinned")
    owner.set_pinned(make_prefill_value("New pin"))
    assert owner.reserve("queue-b") == second
    assert owner.reserve("queue-c").value.text == "New pin"
    assert owner.begin_attempt("queue-a", "attempt-a")
    assert owner.settle(
        "queue-a", attempt_id="attempt-a", outcome="failed", dispatched=True
    )
    assert owner.snapshot("queue-a") == first
    assert owner.reserve("queue-d").source == "pinned"


def test_retry_keeps_snapshot_and_ignores_delayed_old_attempt_stop():
    owner = state()
    owner.set_next(make_prefill_value("Once"))
    captured = owner.reserve("turn-a")
    assert owner.begin_attempt("turn-a", "attempt-1")
    assert not owner.begin_attempt("turn-a", "attempt-2")
    assert owner.settle(
        "turn-a", attempt_id="attempt-1", outcome="failed", dispatched=True
    )
    assert not owner.begin_attempt("turn-a", "attempt-1")
    assert owner.begin_attempt("turn-a", "attempt-2")
    assert not owner.settle(
        "turn-a", attempt_id="attempt-1", outcome="stopped", dispatched=True
    )
    assert owner.snapshot("turn-a") == captured
    assert owner.settle(
        "turn-a", attempt_id="attempt-2", outcome="complete", dispatched=True
    )
    assert not owner.settle(
        "turn-a", attempt_id="attempt-2", outcome="complete", dispatched=True
    )
    assert owner.reserve("turn-b") is None


def test_absence_is_reserved_idempotently_despite_later_rearm():
    owner = state()
    assert owner.reserve("empty") is None
    owner.set_next(make_prefill_value("Later"))
    owner.set_pinned(make_prefill_value("Pin"))
    assert owner.reserve("empty") is None
    assert owner.begin_attempt("empty", "attempt")
    assert owner.settle(
        "empty", attempt_id="attempt", outcome="complete", dispatched=True
    )
    assert owner.reserve("new").value.text == "Later"


def test_disabled_slots_keep_bytes_and_regenerate_excludes_next():
    owner = state()
    owner.set_pinned(make_prefill_value(" Pin\n", False))
    owner.set_next(make_prefill_value(" Once\n", False))
    assert owner.reserve("disabled") is None
    assert owner.next_value.text == " Once\n" and not owner.next_value.enabled
    assert owner.pinned_value.text == " Pin\n" and not owner.pinned_value.enabled
    owner.set_pinned(make_prefill_value(" Pin\n"))
    owner.set_next(make_prefill_value(" Once\n"))
    assert owner.reserve("regenerate", use_next=False).source == "pinned"
    assert owner.reserve("manual").source == "next_send"
    before = owner.next_revision
    owner.set_next(None)
    assert owner.next_revision > before and owner.next_value is None


@pytest.mark.parametrize(
    "with_attempt, dispatched", [(False, False), (True, False), (True, True)]
)
def test_stop_restores_undispatched_seed_but_consumes_dispatched_seed(
    with_attempt, dispatched
):
    owner = state()
    owner.set_next(make_prefill_value("Once"))
    owner.reserve("turn")
    attempt = "attempt" if with_attempt else None
    if with_attempt:
        assert owner.begin_attempt("turn", attempt)
    assert owner.settle(
        "turn", attempt_id=attempt, outcome="stopped", dispatched=dispatched
    )
    next_snapshot = owner.reserve("next")
    assert (next_snapshot is None) is dispatched
    assert owner.snapshot("turn") is None
    assert not owner.begin_attempt("turn", "again")


def test_explicit_release_is_safe_only_before_attempt_or_after_failed_attempt():
    owner = state()
    owner.set_next(make_prefill_value("Once"))
    owner.reserve("unstarted")
    assert owner.settle(
        "unstarted", attempt_id=None, outcome="released", dispatched=False
    )
    captured = owner.reserve("running")
    assert captured.value.text == "Once"
    assert owner.begin_attempt("running", "attempt")
    assert not owner.settle(
        "running", attempt_id=None, outcome="released", dispatched=False
    )
    assert not owner.settle(
        "running", attempt_id="attempt", outcome="released", dispatched=True
    )
    assert owner.settle(
        "running", attempt_id="attempt", outcome="failed", dispatched=True
    )
    assert not owner.settle(
        "running", attempt_id="old", outcome="released", dispatched=False
    )
    assert owner.settle(
        "running", attempt_id="attempt", outcome="released", dispatched=False
    )
    assert owner.reserve("restored").value.text == "Once"


def test_unknown_delivery_blocks_retry_release_and_stale_discard():
    owner = state()
    owner.set_next(make_prefill_value("Once"))
    captured = owner.reserve("unknown")
    owner.begin_attempt("unknown", "attempt")
    assert owner.settle(
        "unknown", attempt_id="attempt", outcome="unknown", dispatched=True
    )
    assert not owner.begin_attempt("unknown", "retry")
    assert not owner.settle(
        "unknown", attempt_id="attempt", outcome="released", dispatched=False
    )
    assert not owner.discard_unknown("unknown", attempt_id="stale")
    assert owner.snapshot("unknown") == captured
    assert owner.reserve("other") is None
    assert owner.discard_unknown("unknown", attempt_id="attempt")
    assert owner.snapshot("unknown") is None
    assert owner.next_value is None
    assert not owner.begin_attempt("unknown", "retry")


@pytest.mark.parametrize("phase", ["failed", "unknown"])
def test_continuation_recovery_only_consumes_the_exact_retained_attempt(phase):
    owner = state()
    owner.set_next(make_prefill_value("Original"))
    captured = owner.reserve("tool")
    assert owner.begin_attempt("tool", "attempt")
    assert not owner.finish_continuation("tool", attempt_id="attempt")
    assert owner.settle("tool", attempt_id="attempt", outcome=phase, dispatched=True)
    assert not owner.finish_continuation("tool", attempt_id="older")
    assert owner.snapshot("tool") == captured
    assert owner.finish_continuation("tool", attempt_id="attempt")
    assert owner.next_value is None
    assert not owner.finish_continuation("tool", attempt_id="attempt")


def test_unknown_discard_preserves_newer_rearm():
    owner = state()
    owner.set_next(make_prefill_value("Old"))
    owner.reserve("unknown")
    owner.begin_attempt("unknown", "attempt")
    owner.settle("unknown", attempt_id="attempt", outcome="unknown", dispatched=True)
    owner.set_next(make_prefill_value("New"))
    assert owner.discard_unknown("unknown", attempt_id="attempt")
    assert owner.reserve("new").value.text == "New"


def test_cap_pressure_refuses_new_admission_without_evicting_failed_owners():
    m = state_module()
    from tldw_chatbook.Chat.console_prompt_queue import MAX_CONSOLE_QUEUE_ENTRIES

    owner = m.ReasoningPrefillState()
    snapshots = []
    for index in range(MAX_CONSOLE_QUEUE_ENTRIES + 1):
        owner.set_next(make_prefill_value("Seed " + str(index)))
        snapshots.append(owner.reserve(str(index)))
        assert owner.begin_attempt(str(index), "attempt")
        assert owner.settle(
            str(index), attempt_id="attempt", outcome="failed", dispatched=True
        )
    with pytest.raises(m.PrefillReservationLimitError) as caught:
        owner.reserve("overflow")
    assert "Seed" not in str(caught.value)
    assert owner.snapshot("0") == snapshots[0]
    assert owner.reserve("0") == snapshots[0]
    assert owner.settle("0", attempt_id="attempt", outcome="released", dispatched=False)
    assert owner.reserve("after-release") is None
    assert owner.inspect()["reservation_count"] == 11


def test_terminal_release_drops_captured_body_and_inspection_is_content_free():
    owner = state()
    owner.set_next(make_prefill_value("PRIVATE_NATIVE_CANARY"))
    snapshot = owner.reserve("turn")
    value_ref = weakref.ref(snapshot.value)
    owner.set_next(None)
    assert "PRIVATE_NATIVE_CANARY" not in repr(owner) + repr(owner.inspect())
    assert owner.settle("turn", attempt_id=None, outcome="released", dispatched=False)
    del snapshot
    gc.collect()
    assert value_ref() is None
    assert owner.inspect()["reservation_count"] == 0


@pytest.mark.parametrize(
    "outcome, dispatched",
    [("complete", False), ("unknown", False), ("failed", False), ("complete", True)],
)
def test_no_attempt_cannot_settle_dispatch_outcomes(outcome, dispatched):
    owner = state()
    owner.set_next(make_prefill_value("Once"))
    original = owner.reserve("turn")
    assert not owner.settle(
        "turn", attempt_id=None, outcome=outcome, dispatched=dispatched
    )
    assert owner.snapshot("turn") == original


def test_invalid_slot_write_cannot_change_existing_value_or_revision():
    from tldw_chatbook.Chat.reasoning_prefill import (
        PrefillValidationError,
        PrefillValue,
    )

    owner = state()
    owner.set_next(make_prefill_value("Safe"))
    before = owner.next_revision
    for invalid in (
        "raw private",
        PrefillValue.model_construct(text="bad\x00", enabled=True),
    ):
        with pytest.raises(PrefillValidationError):
            owner.set_next(invalid)
        assert owner.next_revision == before
        assert owner.next_value.text == "Safe"


def test_editor_revision_covers_both_slots_and_consumption_without_changing_slot_identity():
    owner = state()
    initial = owner.editor_revision
    owner.set_pinned(make_prefill_value("pin"))
    assert owner.editor_revision > initial
    pinned = owner.editor_revision
    slot_revision = owner.set_next(make_prefill_value("once"))
    assert owner.editor_revision > pinned
    edited = owner.editor_revision
    owner.reserve("turn")
    owner.begin_attempt("turn", "attempt")
    owner.settle("turn", attempt_id="attempt", outcome="complete", dispatched=True)
    assert owner.editor_revision > edited
    assert owner.next_revision == slot_revision
