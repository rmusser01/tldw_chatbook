"""A maintenance request is seen at once by the next raw operation, on every platform.

A raw operation asks its holds "is maintenance waiting?" before it starts.
TASK-40608 tried twice to reuse a quiet answer on Windows for a second: kept
per hold (2026-11-27, the scheduler then dispatched due work under a pending
native intent: ``Tests/Backup_Recovery/test_scheduler_native_pause_intent.py``),
and in one slot for the question asked immediately before. The review of
2026-11-28 found that the slot still let the same holds, asked twice within a
second, miss a request that arrived in between. Both were withdrawn: every
call asks every hold. These tests pin that with the storage window forced on,
which is the state in which the reuse existed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tldw_chatbook.Backup_Recovery import raw_participants as raw
from tldw_chatbook.Backup_Recovery import storage_admission as storage


class _Authority:
    def __init__(self, answer: bool = False):
        self.answer = answer
        self.asked = 0

    def pause_requested(self, names):
        self.asked += 1
        return self.answer


def _hold(answer: bool = False):
    authority = _Authority(answer)
    return SimpleNamespace(authority=authority, names=("fixture",)), authority


@pytest.fixture(autouse=True)
def _window_on(monkeypatch):
    monkeypatch.setattr(storage, "_EVIDENCE_OBSERVATION_SECONDS", 30.0)
    assert storage._pause is None


def test_the_same_question_asked_again_at_once_is_asked_natively_again():
    hold, authority = _hold()

    assert not any(raw._raw_pause_requested((hold, None)) for _ in range(6))

    assert authority.asked == 6


def test_a_request_that_arrives_between_two_questions_is_seen_by_the_second():
    """The case the one-slot reuse missed: the same holds, nothing in between."""
    hold, authority = _hold()
    assert not raw._raw_pause_requested((hold,))
    authority.answer = True  # a backup now waits on this hold

    assert raw._raw_pause_requested((hold,))


def test_every_hold_of_an_operation_is_asked_every_time():
    first, first_authority = _hold()
    second, second_authority = _hold()

    for _ in range(3):
        assert not raw._raw_pause_requested((first, second))

    assert (first_authority.asked, second_authority.asked) == (3, 3)


def test_a_waiting_request_is_reported_every_time():
    hold, authority = _hold(True)

    assert raw._raw_pause_requested((hold,))
    assert raw._raw_pause_requested((hold,))

    assert authority.asked == 2


def test_nothing_about_a_quiet_answer_is_kept():
    """No module state can stand in for the native question."""
    assert not hasattr(raw, "_quiet_pause_probe")
