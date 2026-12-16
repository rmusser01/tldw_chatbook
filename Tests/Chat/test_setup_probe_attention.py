"""TASK-34100.28 AC#2: a setup probe raises no hidden-turn toast and no nav "!".

A probe runs in a session that is never Console's active tab, so its
terminal receipt is "hidden" by the runtime's own rule and would raise
"A Console turn completed while hidden." and the nav "!" badge. The runtime
drops a probe's own receipts while it is in flight, and those it already
acknowledged, at the one place both are decided
(``ConsoleRuntime._project_console_attention_marks``).
"""

from __future__ import annotations

import pytest

from tldw_chatbook.Chat import console_setup_probe_scope
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_setup_probe_scope import (
    SetupProbeScope,
    acknowledge_probe_marks,
    observe_terminal_receipt,
    probe_scope,
)

PROBE = ("conv-probe", "11111111-1111-4111-8111-111111111111")
OTHER = ("conv-other", "22222222-2222-4222-8222-222222222222")
HIDDEN = "A Console turn completed while hidden. Return to Console to review."


class _Marks:
    def __init__(self, pairs=()) -> None:
        self.pairs = list(pairs)

    def list_console_unseen_marks(self):
        return tuple(self.pairs)

    def console_terminal_outcome(self, _conversation_id, _receipt_id):
        return "complete"

    def acknowledge_console_unseen(self, conversation_id, receipt_id) -> bool:
        pair = (conversation_id, receipt_id)
        if pair not in self.pairs:
            return False
        self.pairs.remove(pair)
        return True


class _App:
    def __init__(self, marks: _Marks) -> None:
        self.conversation_local_marks_service = marks
        self.chachanotes_db = None
        self.notices: list[str] = []
        self.projections: list[bool] = []

    def notify(self, message, **_kwargs) -> None:
        self.notices.append(str(message))

    def set_console_attention_projection(self, value: bool) -> None:
        self.projections.append(value)


@pytest.fixture(autouse=True)
def _forget_acknowledged():
    """Acknowledged pairs live for the process; keep each test's own."""
    console_setup_probe_scope._ACKNOWLEDGED.clear()
    yield
    console_setup_probe_scope._ACKNOWLEDGED.clear()


def _runtime(*pairs):
    app = _App(_Marks(pairs))
    return ConsoleRuntime(app), app


def test_a_hidden_ordinary_turn_still_notifies_and_badges() -> None:
    """The control: without a probe, the same mark raises both."""
    runtime, app = _runtime(PROBE)

    runtime.recompute_console_attention(force_projection=True)

    assert app.notices == [HIDDEN]
    assert app.projections[-1] is True


def test_a_probe_in_flight_raises_no_toast_and_no_badge() -> None:
    runtime, app = _runtime(PROBE)

    with probe_scope(SetupProbeScope(session_id="s-probe", conversation_id=PROBE[0])):
        observe_terminal_receipt(*PROBE)  # written by the probe's own turn
        runtime.recompute_console_attention(force_projection=True)

    assert app.notices == []
    assert app.projections[-1] is False


def test_a_probe_hides_only_its_own_receipt() -> None:
    runtime, app = _runtime(PROBE, OTHER)

    with probe_scope(SetupProbeScope(session_id="s-probe", conversation_id=PROBE[0])):
        observe_terminal_receipt(*PROBE)
        runtime.recompute_console_attention(force_projection=True)

    assert app.notices == [HIDDEN]  # the other chat's turn, once
    assert app.projections[-1] is True


def test_an_acknowledged_probe_mark_stays_hidden_in_a_stale_read() -> None:
    """A refresh that read the mark before the probe removed it, and projects
    after the probe left flight, still raises nothing."""
    runtime, app = _runtime(PROBE)
    stale = (PROBE,)
    with probe_scope(SetupProbeScope(session_id="s-probe", conversation_id=PROBE[0])):
        assert (
            acknowledge_probe_marks(
                app.conversation_local_marks_service, PROBE[0], own={PROBE}
            )
            == 1
        )
    assert app.conversation_local_marks_service.pairs == []

    revision = runtime._reserve_attention_revision()
    runtime._project_console_attention_marks(revision, stale, True, force_projection=True)

    assert app.notices == []
    assert app.projections[-1] is False


def test_a_first_probes_receipt_is_hidden_before_its_conversation_is_known() -> None:
    """Review round r1 (TE-3): a first probe opens a brand-new conversation,
    so its scope starts with no conversation id. Its receipt is still hidden:
    it is recorded where its own turn writes it (final check, Minor 1)."""
    runtime, app = _runtime(PROBE)

    with probe_scope(SetupProbeScope(session_id="s-probe", conversation_id=None)):
        observe_terminal_receipt(*PROBE)
        runtime.recompute_console_attention(force_projection=True)

    assert app.notices == []
    assert app.projections[-1] is False


USERS = ("conv-probe", "33333333-3333-4333-8333-333333333333")


def test_a_users_announced_reply_is_not_announced_again_after_a_probe() -> None:
    """Re-review (Minor 1): the user's own reply in a reused "Setup test"
    conversation, already announced while hidden but not yet viewed, is not
    toasted a second time because a probe ran there. Only the marks new since
    the probe's turn began are hidden; the user's stays visible throughout,
    so the runtime remembers it announced it, and the "!" stays."""
    runtime, app = _runtime(USERS)
    runtime.recompute_console_attention(force_projection=True)
    assert app.notices == [HIDDEN]

    scope = SetupProbeScope(session_id="s-probe", conversation_id=USERS[0])
    marks = app.conversation_local_marks_service
    with probe_scope(scope):
        observe_terminal_receipt(*PROBE)  # the probe's own reply lands
        marks.pairs.append(PROBE)
        runtime.recompute_console_attention(force_projection=True)
        assert acknowledge_probe_marks(marks, USERS[0], own=scope.own_receipts) == 1
    runtime.recompute_console_attention(force_projection=True)

    assert app.notices == [HIDDEN]  # once, for the user's reply
    assert marks.pairs == [USERS]
    assert app.projections[-1] is True


def test_another_turns_mark_in_the_probes_conversation_stays_visible(tmp_path) -> None:
    """Final check (Minor 1): the probe hides and acknowledges only its OWN
    terminal receipt. A mark another turn writes in the probe's conversation
    while the probe runs stays visible, is announced once, and survives the
    probe. Real ``ConsoleRuntime`` over the real local-marks service and
    ChaChaNotes database; the probe's mark is written inside its scope, the
    other turn's outside it, as their turns would write them."""
    from contextlib import closing
    from uuid import uuid4

    from tldw_chatbook.Chat.conversation_local_marks_service import (
        ConversationLocalMarksService,
    )
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    def write(service, db, conversation_id):
        receipt = str(uuid4())
        with db.transaction() as cursor:
            service.set_console_terminal_with_cursor(
                cursor,
                conversation_id,
                receipt,
                "complete",
                created_at="2026-12-14T00:00:00Z",
                updated_at="2026-12-14T00:00:00Z",
            )
        return (conversation_id, receipt)

    with closing(CharactersRAGDB(tmp_path / "chat.sqlite", "probe-marks")) as db:
        service = ConversationLocalMarksService(db)
        app = _App(service)
        runtime = ConsoleRuntime(app)
        scope = SetupProbeScope(session_id="s-probe", conversation_id="conv-setup")
        with probe_scope(scope):
            probe_pair = write(service, db, "conv-setup")  # the probe's own turn

        other_pair = write(service, db, "conv-setup")  # another turn, same conversation
        with probe_scope(scope):
            runtime.recompute_console_attention(force_projection=True)
            assert app.notices == [HIDDEN]  # the other turn's reply, announced
            assert app.projections[-1] is True
            acknowledge_probe_marks(service, "conv-setup", own=scope.own_receipts)
        runtime.recompute_console_attention(force_projection=True)

        assert app.notices == [HIDDEN]  # once
        remaining = set(service.list_console_unseen_marks())
        assert other_pair in remaining
        assert probe_pair not in remaining
        assert app.projections[-1] is True
