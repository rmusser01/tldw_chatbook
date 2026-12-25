"""Results a wake left for review, and the user's two ways on (TASK-48481)."""

import pytest

from tldw_chatbook.Agents.automatic_work_budget import (
    AutomaticWorkLimits,
    AutomaticWorkRefused,
)
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.DB.held_results import (
    HeldResult,
    dismiss_held_results,
    held_results,
    prepare_held_send,
)

CHAT, OWNER = "chat", "this-app-run"


@pytest.fixture
def db(tmp_path):
    db = AgentRunsDB(tmp_path / "runs.db", client_id="held")
    yield db
    db.close()


def result(db, chain, *, conversation_id=CHAT):
    parent = db.create_run(
        conversation_id=conversation_id, agent_kind="primary", work_chain_id=chain
    )
    child = db.create_run(
        conversation_id=conversation_id,
        agent_kind="subagent",
        parent_run_id=parent,
        work_chain_id=chain,
        task="Compare",
    )
    db.set_status(parent, "done")
    db.set_status(child, "done", "the answer")
    return child


def tried(db, *, reason="reply_not_started", root="manual", accept=True):
    """One result whose wake was cut off, and its chain."""
    ledger = db.automatic_work
    chain = ledger.create_chain(CHAT, root_submission_id=root)
    child, attempt = result(db, chain), f"old-{root}"
    ledger.claim_wake(
        chain, attempt_id=attempt, owner_id=OWNER, session_id=CHAT, run_ids=[child]
    )
    if accept:
        ledger.accept_wake(attempt, owner_id=OWNER)
        ledger.review_wake(attempt, owner_id=OWNER, reason=reason)
    return child, chain


def send(db, *run_ids, attempt_id="new"):
    return prepare_held_send(
        db.automatic_work,
        CHAT,
        attempt_id=attempt_id,
        owner_id=OWNER,
        session_id=CHAT,
        run_ids=run_ids,
        limits=AutomaticWorkLimits(),
    )


def claim_of(db, run_id):
    with db.connection() as conn:
        row = conn.execute(
            "SELECT attempt_id FROM automatic_wake_claims WHERE run_id=?", (run_id,)
        ).fetchone()
    return row and row[0]


@pytest.mark.parametrize(
    ("reason", "reached"),
    [
        ("reply_not_started", False),
        ("source_branch_changed", False),
        ("interrupted_work", True),
        ("completion_unrecorded", True),
    ],
)
def test_a_result_left_for_review_is_held(db, reason, reached):
    child, chain = tried(db, reason=reason)
    assert held_results(db, CHAT) == (HeldResult(child, chain, reason, reached),)
    assert held_results(db, "another chat") == ()


def test_a_restart_holds_a_wake_that_was_never_accepted(db):
    child, chain = tried(db, accept=False)
    assert held_results(db, CHAT) == ()  # its wake is still open
    db.automatic_work.recover(current_owner_id="next-app-run")
    assert held_results(db, CHAT) == (
        HeldResult(child, chain, "interrupted_work", False),
    )


def test_a_waiting_result_of_a_held_chain_is_held_but_was_never_tried(db):
    child, chain = tried(db, reason="interrupted_work")
    later = result(db, chain)
    assert {
        (item.run_id, item.may_have_reached) for item in held_results(db, CHAT)
    } == {
        (child, True),
        (later, False),
    }


def test_ordinary_paused_and_goal_results_are_not_held(db):
    ledger = db.automatic_work
    result(db, ledger.create_chain(CHAT, root_submission_id="waiting"))
    paused = ledger.create_chain(CHAT, root_submission_id="paused")
    result(db, paused)
    ledger.pause(paused, "generation_budget")
    goal = ledger.create_chain(CHAT, root_submission_id="goal:one")
    result(db, goal)
    ledger.pause(goal, "interrupted_work", review_required=True)
    assert held_results(db, CHAT) == ()


def test_another_accepted_attempt_on_the_allowance_keeps_the_warning(db):
    """One reason is stored per allowance, so it cannot speak for two attempts."""
    child, chain = tried(db)
    later = result(db, chain)
    with db.transaction() as conn:  # as two chats sharing one allowance would
        conn.execute(
            "INSERT INTO automatic_work_reservations SELECT 'r2', chain_id, owner_id, "
            "kind, amount, state, actual_amount, created_at, updated_at "
            "FROM automatic_work_reservations LIMIT 1"
        )
        conn.execute(
            "INSERT INTO automatic_wake_attempts (id, chain_id, conversation_id, "
            "session_id, owner_id, generation_reservation_id, run_ids_json, state, "
            "created_at, accepted_at) VALUES ('second', ?, ?, ?, ?, 'r2', ?, "
            "'review_required', 9e9, 9e9)",
            (chain, CHAT, CHAT, OWNER, f'["{later}"]'),
        )
    assert all(item.may_have_reached for item in held_results(db, CHAT))


def test_a_send_takes_the_result_only_once_it_is_accepted(db):
    child, chain = tried(db)
    ledger = db.automatic_work
    attempt = send(db, child)
    assert attempt.state == "prepared" and attempt.chain_id != chain
    assert ledger.snapshot(attempt.chain_id).status == "active"
    assert claim_of(db, child) == "old-manual"
    assert held_results(db, CHAT) == ()  # it is on its way

    assert ledger.accept_wake("new", owner_id=OWNER)
    assert claim_of(db, child) == "new"
    assert ledger.read_attempt("old-manual", owner_id=OWNER).state == "review_required"
    assert ledger.complete_wake("new", owner_id=OWNER)
    assert db.get_run(child)["wake_delivered_at"] is not None
    assert held_results(db, CHAT) == ()
    assert ledger.snapshot(chain).status == "review_required"


def test_a_send_that_never_began_leaves_everything_as_it_was(db):
    child, chain = tried(db)
    before = held_results(db, CHAT)
    send(db, child)
    assert db.automatic_work.abort_wake("new", owner_id=OWNER)
    assert held_results(db, CHAT) == before
    assert claim_of(db, child) == "old-manual"
    with pytest.raises(AutomaticWorkRefused):  # no automatic wake can take it
        db.automatic_work.claim_wake(
            chain, attempt_id="auto", owner_id=OWNER, session_id=CHAT, run_ids=[child]
        )


@pytest.mark.parametrize("accepted", [False, True])
def test_a_restart_during_a_send_holds_the_result_again(db, accepted):
    child, chain = tried(db)
    send(db, child)
    if accepted:
        db.automatic_work.accept_wake("new", owner_id=OWNER)
    db.automatic_work.recover(current_owner_id="next-app-run")
    assert held_results(db, CHAT) == (
        HeldResult(child, chain, "interrupted_work", accepted),
    )


def test_a_blocked_second_try_does_not_forget_the_first(db):
    child, chain = tried(db, reason="interrupted_work")
    send(db, child)
    db.automatic_work.accept_wake("new", owner_id=OWNER)
    db.automatic_work.review_wake("new", owner_id=OWNER, reason="reply_not_started")
    assert held_results(db, CHAT) == (
        HeldResult(child, chain, "reply_not_started", True),
    )


def test_a_send_is_refused_unless_every_result_is_held_and_nothing_runs(db):
    child, _ = tried(db)
    other, _ = tried(db, root="other")
    ledger = db.automatic_work
    free = result(db, ledger.create_chain(CHAT, root_submission_id="free"))
    for wrong in ((), (child, free), ("unknown",)):
        with pytest.raises(AutomaticWorkRefused, match="result_not_held"):
            send(db, *wrong)
    send(db, child)
    with pytest.raises(AutomaticWorkRefused, match="conversation_wake_active"):
        send(db, other, attempt_id="second")
    with db.connection() as conn:
        assert (
            conn.execute("SELECT count(*) FROM automatic_work_chains").fetchone()[0]
            == 4
        )  # the refused ones left none


def test_a_send_refused_by_the_limits_leaves_nothing_behind(db):
    child, _ = tried(db)
    before = held_results(db, CHAT)
    with pytest.raises(AutomaticWorkRefused, match="generation_budget"):
        prepare_held_send(
            db.automatic_work,
            CHAT,
            attempt_id="new",
            owner_id=OWNER,
            session_id=CHAT,
            run_ids=[child],
            limits=AutomaticWorkLimits(generations=0),
        )
    assert held_results(db, CHAT) == before
    with db.connection() as conn:
        assert (
            conn.execute("SELECT count(*) FROM automatic_work_chains").fetchone()[0]
            == 1
        )


def test_dismissing_ends_only_the_named_held_results(db):
    child, chain = tried(db)
    other, _ = tried(db, root="other")
    free = result(db, db.automatic_work.create_chain(CHAT, root_submission_id="free"))
    assert dismiss_held_results(db.automatic_work, CHAT, [child, free]) == (child,)
    assert [item.run_id for item in held_results(db, CHAT)] == [other]
    assert db.get_run(free)["wake_delivered_at"] is None
    assert db.get_run(child)["result"] == "the answer"
    db.automatic_work.recover(current_owner_id="next-app-run")
    assert child not in {row["id"] for row in db.pending_wake_results(CHAT)}
    assert db.automatic_work.snapshot(chain).status == "review_required"
