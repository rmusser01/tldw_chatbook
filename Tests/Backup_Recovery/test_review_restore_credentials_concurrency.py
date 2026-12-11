"""Review's credential pass runs once at a time (TASK-34100.16.1.3 code review, item 5).

The pass copies every credential-bearing original under a 60 s maintenance
lease. Two Reviews of the same plan started two passes side by side; the
second waited for the first's lease. Passes are now serialized, a caller that
arrives while the same plan is being checked reuses that result, and a caller
whose review was already cancelled runs nothing.
"""

import threading
import time
from pathlib import Path

import pytest


def _plan(acknowledged=(), fingerprint="fingerprint"):
    from tldw_chatbook.Backup_Recovery.models import Inventory
    from tldw_chatbook.Backup_Recovery.restore_plan import RestorePlan

    return RestorePlan(
        "a" * 64,
        "replace",
        (("profile:p:config", Path("/fixture/config.toml")),),
        (),
        (),
        fingerprint,
        target=Inventory((), True, "scope", ()),
        acknowledged_credential_issues=tuple(sorted(acknowledged)),
    )


@pytest.fixture
def service(tmp_path, monkeypatch):
    from tldw_chatbook.Backup_Recovery import credential_review
    from tldw_chatbook.Backup_Recovery.credential_review import CredentialReview
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    instance = RecoveryService(tmp_path / "control")
    instance._workspaces["inspection"] = (tmp_path, None)
    monkeypatch.setattr(
        instance,
        "preview_restore",
        lambda inspection, **choices: _plan(choices["acknowledged_credential_issues"]),
    )
    state = {"active": 0, "peak": 0, "runs": 0, "release": threading.Event()}
    lock = threading.Lock()

    def slow_pass(plan, *, staging_parent, cancel=None):
        with lock:
            state["active"] += 1
            state["runs"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            state["release"].wait(10)
            return CredentialReview(())
        finally:
            with lock:
                state["active"] -= 1

    monkeypatch.setattr(credential_review, "review_rollback_credentials", slow_pass)
    try:
        yield instance, state
    finally:
        state["release"].set()
        # The fake workspace has no recorded identity for close() to check.
        instance._workspaces.pop("inspection", None)
        instance.close()


def test_two_reviews_of_one_plan_run_one_pass(service):
    instance, state = service
    results = []

    def review():
        results.append(
            instance.review_restore_credentials(
                "inspection",
                _plan(),
                cancel=threading.Event(),
                acknowledged_credential_issues=(),
            )
        )

    threads = [threading.Thread(target=review) for _ in range(2)]
    for thread in threads:
        thread.start()
        time.sleep(0.2)
    time.sleep(0.3)
    assert state["peak"] == 1, state
    state["release"].set()
    for thread in threads:
        thread.join(10)
    assert len(results) == 2
    # The second caller waited for the first and reused its findings.
    assert state["runs"] == 1, state


def test_a_cancelled_review_runs_no_pass(service):
    instance, state = service
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(InterruptedError):
        instance.review_restore_credentials(
            "inspection", _plan(), cancel=cancelled, acknowledged_credential_issues=()
        )
    assert state["runs"] == 0, state


def test_findings_belong_to_the_plan_the_pass_read(service, monkeypatch):
    """A target that changed while the pass ran is checked again (code review item 6).

    Findings were cached under the plan refreshed after the pass, so a target
    that changed during the pass got the old content's findings reused on the
    next Review. They are now keyed by the plan the pass read: a fingerprint
    that moved while it ran makes the next Review run the pass again.
    """
    instance, state = service
    state["release"].set()
    monkeypatch.setattr(
        instance,
        "preview_restore",
        lambda inspection, **choices: _plan(
            choices["acknowledged_credential_issues"], fingerprint="after"
        ),
    )
    refreshed, _ = instance.review_restore_credentials(
        "inspection",
        _plan(fingerprint="before"),
        cancel=None,
        acknowledged_credential_issues=(),
    )
    assert refreshed.target_fingerprint == "after"
    assert state["runs"] == 1
    instance.review_restore_credentials(
        "inspection", refreshed, cancel=None, acknowledged_credential_issues=()
    )
    assert state["runs"] == 2, state
    # An unchanged plan still reuses its findings.
    instance.review_restore_credentials(
        "inspection",
        _plan(fingerprint="before"),
        cancel=None,
        acknowledged_credential_issues=(),
    )
    assert state["runs"] == 2, state
