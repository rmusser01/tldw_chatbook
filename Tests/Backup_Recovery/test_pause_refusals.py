"""TASK-43700: only an actionable app refusal ends a Backup's pause wait early.

``runtime_maintenance.monitor_app`` publishes its refusal through
``pause_refusals``. Unsaved work and a speech model in use end a registered
admission wait at once, as that refusal with its app-owned detail. Every other
refusal leaves the wait to its deadline, so a genuine background-work timeout
keeps the "could not pause background work in time" copy.
"""

import threading

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run
from tldw_chatbook.Backup_Recovery import pause_refusals
from tldw_chatbook.Backup_Recovery.admission import AdmissionCancelled, AdmissionTimeout
from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Backup_Recovery.recovery_service import (
    RecoveryService,
    issue_code,
    issue_message,
)

_SCRIPT = r"""
import os, sys, threading, time
from pathlib import Path
from Tests.network_guard import install, blocked_attempts
install()
from tldw_chatbook.Backup_Recovery.admission import Admission, AdmissionCancelled
from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Backup_Recovery.pause_refusals import refusable_pause, refuse_pause
from tldw_chatbook.Backup_Recovery.recovery_service import issue_code, issue_message
from tldw_chatbook.Backup_Recovery.storage_admission import _Hold
case = sys.argv[1]
DETAILS = {
    'needs_user_save_discard': 'Unsaved work: Console composer.',
    'speech_model_in_use': 'A meeting is still transcribing; run Backup after it ends.',
    'runtime_work_not_settled': None,
}
source = Path.home() / 'source'
source.mkdir(mode=0o700)
authority = Admission(Path.home() / 'authority')
authority.register('source', (source,))
# A live owner's ordinary hold: the capture below must wait for it.
hold = _Hold(authority, ('source',), (os.getpid(), str(authority.control_root)))
assert hold.ready.wait(5) and hold.error is None
cancel = threading.Event()
outcome = {}
timeout = 1.0 if case == 'runtime_work_not_settled' else 30
def capture():
    started = time.monotonic()
    try:
        with refusable_pause(cancel), authority.maintenance(('source',), timeout, cancel=cancel):
            outcome['error'] = AssertionError('admitted past a live holder')
    except Exception as error:
        outcome['error'] = error
    outcome['elapsed'] = time.monotonic() - started
thread = threading.Thread(target=capture)
thread.start()
try:
    deadline = time.monotonic() + 5
    while not authority.pause_requested(('source',)):
        assert time.monotonic() < deadline
        time.sleep(.01)
    if case == 'user_cancel':
        cancel.set()
    else:
        refuse_pause(case, DETAILS[case])
    thread.join(40)
    assert not thread.is_alive()
    error = outcome['error']
    print('OUTCOME', case, repr(error), round(outcome['elapsed'], 2), flush=True)
    if case == 'runtime_work_not_settled':
        code = issue_code(error, kind='backup')
        assert code == 'admission_timeout', repr(error)
        assert 'could not pause background work in time' in issue_message(code)
        assert outcome['elapsed'] >= timeout
    elif case == 'user_cancel':
        assert type(error) is AdmissionCancelled, repr(error)
    else:
        assert type(error) is RecoveryRequired and error.args == (case,), repr(error)
        assert error.detail == DETAILS[case]
        assert issue_code(error, kind='backup') == case
        assert outcome['elapsed'] < 10, outcome
finally:
    cancel.set()
    thread.join(5)
    hold.stop.set()
    hold.thread.join(5)
assert not blocked_attempts()
print('retired and reopened')
"""


@pytest.mark.parametrize(
    "case",
    [
        "needs_user_save_discard",
        "speech_model_in_use",
        "runtime_work_not_settled",
        "user_cancel",
    ],
)
def test_app_refusal_and_a_real_admission_wait(tmp_path, case):
    """AC #1/#3/#4 at the seam: actionable ends at once, the rest time out."""
    _run(tmp_path, case, "refusal", script=_SCRIPT)


def test_only_actionable_refusals_are_published():
    cancel = threading.Event()
    with pause_refusals.refusable_pause(cancel) as wait:
        for code in ("runtime_work_not_settled", "admission_state_unavailable"):
            pause_refusals.refuse_pause(code, None)
        assert not cancel.is_set() and wait.code is None
        pause_refusals.refuse_pause("needs_user_save_discard", "Unsaved work: Notes.")
        pause_refusals.refuse_pause("speech_model_in_use", "later")
        # The first refusal is the one reported.
        assert cancel.is_set()
        assert (wait.code, wait.detail) == (
            "needs_user_save_discard",
            "Unsaved work: Notes.",
        )
    assert not pause_refusals._waits


def test_a_wait_left_before_the_refusal_is_not_cancelled():
    cancel = threading.Event()
    with pause_refusals.refusable_pause(cancel):
        pass
    pause_refusals.refuse_pause("needs_user_save_discard", "Unsaved work: Notes.")
    assert not cancel.is_set()


def test_without_a_cancel_event_nothing_is_registered():
    with pause_refusals.refusable_pause(None) as wait:
        assert wait is None and not pause_refusals._waits


def test_a_refusal_names_the_wait_even_if_its_deadline_passed_first():
    with pytest.raises(RecoveryRequired) as refused:
        with pause_refusals.refusable_pause(threading.Event()):
            pause_refusals.refuse_pause("speech_model_in_use", "busy")
            raise AdmissionTimeout("admission_timeout")
    assert refused.value.args == ("speech_model_in_use",)
    assert refused.value.detail == "busy"


def test_without_a_refusal_cancel_timeout_and_other_errors_pass_through():
    for error in (
        AdmissionCancelled("admission_cancelled"),
        AdmissionTimeout("admission_timeout"),
        OSError("disk"),
    ):
        with pytest.raises(type(error)):
            with pause_refusals.refusable_pause(threading.Event()):
                raise error
    cancel = threading.Event()
    with pytest.raises(OSError):
        with pause_refusals.refusable_pause(cancel):
            pause_refusals.refuse_pause(
                "needs_user_save_discard", "Unsaved work: Notes."
            )
            raise OSError("disk")


def test_the_timeout_copy_is_unchanged():
    """AC #3: a genuine background-work timeout keeps today's copy."""
    code = issue_code(AdmissionTimeout("admission_timeout"), kind="backup")
    assert code == "admission_timeout"
    assert issue_message(code) == (
        "The application could not pause background work in time. Review the "
        "recovery status, let active work finish, then retry."
    )


@pytest.mark.parametrize(
    ("code", "detail", "copy"),
    [
        (
            "needs_user_save_discard",
            "Unsaved work: Console composer.",
            "Save or discard it",
        ),
        (
            "speech_model_in_use",
            "A meeting is still transcribing; run Backup after it ends.",
            "could not pause a speech model in use",
        ),
    ],
)
def test_the_service_keeps_the_refusal_and_its_detail(tmp_path, code, detail, copy):
    service = RecoveryService(tmp_path.resolve() / "control")

    def refused(_operation, _cancel):
        raise pause_refusals.refused_pause(code, detail)

    try:
        operation = service._start("backup", refused)
        state = service.wait(operation, timeout=10)
    finally:
        service.close()
    assert state["state"] == "failed"
    assert tuple(state["issues"]) == (code,)
    assert state["result"]["pause_refusal"] == detail
    assert copy in issue_message(code)
    assert "could not pause background work in time" not in issue_message(code)


def test_unsaved_work_detail_names_only_save_or_discard_work_as_unsaved() -> None:
    from tldw_chatbook.Backup_Recovery.runtime_maintenance import (
        recovery_restart_notice,
        unsaved_work_detail,
    )
    from tldw_chatbook.Backup_Recovery.unsaved_editors import UnsavedEditor

    issues = (
        UnsavedEditor("Console drafts and attachments", "needs-user-save-discard"),
        UnsavedEditor("Console composer", "needs-user-save-discard"),
        # The RAG participant spells the same reason with underscores.
        UnsavedEditor("RAG definitions", "needs_user_save_discard"),
        UnsavedEditor("Console composer", "needs-user-save-discard"),
        # A probe that raised, or an unqualified source: maybe nothing to save.
        UnsavedEditor("Editor", "unknown-editor-state"),
        UnsavedEditor("Library prompts", "unknown"),
        UnsavedEditor("RAG definitions", "alternate_source_unqualified"),
        "unlabelled",
    )
    assert unsaved_work_detail(issues) == (
        "Unsaved work: Console drafts and attachments, Console composer, "
        "RAG definitions. Could not check for unsaved work in: Editor, "
        "Library prompts."
    )
    assert unsaved_work_detail((UnsavedEditor("Console", "unknown-editor-state"),)) == (
        "Could not check for unsaved work in: Console."
    )
    # Nothing to name: no detail, so the issue copy stands alone.
    assert unsaved_work_detail(("unlabelled",)) == ""
    # The recovery-restart notice asks to save or discard only when unsaved
    # work was found; with only unchecked owners it asks for a check.
    assert recovery_restart_notice(issues) == (
        "Save or discard unsaved work before continuing in recovery mode. "
        + unsaved_work_detail(issues)
    )
    assert recovery_restart_notice(
        (UnsavedEditor("Console composer", "needs-user-save-discard"),)
    ) == (
        "Save or discard unsaved work before continuing in recovery mode. "
        "Unsaved work: Console composer."
    )
    assert recovery_restart_notice((UnsavedEditor("Console", "unknown-editor-state"),)) == (
        "Check for unsaved work before continuing in recovery mode. "
        "Could not check for unsaved work in: Console."
    )
    assert recovery_restart_notice(("unlabelled",)) == (
        "Save or discard unsaved work before continuing in recovery mode."
    )
