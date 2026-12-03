"""Actual retained F9 copy, explicit later safety omissions and new recovery copy."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from Tests.Backup_Recovery.later_failure_diagnostics import record_failure
from Tests.Backup_Recovery.native_package import (
    native_package as native_package,  # noqa: PLC0414 - installed product fixture
)
from Tests.Backup_Recovery.restart_observation import _wait_while_busy
from Tests.Backup_Recovery.test_f9_replacement_workflow import (
    test_full_f9_replacement_after_explicit_safety_and_credential_review as _earn_replacement,
)

_LATER = r"""
from Tests.network_guard import install, blocked_attempts
install()
import asyncio
import json
import os
from pathlib import Path
import sys
import time
home = Path.home()
saved = json.loads((home / "probe-mapping.json").read_text())
previous = json.loads((home / "probe-result.json").read_text())
operation = previous["result"]["journal_operation_id"]
import keyring
from keyring.backends.null import Keyring
keyring.set_keyring(Keyring())
import tldw_chatbook
installed = Path(os.environ["TLDW_TEST_INSTALLED_PACKAGE"])
assert installed == Path(saved["package"])
assert Path(tldw_chatbook.__file__).resolve() == installed / "tldw_chatbook" / "__init__.py"
from textual.widgets import Button, Input, Checkbox, Static
from tldw_chatbook.Backup_Recovery.launcher import recovery_app
from Tests.Backup_Recovery.thread_diagnostics import _write

assert "tldw_chatbook.app" not in sys.modules
assert "tldw_chatbook.config" not in sys.modules

phase_times = []
def retain(checkpoint, **values):
    phase_times.append({"checkpoint": checkpoint, "monotonic_seconds": time.monotonic()})
    del phase_times[:-32]
    _write(home / "later-phase-timing.log", phase_times)
    record = {"checkpoint": checkpoint, "time": time.time(), **values}
    (home / "later-ui-probe-result.json").write_text(
        json.dumps(record, default=str)
    )
    with (home / "later-ui-checkpoints.jsonl").open("a") as output:
        output.write(json.dumps(record, default=str) + "\n")
    print(checkpoint, values, flush=True)

import psutil
_tree = psutil.Process()

def _tree_cpu_seconds():
    total = 0.0
    for member in (_tree, *_tree.children(recursive=True)):
        try:
            total += sum(member.cpu_times()[:2])
        except psutil.Error:
            pass  # a child that just exited
    return total

# TASK-43745: await done() (its truthy value), failing only on lack of
# progress. A fixed budget fails a loaded run that is only slow. This fails
# once the process tree spends under 5% of a CPU for `idle` seconds: a hang,
# since the product's work (native reviews, publication) burns CPU however
# loaded the host is, and this 30 ms poll and an idle Textual app stay below.
async def until(done, what, idle=60.0):
    still = window = time.monotonic()
    used = _tree_cpu_seconds()
    while True:
        result = done()
        if result:
            return result
        await asyncio.sleep(.03)
        now = time.monotonic()
        if now - window >= 1.0:
            spent = _tree_cpu_seconds()
            if spent - used > 0.05 * (now - window):
                still = now
            window, used = now, spent
        if now - still > idle:
            error = AssertionError(f"{what}: no progress for {idle:.0f}s")
            # TASK-43745 review: a thread stuck under to_thread would hold
            # asyncio.run's shutdown (up to 300s) and then interpreter exit,
            # so record the failure and leave now.
            from Tests.Backup_Recovery.later_failure_diagnostics import record_failure
            record_failure(home / "later-child-failure.json.log", error=error)
            # Not print(): inside app.run_test() Textual captures stdout, and
            # os._exit drops what it holds (review round 3).
            sys.__stderr__.write(f"later child stopped: {error}\n")
            sys.__stderr__.flush()
            os._exit(1)

# Any awaitable, bounded the same way (TASK-43745 review).
async def awaited(awaitable, what):
    task = asyncio.ensure_future(awaitable)
    await until(task.done, what)
    return await task

# recovery_service.wait without a wall-clock budget (TASK-43745).
async def settled(app, operation_id, what):
    def done():
        try:
            return app.recovery_service.wait(operation_id, timeout=0)
        except TimeoutError:
            return None
    return await until(done, what)

async def main():
    app = recovery_app("replacement_requested")
    async with app.run_test(size=(120, 42)) as pilot:
        screen = app.screen
        screen.query_one("#backup-open-copies", Button).focus()
        await pilot.press("enter")
        await until(lambda: list(screen.query(".backup-review-rollback")), "copy list")
        choices = [b for b in screen.query(".backup-review-rollback") if b.name == operation]
        assert len(choices) == 1 and not choices[0].disabled
        retain("verified_copy_listed", operation=operation)
        choices[0].focus()
        await pilot.press("enter")
        screen.query_one("#backup-later-target", Input).value = os.environ["TLDW_CONFIG_PATH"]
        screen.query_one("#backup-copy-password", Input).value = "test-only-new-safety-password"
        await pilot.pause()
        # Hold the first actual native preview result, then change the input.
        # The old result must be discarded rather than authorizing that new input.
        import threading
        from tldw_chatbook.Backup_Recovery import later_rollback
        original_preview=later_rollback.preview_rollback
        entered,release=threading.Event(),threading.Event()
        def held_preview(*args,**kwargs):
            result=original_preview(*args,**kwargs)
            entered.set()
            release.wait()  # main's finally always releases it
            return result
        later_rollback.preview_rollback=held_preview
        try:
            screen.query_one("#backup-later-review", Button).focus()
            await pilot.press("enter")
            # Linux measured 15.13s for inventory plus the first native preview.
            def first_review_entered():
                text = str(screen.query_one("#backup-later-preview", Static).render())
                if "refused" in text:
                    retain("first_review_refused", text=text)
                    raise AssertionError(text)
                return entered.is_set()
            await until(first_review_entered, "first native preview")
            screen.query_one('#backup-later-target',Input).value=os.environ['TLDW_CONFIG_PATH']+'.changed'
            await pilot.pause()
        finally:
            release.set()
            later_rollback.preview_rollback=original_preview
        await awaited(screen.workers.wait_for_complete(), "stale preview discard")
        assert screen._rollback_plan is None and screen.query_one('#backup-later-start',Button).disabled
        assert not screen._later_review_codes_seen
        retain('stale_native_preview_discarded')
        screen.query_one('#backup-later-target',Input).value=os.environ['TLDW_CONFIG_PATH']
        screen.query_one('#backup-copy-password',Input).value='test-only-new-safety-password'
        await pilot.pause()
        screen.query_one("#backup-later-review", Button).focus()
        await pilot.press("enter")
        def reviewed():
            text = str(screen.query_one("#backup-later-preview", Static).render())
            if "refused" in text:
                state = app.recovery_service.current()
                retain("review_refused", text=text,
                       state={key: state[key] for key in ("state", "phase", "issues", "review_issues")})
                raise AssertionError(text)
            return not screen.query_one("#backup-later-start", Button).disabled
        await until(reviewed, "later review")
        assert screen._rollback_plan is not None
        retain("later_rollback_reviewed")
        screen.query_one("#backup-copy-password", Input).value = "test-only-new-safety-password"
        screen.query_one("#backup-safety-password", Input).value = "test-only-later-safety-password"
        screen.query_one("#backup-safety-confirm", Input).value = "test-only-later-safety-password"
        screen.query_one("#backup-later-confirm", Checkbox).value = True
        await pilot.pause()
        previous_operation = app.recovery_service.current()["operation_id"]
        screen.query_one("#backup-later-start", Button).focus()
        await pilot.press("enter")
        await pilot.pause()
        await awaited(asyncio.gather(*(worker.wait() for worker in list(app.workers) if worker.group == "backup-later-start")), "later start worker")
        current = app.recovery_service.current()
        assert current["kind"] == "later_rollback" and current["operation_id"] != previous_operation, dict(current)
        state = await settled(app, current["operation_id"], "first later rollback")
        retain("later_rollback_terminal",
               state={key: state[key] for key in ("state", "phase", "issues", "review_issues")}, result=dict(state["result"]))
        assert state['state']=='recovery_required',dict(state)
        expected=tuple(state['review_issues'])
        assert expected and all(code.startswith('credential_') for code in expected)
        await until(lambda: len(list(screen.query('.backup-acknowledge-later-credential')))==len(expected), "omission boxes")
        boxes=list(screen.query('.backup-acknowledge-later-credential'))
        assert {box.name for box in boxes}==set(expected) and not any(box.value for box in boxes)
        retain('later_omissions_visible_unchecked',count=len(boxes))
        await until(lambda: list(screen.query('.backup-recover-abort')), "abort button")
        screen.query_one('.backup-recover-abort',Button).focus()
        await pilot.press('enter')
        aborted=await settled(app, app.recovery_service.current()['operation_id'], "abort")
        assert aborted['result']['aborted'],dict(aborted)
        retain('later_aborted_untouched')
        for box in boxes:box.value=True
        screen.query_one('#backup-copy-password',Input).value='test-only-new-safety-password'
        await pilot.pause()
        assert screen._rollback_plan is None
        screen.query_one('#backup-later-review',Button).focus()
        await pilot.press('enter')
        def omissions_reviewed():
            text=str(screen.query_one('#backup-later-preview',Static).render())
            assert 'refused' not in text,text
            return not screen.query_one('#backup-later-start',Button).disabled
        await until(omissions_reviewed, "omission review")
        assert set(screen._rollback_plan.acknowledged_credential_issues)==set(expected)
        retain('omissions_reviewed')
        reviewed=screen._rollback_plan
        boxes[0].value=False
        await pilot.pause()
        assert screen._rollback_plan is None and not screen.query_one('#backup-later-confirm',Checkbox).value
        assert set(reviewed.acknowledged_credential_issues)==set(expected)
        boxes[0].value=True
        screen.query_one('#backup-copy-password',Input).value='test-only-new-safety-password'
        await pilot.pause()
        screen.query_one('#backup-later-review',Button).focus()
        await pilot.press('enter')
        await until(lambda: not screen.query_one('#backup-later-start',Button).disabled, "changed acknowledgement review")
        assert set(screen._rollback_plan.acknowledged_credential_issues)==set(expected)
        retain('changed_acknowledgement_reviewed_again')
        before_confirm=app.recovery_service.current()['operation_id']
        screen.query_one('#backup-later-start',Button).focus()
        await pilot.press('enter')
        assert app.recovery_service.current()['operation_id']==before_confirm
        screen.query_one('#backup-copy-password',Input).value='test-only-new-safety-password'
        screen.query_one('#backup-safety-password',Input).value='test-only-later-safety-password'
        screen.query_one('#backup-safety-confirm',Input).value='test-only-later-safety-password'
        screen.query_one('#backup-later-confirm',Checkbox).value=True
        await pilot.pause()
        # Textual ignores a repeated Enter while the prior refusal is still active.
        await until(lambda: not screen.query_one('#backup-later-start',Button).has_class('-active'), "press release")
        screen.query_one('#backup-later-start',Button).focus()
        await pilot.press('enter')
        await until(lambda: app.recovery_service.current()['operation_id']!=before_confirm, "accepted later rollback")
        accepted=app.recovery_service.current()
        assert accepted['kind']=='later_rollback',dict(accepted)
        # Native Linux measured 77s for this full publication/validation wait.
        state=await settled(app, accepted['operation_id'], "later rollback publication")
        retain('later_rollback_complete',state=state['state'],result=dict(state['result']))
        assert state['state']=='succeeded' and state['result']['restoration_validated'],dict(state)
        retain('later_copy_catalog_begin')
        copies=await awaited(asyncio.to_thread(app.recovery_service.recovery_copies), "recovery copy catalog")
        retain('later_copy_catalog_complete')
        assert any(row.operation_id==state['result']['journal_operation_id'] and row.status=='verified' for row in copies)
        assert any(row.operation_id==operation and row.status=='verified' for row in copies)
        new_copy=state['result']['journal_operation_id']
        await until(lambda: [b for b in screen.query('.backup-review-rollback') if b.name==new_copy], "new copy listed")
        next_copy=next(b for b in screen.query('.backup-review-rollback') if b.name==new_copy)
        retain('next_copy_selection_begin')
        next_copy.focus();await pilot.press('enter')
        retain('next_copy_selection_complete')
        assert screen._rollback_copy_id==new_copy and screen._rollback_plan is None
        assert not screen._later_review_codes_seen and not any(box.value for box in boxes)
        retain('new_safety_copy_inspection_begin')
        inspected=app.recovery_service.start_copy_inspection(new_copy,password=b'test-only-later-safety-password')
        checked=await settled(app, inspected, "new copy inspection")
        retain('new_safety_copy_inspection_complete')
        assert checked['state']=='succeeded' and checked['result']['archive_verified'],dict(checked)
        from tldw_chatbook.Backup_Recovery.archive_reader import verify_sealed
        assert verify_sealed(app.recovery_service.inspection(inspected)).credential_policy=='rollback'
        retain('later_body_complete')
    retain('later_app_closed')
    assert not blocked_attempts(), blocked_attempts()

try:
    from contextlib import ExitStack
    from Tests.Backup_Recovery.thread_diagnostics import observe_threads, stop_observer
    from Tests.Backup_Recovery.admission_diagnostics import observe_admission
    with ExitStack() as diagnostics:
        diagnostics.callback(stop_observer, observe_threads(home / "later-stacks.log", interval=10))
        diagnostics.callback(stop_observer, observe_admission(home / "later-admission-timing.log", native_calls=False))
        retain('later_child_begin')
        asyncio.run(main())
        retain('later_loop_closed')
except BaseException as error:
    from Tests.Backup_Recovery.later_failure_diagnostics import record_failure
    record_failure(home / "later-child-failure.json.log", error=error)
    raise
assert not blocked_attempts(), blocked_attempts()
"""


# Bounds the test body only (``func_only``: the module-scoped ``native_package``
# fixture's wheel install is not charged to it): the serial seed (110s) and
# replacement (150s), which keep their own budgets, and the later child, which
# has none of its own (TASK-43745): it fails a hang itself, and the parent
# stops it 30s before this limit. Windows retains the native runner's 2400s.
_LIMIT = 2400 if sys.platform == "win32" else 600


@pytest.mark.timeout(_LIMIT, func_only=True)
def test_f9_later_rollback_requires_explicit_credential_review(
    tmp_path, native_package, *, default_profile=False
):
    started = time.monotonic()
    _earn_replacement(tmp_path, native_package, default_profile=default_profile)
    selector = (
        tmp_path / "home" / ".config" / "tldw_cli" / "config.toml"
        if default_profile else tmp_path / "config" / "config.toml"
    )
    test_root = Path(__file__).resolve().parents[2]
    environment = dict(
        os.environ,
        HOME=str(tmp_path / "home"),
        USERPROFILE=str(tmp_path / "home"),
        XDG_CONFIG_HOME=str(tmp_path / "config"),
        XDG_DATA_HOME=str(tmp_path / "data"),
        TLDW_CONFIG_PATH=str(selector),
        TLDW_TEST_MODE="1",
        TLDW_DISABLE_CONFIG_WATCH="1",
        PYTHONNOUSERSITE="1",
        PYTHONPATH=os.pathsep.join((str(native_package), str(test_root))),
        TLDW_TEST_INSTALLED_PACKAGE=str(native_package),
    )
    log = tmp_path / "later-child.log"
    try:
        with log.open("w") as output:
            process = subprocess.Popen(
                [sys.executable, "-c", _LATER],
                cwd=tmp_path,
                env=environment,
                stdout=output,
                stderr=output,
            )
            # Four native reviews, two execution attempts, Abort, and readback
            # (Linux measured 189s). TASK-43745: the child's own waits fail a
            # hang (no CPU progress for 60s) and exit at once. The parent's
            # idle kill seldom fires, because the child's observer threads
            # wake every 10s, so its bound is what is left of the test body's
            # limit less 30s; a child stopped there fails with its log.
            returncode = _wait_while_busy(
                process,
                idle=60,
                timeout=max(1.0, _LIMIT - 30 - (time.monotonic() - started)),
            )
    except subprocess.TimeoutExpired as error:
        record_failure(tmp_path / "later-parent-failure.json.log", error=error)
        pytest.fail(f"later child stopped: {error}\n{log.read_text()[-10000:]}")
    except BaseException as error:
        record_failure(tmp_path / "later-parent-failure.json.log", error=error)
        raise
    if returncode != 0:
        record_failure(tmp_path / "later-parent-failure.json.log", returncode=returncode)
    assert returncode == 0, log.read_text()[-10000:]


def test_rollback_preview_transport_preserves_nonsecret_review(tmp_path, monkeypatch):
    """Component transport check; the full UI case supplies native omission proof."""
    from tldw_chatbook.Backup_Recovery import later_rollback
    from tldw_chatbook.Backup_Recovery.capture import CaptureReviewRequired
    from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

    issues = ("credential_format_unreadable", "credential_missing:test-slot")

    def require_review(*args, **kwargs):
        raise CaptureReviewRequired(issues)

    monkeypatch.setattr(later_rollback, "preview_rollback", require_review)
    service = RecoveryService(tmp_path / "control")
    try:
        with pytest.raises(CaptureReviewRequired) as refusal:
            service.preview_rollback(
                "test-copy", old_password=b"test-only", target=None
            )
        assert refusal.value.issues == issues
        assert service.current()["review_issues"] == issues
    finally:
        service.close()
