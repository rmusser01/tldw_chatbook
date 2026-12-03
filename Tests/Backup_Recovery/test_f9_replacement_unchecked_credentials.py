"""Actual F9 Replace when Review could not check credentials: abort, reopen.

TASK-34100.16.1.3 review round r1 (F4, TE-3). Review restore now runs the
safety copy's credential pass, so the main F9 workflow
(``test_f9_replacement_workflow.py``) acknowledges the omissions at Review and
its replacement validates. That flip removed the only native leg of the
fallback: when Review's pass cannot run, Review says "Credentials could not be
checked before replacement", the safety copy's own check stops the run after
its journal (``recovery_required``), and **Abort untouched replacement** is
the user's way out, after which the ordinary profile must reopen normally.

This keeps that leg in the real app (installed package, actual F9 restart into
recovery mode, actual controls). The one stand-in is the cause: the
Review-time pass is made to raise, the way an undiscoverable profile makes it
raise, because a profile the pass cannot discover is one Replace cannot plan
either.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from Tests.Backup_Recovery.native_package import (
    native_package as native_package,  # noqa: PLC0414 - installed product fixture
)
from Tests.Backup_Recovery.restart_observation import wait_for_restart
from Tests.Backup_Recovery.test_f9_replacement_workflow import (
    _MINIMAL_DRIVER,
    _NORMAL,
    _SEED,
)
from Tests.Backup_Recovery.test_home_citation_retirement import _run

_PATCH_AT = " print('FRESH_HEADLESS_ENTERED',flush=True)\n"
_PATCH = r"""
 # The Review-time credential pass cannot run (the stand-in for a profile it
 # cannot discover); everything else is the installed product.
 from tldw_chatbook.Backup_Recovery import credential_review
 def unchecked(*args,**kwargs):raise ValueError('rollback_inventory_incomplete')
 credential_review.review_rollback_credentials=unchecked
"""
_TAIL_FROM = "   # TASK-34100.16.1.3: Review runs the safety copy's credential pass."
_TAIL_TO = "  assert not blocked_attempts(),blocked_attempts()\n"
_ABORT_TAIL = r"""   screen.query_one('#backup-review-restore',Button).focus();await pilot.press('enter')
   async with asyncio.timeout(180 if sys.platform=='win32' else 25):
    while screen._restore_plan is None or screen.query_one('#backup-start-restore',Button).disabled:
     text=str(screen.query_one('#backup-restore-preview',Static).render())
     if 'refused' in text:
      print('CONCRETE_SAFETY_REVIEW_BLOCKER',text,flush=True)
      (Path.home()/'probe-result.json').write_text(json.dumps({'checkpoint':'safety_review','refusal':text}))
      return
     await asyncio.sleep(.03)
   assert set(screen._restore_plan.safety_scope)==safety_keys
   text=str(screen.query_one('#backup-restore-preview',Static).render())
   # Review says it could not check, and holds nothing.
   assert 'Credentials could not be checked before replacement' in text,text
   assert not list(screen.query('.backup-acknowledge-restore-credential'))
   control=app.recovery_service.control_root
   assert not (control.exists() and list(control.glob('operation-*'))),'Review wrote a journal'
   print('UNCHECKED_REPLACEMENT_REVIEWED',flush=True)
   previous_operation=app.recovery_service.current()['operation_id']
   screen.query_one('#backup-start-restore',Button).focus();await pilot.press('enter')
   async with asyncio.timeout(300 if sys.platform=='win32' else 55):
    await pilot.pause()
    await asyncio.gather(*(worker.wait() for worker in list(app.workers) if worker.group=='backup-restore-start'))
    current=app.recovery_service.current()
    if current['kind']!='restore' or current['operation_id']==previous_operation:
     text=str(screen.query_one('#backup-message',Static).render())
     print('CONCRETE_UI_START_BLOCKER',text,flush=True)
     (Path.home()/'probe-result.json').write_text(json.dumps({'checkpoint':'start','refusal':text}))
     return
    state=await asyncio.to_thread(app.recovery_service.wait,current['operation_id'],timeout=300 if sys.platform=='win32' else 55)
   print('UNCHECKED_REPLACEMENT_TERMINAL',dict(state),flush=True)
   # The safety copy's own check is the backstop: after its journal.
   assert state['state']=='recovery_required',dict(state)
   expected=tuple(state['review_issues'])
   assert expected and all(code.startswith('credential_') for code in expected)
   async with asyncio.timeout(60 if sys.platform=='win32' else 10):
    while len(list(screen.query('.backup-acknowledge-restore-credential')))!=len(expected):await asyncio.sleep(.03)
   boxes=list(screen.query('.backup-acknowledge-restore-credential'))
   assert {box.name for box in boxes}==set(expected) and not any(box.value for box in boxes)
   print('OMISSIONS_VISIBLE_UNCHECKED',len(boxes),flush=True)
   screen.query_one('#backup-open-copies',Button).focus();await pilot.press('enter')
   async with asyncio.timeout(90 if sys.platform=='win32' else 15):
    while not list(screen.query('.backup-recover-abort')):await asyncio.sleep(.03)
   screen.query_one('.backup-recover-abort',Button).focus();await pilot.press('enter')
   aborted=await asyncio.to_thread(app.recovery_service.wait,app.recovery_service.current()['operation_id'],timeout=90 if sys.platform=='win32' else 20)
   assert aborted['result']['aborted'],dict(aborted)
   print('ACTUAL_ABORTED_UNTOUCHED',flush=True)
   from Tests.Backup_Recovery.test_f9_replacement_workflow import assert_ordinary_profile_reopens
   await asyncio.to_thread(assert_ordinary_profile_reopens,Path.home(),Path(saved['package']),Path(screen.query_one('#backup-target-config',Input).value),'abort')
   print('ORDINARY_PROFILE_REOPENED',flush=True)
   (Path.home()/'probe-result.json').write_text(json.dumps({'checkpoint':'aborted','review_issues':list(expected)}))
"""


def _driver() -> str:
    """F9's own driver up to its credential review, then the abort leg."""
    driver = _MINIMAL_DRIVER
    for anchor in (_PATCH_AT, _TAIL_FROM, _TAIL_TO):
        if driver.count(anchor) != 1:
            raise ValueError("f9_driver_anchor_changed: " + anchor.strip())
    driver = driver.replace(_PATCH_AT, _PATCH_AT + _PATCH)
    head, rest = driver.split(_TAIL_FROM)
    _, end = rest.split(_TAIL_TO)
    return head + _ABORT_TAIL + _TAIL_TO + end


def test_f9_replacement_aborts_untouched_when_review_could_not_check_credentials(
    tmp_path: Path, native_package: Path
):
    selector = tmp_path / "config" / "config.toml"
    _run(
        tmp_path,
        "service",
        "backup",
        script=_SEED,
        timeout=480 if sys.platform == "win32" else 110,
        installed_package=native_package,
    )
    test_root = Path(__file__).resolve().parents[2]
    env = dict(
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
        TLDW_TEST_ROOT=str(test_root),
    )
    log = tmp_path / "f9-unchecked-child.log"
    deadline = time.monotonic() + (600 if sys.platform == "win32" else 150)
    with log.open("w") as output:
        result = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-c",
             "DRIVER=" + repr(_driver()) + "\n" + _NORMAL],
            cwd=tmp_path,
            env=env,
            stdout=output,
            stderr=output,
            text=True,
            timeout=max(0, deadline - time.monotonic()),
            check=False,
        )
        if sys.platform == "win32" and result.returncode == 0:
            fresh_code = wait_for_restart(
                tmp_path / "home" / "restart-process.json", deadline
            )
            assert fresh_code in (None, 0), log.read_text()[-8000:]
    assert result.returncode == 0, log.read_text()[-8000:]
    state = json.loads((tmp_path / "home" / "probe-result.json").read_text())
    assert state.get("checkpoint") == "aborted", state
    assert "ORDINARY_PROFILE_REOPENED" in log.read_text(), log.read_text()[-8000:]
