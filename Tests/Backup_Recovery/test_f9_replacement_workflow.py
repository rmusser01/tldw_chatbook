"""Actual F9 shutdown, fresh recovery, explicit safety review and replacement."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from textwrap import indent

import pytest

from Tests.Backup_Recovery.native_package import (
    native_package as native_package,  # noqa: PLC0414 - installed product fixture
)
from Tests.Backup_Recovery.progress_wait import IDLE, with_progress_wait
from Tests.Backup_Recovery.restart_observation import _wait_while_busy, wait_for_restart
from Tests.Backup_Recovery.test_home_citation_retirement import _run

_ORDINARY_REOPEN_SOURCE = r"""
import asyncio,os,sys,time
from pathlib import Path
from Tests.network_guard import install,blocked_attempts
install()
for name in ('sounddevice','pyaudio'):sys.modules[name]=None
import keyring
from keyring.backends.null import Keyring
keyring.set_keyring(Keyring())
import tldw_chatbook
assert Path(tldw_chatbook.__file__).resolve()==Path(os.environ['TLDW_TEST_INSTALLED_PACKAGE'])/'tldw_chatbook'/'__init__.py'
from textual.app import App
print('ORDINARY_CLI_IMPORT',flush=True)
from tldw_chatbook.cli import main_cli_runner
#PROGRESS_WAIT#
async def mounted(app):
 print('ORDINARY_APP_CONSTRUCTED',flush=True)
 async with app.run_test(size=(120,42)) as pilot:
  await until(lambda:app._ui_ready,'ordinary app ready')
  print('ORDINARY_APP_MOUNTED',flush=True)
  note=app.chachanotes_db.get_note_by_title('Before backup')
  assert note and note['content']=='Captured native value.'
  assert app._initial_screen_pushed and app._ui_ready
  print('ORDINARY_SAVED_NOTE_READ',flush=True)
 assert not blocked_attempts(),blocked_attempts()
def headless(app,*args,**kwargs):return asyncio.run(mounted(app))
App.run=headless
sys.argv=['tldw-cli']
main_cli_runner()
print('ORDINARY_REOPEN_COMPLETE',flush=True)
"""
_ORDINARY_REOPEN = with_progress_wait(
    _ORDINARY_REOPEN_SOURCE, "ordinary-reopen-failure.json.log"
)

# TASK-43760: the children fail on lack of progress (progress_wait.py), and
# their parents on no CPU use in the child's process tree, not on fixed
# wall-clock budgets. This bounds the test body only (``func_only``: the
# module-scoped ``native_package`` wheel install is not charged to it). The
# parents stop a child 30 s before it, so a stuck child fails with its log, not
# pytest-timeout's dump. It is a backstop, not the hang test: a run of the later
# node at load 70 (30 busy loops added) spent 283 s in the replacement and then
# passed 290 s into the later child, burning CPU throughout, so 600 s failed a
# healthy run. 1000 s is under the 1200 s cap of the step that runs the later
# node (backup-recovery-binding-dev), so pytest usually ends a CPU-burning hang
# before Actions does; the node can start minutes into that step (eight other
# files run first at -n 4, and this mark does not charge the wheel install), so
# a hang that starts late can still hit the cap. Windows retains the native
# runner's 2400 s.
_LIMIT = 2400 if sys.platform == "win32" else 1000
_IDLE = IDLE


def _observed_ordinary_reopen(script: str) -> str:
    """Observe only fixed phases and frame metadata in the ordinary child."""
    prefix = r'''
import os,time
from pathlib import Path
from Tests.Backup_Recovery.thread_diagnostics import observe_threads,_error_metadata,_write
_started=time.monotonic()
_log_prefix=Path(os.environ["TLDW_TEST_REOPEN_LOG"])
_records=[]
_failed=False
def _emit(name,records):
 try:_write(_log_prefix.with_name(_log_prefix.name+"-"+name),records)
 except OSError:pass

def _phase(name):
 _records.append({'phase':name,'elapsed_seconds':round(time.monotonic()-_started,6)})
 del _records[:-16]
 _emit('ordinary-reopen-phases.json.log',_records)
_stop=observe_threads(_log_prefix.with_name(_log_prefix.name+'-stacks.log'),interval=10)
'''
    for marker in (
        "ORDINARY_CLI_IMPORT", "ORDINARY_APP_CONSTRUCTED",
        "ORDINARY_APP_MOUNTED", "ORDINARY_SAVED_NOTE_READ",
        "ORDINARY_REOPEN_COMPLETE",
    ):
        before = f"print('{marker}',flush=True)"
        if script.count(before) != 1:
            raise ValueError("ordinary_reopen_diagnostic_boundary_changed")
        script = script.replace(before, f"_phase('{marker}');{before}")
    return prefix + "\ntry:\n _phase('child_entry')\n" + indent(script, " ") + r'''
except BaseException as error:
 _failed=True
 _emit('ordinary-reopen-error.json.log',[_error_metadata(error)])
 raise
finally:
 try:_stop()
 except (OSError,RuntimeError):
  if not _failed:raise
'''


def assert_ordinary_profile_reopens(
    home: Path, package: Path, selector: Path, checkpoint: str, deadline: float = _LIMIT - 30
):
    """Exercise ordinary CLI admission, actual mount, and captured-note readback."""
    environment = dict(
        os.environ,
        HOME=str(home),
        USERPROFILE=str(home),
        TLDW_CONFIG_PATH=str(selector),
        TLDW_TEST_MODE="1",
        TLDW_DISABLE_CONFIG_WATCH="1",
        PYTHONNOUSERSITE="1",
        PYTHONPATH=os.pathsep.join((str(package), str(Path(__file__).resolve().parents[2]))),
        TLDW_TEST_INSTALLED_PACKAGE=str(package),
        TLDW_TEST_REOPEN_LOG=str(home / f"ordinary-reopen-{checkpoint}"),
    )
    if selector == home / ".config" / "tldw_cli" / "config.toml":
        environment.pop("TLDW_CONFIG_PATH")
    log = home / f"ordinary-reopen-{checkpoint}.log"
    with log.open("w") as output:
        process = subprocess.Popen(
            [sys.executable, "-X", "faulthandler", "-c", _observed_ordinary_reopen(_ORDINARY_REOPEN)],
            cwd=home,
            env=environment,
            stdout=output,
            stderr=output,
            text=True,
        )
        # TASK-43760: a hang (no CPU use in the child's tree), not a fixed
        # allowance; the child's own waits fail it first.
        try:
            returncode = _wait_while_busy(process, idle=_IDLE, timeout=deadline)
        except subprocess.TimeoutExpired as error:
            pytest.fail(f"ordinary reopen stopped: {error}\n{log.read_text()[-10000:]}")
    assert returncode == 0, log.read_text()[-10000:]
    assert "ORDINARY_REOPEN_COMPLETE" in log.read_text()

# The seed uses real native stores and proves public Complete capture, captured
# note bytes, and resumed ordinary writes before archive packaging.
_SEED_SOURCE = r"""
import asyncio,json,os,sqlite3,sys,threading,time
from contextlib import closing
from pathlib import Path
from Tests.network_guard import install,blocked_attempts
install()
for name in ('sounddevice','pyaudio'):sys.modules[name]=None
import keyring
from keyring.backends.null import Keyring
keyring.set_keyring(Keyring())
import tldw_chatbook
installed=Path(os.environ['TLDW_TEST_INSTALLED_PACKAGE'])
assert Path(tldw_chatbook.__file__).resolve()==installed/'tldw_chatbook'/'__init__.py'
selector=Path(os.environ['TLDW_CONFIG_PATH']);selector.write_text('[general]\nusers_name="default_user"\ndefault_tab="settings"\n[first_run]\nsetup_completed=true\n[splash_screen]\nenabled=false\n');selector.chmod(0o600)
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService,default_control_root
from tldw_chatbook.Backup_Recovery.runtime_maintenance import monitor_app
from tldw_chatbook.Backup_Recovery import archive_writer,archive_reader,storage_admission
from tldw_chatbook.Backup_Recovery.limits import ArchiveLimits
def inventory_diagnostic(inventory):
 blocking=sorted((item.owner,item.logical_id,item.status,item.dependencies,item.metadata.relative_path if item.metadata else None) for item in inventory.items if item.status in {'unsupported','unavailable','missing_required'})
 observed=[]
 for item in inventory.items:
  if item.path is None or item.status in {'unused','intentionally_excluded','intentionally_deleted'}:continue
  try:observed.append((item,item.path.resolve(strict=True)))
  except (OSError,RuntimeError):continue
 ancestor_pairs=sorted((parent.owner,parent.logical_id,child.owner,child.logical_id) for child,child_path in observed for parent,parent_path in observed if parent_path in child_path.parents and parent.owner!=child.owner)
 return {'issues':inventory.issues,'blocking':blocking,'ancestor_pairs':ancestor_pairs}
from Tests.Backup_Recovery.thread_diagnostics import observe_threads,observe_recovery_failures
from Tests.Backup_Recovery.admission_diagnostics import observe_admission
from Tests.Backup_Recovery.loop_diagnostics import observe_loop_profile
#PROGRESS_WAIT#
async def main():
 home=Path.home()
 stop_diagnostics=observe_threads(home/'seed-stacks.log',interval=60)
 stop_failures=observe_recovery_failures(home/'recovery-failures.log')
 stop_timing=observe_admission(home/'admission-timing.log',native_calls=False)
 app=TldwCli();selector=Path(os.environ['TLDW_CONFIG_PATH'])
 service=RecoveryService(default_control_root())
 from Tests.Backup_Recovery.test_restore_plan import sealed
 warm=sealed(home)
 inspected=service.start_inspection(warm.path,password=None)
 assert (await settled(service,inspected,'warm inspection'))['state']=='succeeded'
 entered,release=threading.Event(),threading.Event()
 writer=archive_writer.write_archive
 def held_writer(*args,**kwargs):
  entered.set();release.wait();return writer(*args,**kwargs)  # main's finally always releases
 archive_writer.write_archive=held_writer
 monitoring=asyncio.create_task(monitor_app(app))
 stop_loop=lambda:None
 try:
  note=app.chachanotes_db.add_note('Before backup','Captured native value.')
  options={'staging_parent':home}
  destination=home/'service.tldw-backup.zip'
  details=await asyncio.to_thread(service.preview_backup_details,(selector,),options=options,destination=destination)
  preview=details['inventory']
  assert details['capacity'] and all(row['sufficient'] for row in details['capacity'])
  assert preview.complete,inventory_diagnostic(preview)
  operation=service.start_backup((selector,),preview.scope_digest,destination,options=options,password=None)
  stop_loop=observe_loop_profile(home/'seed-loop-profile.log')
  def writing():
   assert service.status(operation)['state']=='running',dict(service.status(operation))
   return entered.is_set()
  await until(writing,'backup packaging')
  assert service.status(operation)['phase']=='packaging' and not destination.exists()
  await until(lambda:storage_admission._pause is None and app._backup_runtime_maintenance is None,'storage pause release')
  assert storage_admission._pause is None
  after=app.chachanotes_db.add_note('After capture','Ordinary writer resumed.')
  release.set()
  result=await settled(service,operation,'backup result')
  assert result['state']=='succeeded' and result['phase']=='archive_verified',dict(result)
  assert result['result']['complete'] and result['result']['path']==str(destination)
  assert not result['result'].get('restoration_validated',False)
  acquired=archive_reader.acquire(destination,home/'readback',ArchiveLimits(),None,threading.Event())
  manifest=json.loads(acquired.manifest_bytes)
  member=next(row for row in manifest['files'] if row['owner_id']=='db.chachanotes.primary')
  import zipfile
  payload=home/'readback.sqlite'
  with zipfile.ZipFile(acquired.path) as archive:payload.write_bytes(archive.read(member['payload']))
  with closing(sqlite3.connect(payload)) as db:
   assert db.execute('SELECT content FROM notes WHERE id=?',(note,)).fetchone()[0]=='Captured native value.'
   assert db.execute('SELECT 1 FROM notes WHERE id=?',(after,)).fetchone() is None
  assert not blocked_attempts()
 finally:
  stop_loop()
  release.set();archive_writer.write_archive=writer
  await asyncio.to_thread(service.close)
  monitoring.cancel();await asyncio.gather(monitoring,return_exceptions=True)
  await app._shutdown_app_owned_lifecycles();await app.tts_service.close();await app.tts_service.wait_closed()
  stop_timing();stop_diagnostics();stop_failures()
asyncio.run(main())
print('retired and reopened')
"""
_SEED = with_progress_wait(_SEED_SOURCE, "seed-failure.json.log")

# This terminal driver runs before the fixed production fresh-process entry.
# It chooses only displayed controls; all plans and native effects are real.
_MINIMAL_DRIVER_SOURCE = r"""
import faulthandler
faulthandler.enable()
print('FRESH_DRIVER_STARTED',flush=True)
import asyncio,json,os,sys,time
from pathlib import Path
if sys.platform=='win32':
 import psutil
 process=psutil.Process()
 receipt=Path.home()/'restart-process.json'
 pending=receipt.with_suffix('.tmp')
 pending.write_text(json.dumps({'pid':process.pid,'create_time':process.create_time()}))
 pending.replace(receipt)
saved=json.loads((Path.home()/'probe-mapping.json').read_text())
sys.path.append(saved['test_root'])
from Tests.Backup_Recovery.thread_diagnostics import observe_threads
stop_stacks=observe_threads(Path.home()/'fresh-stacks.log',interval=30)
from Tests.network_guard import install,blocked_attempts
install()
import keyring
from keyring.backends.null import Keyring
keyring.set_keyring(Keyring())
import tldw_chatbook
assert Path(tldw_chatbook.__file__).resolve()==Path(saved['package'])/'tldw_chatbook'/'__init__.py'
from textual.app import App
from textual.widgets import Input,Button,Select,Static
assert 'tldw_chatbook.app' not in sys.modules
assert 'tldw_chatbook.config' not in sys.modules
#PROGRESS_WAIT#
print('FRESH_MINIMAL_ENTRY',flush=True)
def headless(app,*args,**kwargs):
 print('FRESH_HEADLESS_ENTERED',flush=True)
 from contextlib import ExitStack
 from Tests.Backup_Recovery.thread_diagnostics import observe_recovery_failures,observe_inventory_failures,observe_finalization_failures
 from Tests.Backup_Recovery.loop_diagnostics import observe_loop_profile
 diagnostics=ExitStack()
 diagnostics.callback(observe_recovery_failures(Path.home()/'fresh-recovery-failures.log'))
 diagnostics.callback(observe_inventory_failures(Path.home()/'fresh-inventory-failures.log'))
 diagnostics.callback(observe_finalization_failures(Path.home()/'fresh-finalization-failures.log'))
 stop_loop=None
 async def mounted():
  nonlocal stop_loop
  stop_loop=observe_loop_profile(Path.home()/'fresh-loop-profile.log')
  print('FRESH_MOUNT_BEGIN',flush=True)
  async with app.run_test(size=(120,42)) as pilot:
   screen=app.screen
   assert screen._inspection_id is None and screen._restore_plan is None
   assert screen.query_one('#backup-restore-mode',Select).value=='replace'
   print('FRESH_MINIMAL_NO_INSPECTION',flush=True)
   screen.query_one('#backup-inspect',Button).focus();await pilot.press('enter')
   await until(lambda:screen.query_one('#backup-restore-form').display,'archive inspection')
   print('FRESH_ARCHIVE_INSPECTED',flush=True)
   for index,slot in enumerate(screen._inspection_summary['destination_slots']):
    if slot['kind']=='external_root':
     screen.query_one(f'#backup-root-{index}',Input).value=saved['mapping'][slot['logical_id']]
   assert screen.query_one('#backup-profile-name-0',Input).disabled
   if screen._inspection_summary['setup_destination_required']:
    setup_parent=Path.home()/'files-needing-setup'
    setup_parent.mkdir(mode=0o700,exist_ok=True)
    screen.query_one('#backup-setup-parent',Input).value=str(setup_parent)
   screen.query_one('#backup-rollback-password',Input).value='test-only-new-safety-password'
   screen.query_one('#backup-rollback-confirm',Input).value='test-only-new-safety-password'
   await pilot.pause()
   screen.query_one('#backup-review-restore',Button).focus();await pilot.press('enter')
   await until(lambda:screen._restore_plan is not None or 'refused' in str(screen.query_one('#backup-restore-preview',Static).render()),'restore review')
   if screen._restore_plan is None:
    text=str(screen.query_one('#backup-restore-preview',Static).render())
    print('CONCRETE_UI_REVIEW_BLOCKER',text,flush=True)
    (Path.home()/'probe-result.json').write_text(json.dumps({'checkpoint':'preview','refusal':text}))
    return
   current_plan=screen._restore_plan
   safety_keys={item.logical_id for item in current_plan.target.items if item.owner in {'persona.assets','persona.visual_identity_builtin'} and item.status in {'included','included_directory'} and (item.logical_id,item.path) in current_plan.preserve}
   print('CURRENT_PERSONA_SAFETY',sorted({(item.owner,item.status,(item.logical_id,item.path) in current_plan.preserve) for item in current_plan.target.items if item.owner in {'persona.assets','persona.visual_identity_builtin'}}),flush=True)
   boxes=list(screen.query('.backup-safety-member'))
   by_key={box.name:box for box in boxes}
   assert safety_keys <= by_key.keys(),safety_keys-by_key.keys()
   assert not any(box.value for box in boxes)
   if safety_keys:
    assert screen._restore_availability==(False,'rollback_dependency_selection_required')
    assert screen.query_one('#backup-start-restore',Button).disabled
    screen.query_one('#backup-select-required-safety',Button).focus();await pilot.press('enter')
   await pilot.pause()
   assert {box.name for box in boxes if box.value}==safety_keys
   if safety_keys:assert screen.query_one('#backup-start-restore',Button).disabled
   print('EXPLICIT_PERSONA_SAFETY_SELECTION',len(safety_keys),flush=True)
   screen.query_one('#backup-review-restore',Button).focus();await pilot.press('enter')
   await until(lambda:not screen.query_one('#backup-start-restore',Button).disabled or 'refused' in str(screen.query_one('#backup-restore-preview',Static).render()),'safety review')
   if screen.query_one('#backup-start-restore',Button).disabled:
    text=str(screen.query_one('#backup-restore-preview',Static).render())
    print('CONCRETE_SAFETY_REVIEW_BLOCKER',text,flush=True)
    (Path.home()/'probe-result.json').write_text(json.dumps({'checkpoint':'safety_review','refusal':text}))
    return
   assert set(screen._restore_plan.safety_scope)==safety_keys
   print('FRESH_REPLACEMENT_REVIEWED',flush=True)
   previous_operation=app.recovery_service.current()['operation_id']
   screen.query_one('#backup-start-restore',Button).focus();await pilot.press('enter')
   await awaited(pilot.pause(),'start pause')
   await awaited(asyncio.gather(*(worker.wait() for worker in list(app.workers) if worker.group=='backup-restore-start')),'restore start worker')
   current=app.recovery_service.current()
   if current['kind']!='restore' or current['operation_id']==previous_operation:
    text=str(screen.query_one('#backup-message',Static).render())
    print('CONCRETE_UI_START_BLOCKER',text,flush=True)
    (Path.home()/'probe-result.json').write_text(json.dumps({'checkpoint':'start','refusal':text}))
    return
   state=await settled(app.recovery_service,current['operation_id'],'first replacement')
   print('FRESH_REPLACEMENT_TERMINAL',dict(state),flush=True)
   assert state['state']=='recovery_required',dict(state)
   expected=tuple(state['review_issues'])
   assert expected and all(code.startswith('credential_') for code in expected)
   await until(lambda:len(list(screen.query('.backup-acknowledge-restore-credential')))==len(expected),'omission boxes')
   boxes=list(screen.query('.backup-acknowledge-restore-credential'))
   assert {box.name for box in boxes}==set(expected) and not any(box.value for box in boxes)
   print('OMISSIONS_VISIBLE_UNCHECKED',len(boxes),flush=True)
   screen.query_one('#backup-open-copies',Button).focus();await pilot.press('enter')
   await until(lambda:list(screen.query('.backup-recover-abort')),'abort button')
   screen.query_one('.backup-recover-abort',Button).focus();await pilot.press('enter')
   aborted=await settled(app.recovery_service,app.recovery_service.current()['operation_id'],'abort')
   assert aborted['result']['aborted'],dict(aborted)
   print('ACTUAL_ABORTED_UNTOUCHED',flush=True)
   from Tests.Backup_Recovery.test_f9_replacement_workflow import assert_ordinary_profile_reopens
   await asyncio.to_thread(assert_ordinary_profile_reopens,Path.home(),Path(saved['package']),Path(screen.query_one('#backup-target-config',Input).value),'abort')
   screen.query_one('#backup-open-inspect',Button).focus();await pilot.press('enter')
   for box in boxes:box.value=True
   screen.query_one('#backup-rollback-password',Input).value='test-only-new-safety-password'
   screen.query_one('#backup-rollback-confirm',Input).value='test-only-new-safety-password'
   await pilot.pause()
   screen.query_one('#backup-review-restore',Button).focus();await pilot.press('enter')
   await until(lambda:not screen.query_one('#backup-start-restore',Button).disabled or 'refused' in str(screen.query_one('#backup-restore-preview',Static).render()),'second review')
   if screen.query_one('#backup-start-restore',Button).disabled:
    text=str(screen.query_one('#backup-restore-preview',Static).render())
    print('CONCRETE_NEW_REVIEW_BLOCKER',text,flush=True)
    (Path.home()/'probe-result.json').write_text(json.dumps({'checkpoint':'second_preview','refusal':text}))
    return
   assert set(screen._restore_plan.acknowledged_credential_issues)==set(expected)
   assert set(screen._restore_plan.safety_scope)==safety_keys
   print('ACTUAL_SECOND_REVIEW_ACKNOWLEDGED',flush=True)
   previous_operation=app.recovery_service.current()['operation_id']
   screen.query_one('#backup-start-restore',Button).focus();await pilot.press('enter')
   await awaited(pilot.pause(),'second start pause')
   await awaited(asyncio.gather(*(worker.wait() for worker in list(app.workers) if worker.group=='backup-restore-start')),'second restore start worker')
   current=app.recovery_service.current()
   assert current['kind']=='restore' and current['operation_id']!=previous_operation,dict(current)
   state=await settled(app.recovery_service,current['operation_id'],'second replacement')
   print('SECOND_REPLACEMENT_TERMINAL',dict(state),flush=True)
   result={'state':state['state'],'phase':state['phase'],'issues':list(state['issues']),'review_issues':list(state['review_issues']),'result':dict(state['result'])}
   (Path.home()/'probe-result.json').write_text(json.dumps(result,default=str))
  assert not blocked_attempts(),blocked_attempts()
 try:asyncio.run(mounted())
 finally:
  if stop_loop is not None:stop_loop()
  try:diagnostics.close()
  finally:stop_stacks()
App.run=headless
"""
_MINIMAL_DRIVER = with_progress_wait(_MINIMAL_DRIVER_SOURCE, "fresh-driver-failure.json.log")

_NORMAL_SOURCE = r"""
import builtins,json,os,sys,time,tomllib
from pathlib import Path
from threading import Event
from Tests.network_guard import install,blocked_attempts
install()
import keyring
from keyring.backends.null import Keyring
keyring.set_keyring(Keyring())
import tldw_chatbook
installed=Path(os.environ['TLDW_TEST_INSTALLED_PACKAGE'])
assert Path(tldw_chatbook.__file__).resolve()==installed/'tldw_chatbook'/'__init__.py'
from tldw_chatbook.Backup_Recovery import archive_reader,launcher
from tldw_chatbook.Backup_Recovery.limits import ArchiveLimits
from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService,default_control_root
home=Path.home();selector=Path(os.environ['TLDW_CONFIG_PATH'])
manual=home/'selected-manual-parent';manual.mkdir(mode=0o700)
from tldw_chatbook.Backup_Recovery import bootstrap
assert not bootstrap._records(bootstrap.default_bootstrap_root())[1]
service=RecoveryService(default_control_root())
inspection=service.start_inspection(home/'service.tldw-backup.zip',password=None)
assert service.wait(inspection)['state']=='succeeded'
archive=service.inspection(inspection);doc=archive_reader.verify_sealed(archive)
target=service.preview_backup((selector,),options={})
assert target.complete,target.issues
actual={item.logical_id:item for item in target.items}
source_profile=doc.profile_ids[0]
current_config=next(item for item in target.items if item.owner=='config' and item.path==selector)
current_profile=current_config.logical_id.split(':')[1]
def current_key(key):
 prefix='profile:'+source_profile+':'
 return 'profile:'+current_profile+':'+key[len(prefix):] if key.startswith(prefix) else key
roots={row.logical_id:row for row in doc.directories if row.parent_id is None}
mapping={};deferred={'agents.history','eval.definitions','tts.voices','persona.visual_identity_builtin'}
for index,(key,root) in enumerate(roots.items()):
 members=[row for row in doc.files if row.root_id==key]
 owners={row.owner_id for row in members}
 if owners & deferred:
  mapping[key]=manual/('reviewed-inactive-'+str(index));continue
 if current_key(key) in actual and actual[current_key(key)].path is not None:
  mapping[key]=actual[current_key(key)].path;continue
 choices=set()
 for row in members:
  path=actual[current_key(row.logical_id)].path
  for part in Path(row.relative_path).parts:path=path.parent
  choices.add(path)
 assert len(choices)==1,(key,choices)
 mapping[key]=choices.pop()
profile=doc.profile_ids[0]
config=tomllib.loads(selector.read_text())
name=config.get('general',{}).get('users_name','default_user')
from tldw_chatbook.Backup_Recovery.profile_paths import data_base
mapping[f'profile:{profile}:paths.data_dir']=data_base(config)
print('TARGET_MAPPING',len(mapping),flush=True)
service.close()

import asyncio
#PROGRESS_WAIT#
for module in ('sounddevice','pyaudio'):sys.modules[module]=None
from textual.widgets import Input,Button,Select
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Backup_Recovery import recovery_restart
from tldw_chatbook.Utils import terminal_utils
# F9 opens Kanban since 04233174e6; open Settings by its own shortcut (TASK-41116).
from tldw_chatbook.UI.Navigation.shell_destinations import SHELL_DESTINATION_SHORTCUTS
(home/'probe-mapping.json').write_text(json.dumps({'mapping':{key:str(path) for key,path in mapping.items()},'name':name,'package':str(installed),'test_root':os.environ['TLDW_TEST_ROOT']}))
original_run=TldwCli.run
async def drive(pilot):
 app=pilot.app
 await until(lambda:app._ui_ready,'normal app ready')
 await pilot.press(SHELL_DESTINATION_SHORTCUTS['settings']);await pilot.pause()
 app.screen.query_one('#settings-backup-restore',Button).focus();await pilot.press('enter');await pilot.pause()
 await pilot.click('#backup-open-inspect')
 screen=app.screen
 screen.query_one('#backup-source',Input).value=str(home/'service.tldw-backup.zip')
 await pilot.click('#backup-inspect')
 await until(lambda:screen._inspection_id is not None,'normal inspection')
 screen.query_one('#backup-restore-mode',Select).value='replace'
 screen.query_one('#backup-target-config',Input).value=str(selector)
 await pilot.pause()
 assert screen.query_one('#backup-review-restore',Button).disabled
 print('NORMAL_F9_RESTART_REQUESTED',flush=True)
 screen.query_one('#backup-restart',Button).focus();await pilot.press('enter')
 await until(lambda:not app.is_running,'normal app exit')
def headless(app,*args,**kwargs):
 return original_run(app,headless=True,size=(120,42),auto_pilot=drive)
TldwCli.run=headless
terminal_utils.warm_up_image_protocol=lambda:None
recovery_restart._ENTRY=DRIVER+recovery_restart._ENTRY
sys.argv=['tldw-chatbook']
from tldw_chatbook.cli import main_cli_runner
main_cli_runner()
raise AssertionError('real exec expected')
"""

_NORMAL = with_progress_wait(_NORMAL_SOURCE, "normal-failure.json.log")
_CHILD = "DRIVER=" + repr(_MINIMAL_DRIVER) + "\n" + _NORMAL


@pytest.mark.timeout(_LIMIT, func_only=True)
def test_full_f9_replacement_after_explicit_safety_and_credential_review(
    tmp_path: Path,
    native_package: Path,
    *,
    default_profile: bool = False,
    started: float | None = None,
):
    """``started`` is when the calling test's body began (its limit is shared)."""
    if started is None:
        started = time.monotonic()
    selector = (
        tmp_path / "home" / ".config" / "tldw_cli" / "config.toml"
        if default_profile else tmp_path / "config" / "config.toml"
    )
    seed = _SEED
    if default_profile:
        seed = (
            "import os\nfrom pathlib import Path\n"
            "selected=Path.home()/'.config'/'tldw_cli'/'config.toml'\n"
            "selected.parent.mkdir(mode=0o700,parents=True,exist_ok=True)\n"
            "os.environ['TLDW_CONFIG_PATH']=str(selected)\n"
            + seed
        )
    _run(
        tmp_path,
        "service",
        "backup",
        script=seed,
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
    log = tmp_path / "f9-child.log"
    deadline = started + _LIMIT - 30
    with log.open("w") as output:
        process = subprocess.Popen(
            [sys.executable, "-X", "faulthandler", "-c", _CHILD],
            cwd=tmp_path,
            env=env,
            stdout=output,
            stderr=output,
            text=True,
        )
        # Includes normal-app restart, omission review, and native replacement.
        # TASK-43760: stopped on no CPU use in its process tree (_IDLE s), or at
        # what is left of the test body's limit less 30 s; the child's own
        # waits (progress_wait.py) fail a hang first. On Windows the product
        # re-execs this process, so the receipt below follows it.
        try:
            returncode = _wait_while_busy(
                process,
                idle=_IDLE,
                timeout=max(1.0, deadline - time.monotonic()),
            )
        except subprocess.TimeoutExpired as error:
            pytest.fail(f"f9 child stopped: {error}\n{log.read_text()[-8000:]}")
        if sys.platform == "win32" and returncode == 0:
            fresh_code = wait_for_restart(
                tmp_path / "home" / "restart-process.json", deadline
            )
            assert fresh_code in (None, 0), log.read_text()[-8000:]
    assert returncode == 0, log.read_text()[-8000:]
    state = json.loads((tmp_path / "home" / "probe-result.json").read_text())
    assert (
        state.get("state"),
        state.get("phase"),
        state.get("result", {}).get("restoration_validated"),
    ) == ("succeeded", "restoration_validated", True), state
    assert_ordinary_profile_reopens(
        tmp_path / "home", native_package, selector, "replacement",
        max(1.0, deadline - time.monotonic()),
    )
