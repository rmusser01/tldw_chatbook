"""First-run note creation must leave the installed app ready for live backup."""

import ast
import json
from pathlib import Path

import pytest

from Tests.Backup_Recovery.native_package import (
    native_package as native_package,  # noqa: PLC0414
)
from Tests.Backup_Recovery.test_home_citation_retirement import _run

_FIRST_NOTE = r'''
import asyncio,json,os,sqlite3,sys,threading,zipfile
from contextlib import closing
from pathlib import Path
from Tests.network_guard import install,blocked_attempts
install()
for name in ('sounddevice','pyaudio'):sys.modules[name]=None
import keyring
from keyring.backends.null import Keyring
keyring.set_keyring(Keyring())
assert not Path(os.environ['TLDW_CONFIG_PATH']).exists()
from tldw_chatbook.app import TldwCli
from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import FirstRunSetupWizard,SetupWizardContainer
from tldw_chatbook.UI.Screens.backup_restore_screen import BackupRestoreScreen
from tldw_chatbook.Backup_Recovery import storage_admission as storage,participants
from textual.widgets import Button,Input,Select,Static
from Tests.Backup_Recovery.thread_diagnostics import observe_threads,observe_recovery_failures,_write
import tldw_chatbook
assert Path(tldw_chatbook.__file__).resolve()==Path(os.environ['TLDW_TEST_INSTALLED_PACKAGE'])/'tldw_chatbook'/'__init__.py'
records=[]
def record(label,value):
 if len(records)>=32:return
 records.append({'label':label,'value':value})
 try:_write(Path.home()/'first-note-state.json.log',records)
 except OSError:pass
# 60 s keeps one stalled wait's own TimeoutError inside _run's 180 s and pytest's 300 s.
async def until(predicate,seconds=60):
 async with asyncio.timeout(seconds):
  while not predicate():await asyncio.sleep(.05)
async def main():
 app=TldwCli()
 async def no_local_discovery(_config):return ()
 app.console_local_server_discovery=no_local_discovery
 stop_stacks=observe_threads(Path.home()/'first-note-stacks.json.log',interval=30)
 stop_failures=observe_recovery_failures(Path.home()/'first-note-failures.json.log')
 try:
  async with app.run_test(size=(160,50)) as pilot:
   await until(lambda:isinstance(app.screen,FirstRunSetupWizard) and bool(app.screen.query(SetupWizardContainer)),90)
   wizard=app.screen
   container=wizard.query_one(SetupWizardContainer)
   record('wizard_ready',True)
   for step_id in ('provider','model','voice','protect-keys','summary'):
    await pilot.press('ctrl+n')
    await until(lambda:container.steps[container.current_step].config.id==step_id)
   button=wizard.query_one('#setup-exit-library-notes',Button)
   button.scroll_visible(animate=False);await pilot.pause()
   button.focus();await pilot.press('enter')
   await until(lambda:bool(app.screen.query('#library-notes-create-blank')))
   record('blank_note_available',True)
   button=app.screen.query_one('#library-notes-create-blank',Button)
   button.scroll_visible(animate=False);await pilot.pause()
   record('blank_note_request_started',True)
   # TASK-45331: the notes canvas recomposes from background work, so a
   # focus()-then-Enter could land on a removed button and open nothing (CI
   # runs 47692304665 and 47790030458 timed out at 30 and 60 s). A click
   # resolves the button when it lands; a lost or refused press fails here.
   await pilot.click('#library-notes-create-blank')
   notes=app.screen._notes_state
   try:await until(lambda:notes.create_counter>0)
   except TimeoutError:raise AssertionError(('blank note press started no create',{'fenced':app.screen._library_notes_mutation_fenced(),'running':notes.create_running})) from None
   record('blank_note_request_finished',True)
   try:await until(lambda:bool(app.screen.query('#library-note-title')))
   except TimeoutError:raise AssertionError(('a started create opened no editor',{'screen':type(app.screen).__name__,'running':notes.create_running,'status':notes.create_status,'fenced':getattr(app.screen,'_library_notes_mutation_fenced',lambda:None)()})) from None
   record('note_editor_ready',True)
   app.screen.query_one('#library-note-title',Input).focus()
   await pilot.press('home','ctrl+k',*'First note live backup')
   # Keywords sits between title and body on the Tab ring (#2702): focus the body itself.
   app.screen.query_one('#library-note-body').focus()
   await pilot.press(*'First note native value.','escape')
   await until(lambda:not app.screen.query('#library-note-body'))
   # A real user can spend longer than the Home cache TTL in setup.
   # Exercise that same refresh deterministically before leaving Library.
   adapter=app.home_active_work_adapter
   adapter._active_work_cache_at=0
   assert await adapter.refresh_active_work_cache_async()
   with storage._lock:
    retained=[{'owner':p.owner_id,'thread':l.resource_thread.name} for p in tuple(participants._installed_repositories) for l in tuple(p.connections.values()) if p.owner_id=='notifications.client' and l.resource_thread is not threading.main_thread()]
   record('post_home_refresh',retained)
   assert not retained,retained
   if sys.argv[2]=='handoff':
    from tldw_chatbook.Widgets.Library.library_note_work_pane import LibraryNoteWorkPane
    from tldw_chatbook.Backup_Recovery.runtime_maintenance import RuntimeMaintenance
    pane=app.screen.query_one(LibraryNoteWorkPane)
    assert pane.mode=='list' and pane.query('#library-note-work-empty')
    saved=app.chachanotes_db.get_note_by_title('First note live backup')
    assert saved and saved['content']=='First note native value.'
    assert not RuntimeMaintenance(app).unsaved_editors()
    # Match the CLI's advertised restart capability; use the real guarded
    # shutdown, stopping at its request receipt before the external CLI exec.
    app._recovery_restart_available=True
    await pilot.press('ctrl+p',*'backup','enter')
    await until(lambda:isinstance(app.screen,BackupRestoreScreen))
    screen=app.screen
    screen.query_one('#backup-open-inspect',Button).focus();await pilot.press('enter')
    from Tests.Backup_Recovery.test_restore_plan import sealed
    archive=sealed(Path.home())
    screen.query_one('#backup-source',Input).value=str(archive.path)
    screen.query_one('#backup-inspect',Button).focus();await pilot.press('enter')
    await until(lambda:screen._inspection_id is not None,60)
    screen.query_one('#backup-restore-mode',Select).value='replace'
    await pilot.pause()
    button=screen.query_one('#backup-restart',Button)
    button.scroll_visible(animate=False);await pilot.pause()
    button.focus();await pilot.press('enter')
    await until(lambda:getattr(app,'_recovery_restart_request',None) is not None,60)
    assert app._shutting_down
    assert app._recovery_restart_request.target_config==Path(os.environ['TLDW_CONFIG_PATH'])
    record('saved_note_recovery_handoff',True)
    return
   await pilot.press('f4','ctrl+p',*'backup','enter')
   await until(lambda:isinstance(app.screen,BackupRestoreScreen))
   screen=app.screen
   screen.query_one('#backup-open-create',Button).focus();await pilot.press('enter')
   screen.query_one('#backup-destination',Input).value=str(Path.home()/'first-note.tldw-backup.zip')
   screen.query_one('#backup-review',Button).focus();await pilot.press('enter')
   await until(lambda:'Complete coverage' in str(screen.query_one('#backup-coverage',Static).render()),60)
   record('complete_review',True)
   screen.query_one('#backup-create',Button).focus();await pilot.press('enter')
   await until(lambda:(state:=app.recovery_service.current()) is not None and state['kind']=='backup' and state['state']!='running',100)
   state=app.recovery_service.current()
   with storage._lock:
    record('terminal',{'state':state['state'],'phase':state['phase'],'issues':list(state['issues']),'pending':len(storage._pending_acquisitions),'operations':len(storage._operations),'raw':len(storage._raw_operations),'leases':[{'owner':p.owner_id,'thread':l.resource_thread.name} for p in tuple(participants._installed_repositories) for l in tuple(p.connections.values())]})
   assert state['state']=='succeeded',dict(state)
   archive_path=Path.home()/'first-note.tldw-backup.zip'
   with zipfile.ZipFile(archive_path) as archived:
    manifest=json.loads(archived.read('manifest.json'))
    row=next(row for row in manifest['files'] if row['owner_id']=='db.chachanotes.primary')
    database_copy=Path.home()/'archived-notes.db'
    database_copy.write_bytes(archived.read(row['payload']))
   with closing(sqlite3.connect(f'file:{database_copy}?mode=ro',uri=True)) as database:
    saved=database.execute('SELECT id,title,content FROM Notes WHERE title=?',('First note live backup',)).fetchone()
   assert saved and saved[2]=='First note native value.',saved
   assert app.chachanotes_db.get_note_by_id(saved[0])['content']==saved[2]
   record('saved_note_readback',True)
   # The setup model step discovers local providers; the network guard
   # blocks those probes, as it does all other network access.
   record('blocked_network_attempt_count',len(blocked_attempts()))
 finally:
  if getattr(app,'_recovery_service',None) is not None:await asyncio.to_thread(app.recovery_service.close)
  stop_failures();stop_stacks()
asyncio.run(main())
print('retired and reopened')
'''


def test_first_run_note_creation_can_capture_live_backup(tmp_path, native_package):
    _run(tmp_path, 'note', 'backup', script=_FIRST_NOTE, timeout=180,
         installed_package=native_package)


def test_saved_closed_library_note_can_handoff_to_recovery(tmp_path, native_package):
    _run(tmp_path, 'note', 'handoff', script=_FIRST_NOTE, timeout=180,
         installed_package=native_package)


def _diagnostic_recorder(tmp_path, monkeypatch):
    from Tests.Backup_Recovery.thread_diagnostics import _write

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    function = next(
        node for node in ast.parse(_FIRST_NOTE).body
        if isinstance(node, ast.FunctionDef) and node.name == "record"
    )
    namespace = {"Path": Path, "json": json, "_write": _write, "records": []}
    # Execute only this file's fixed recorder, without importing the child app.
    exec(compile(ast.Module(body=[function], type_ignores=[]), __file__, "exec"), namespace)  # noqa: S102  # nosec B102
    return namespace["record"]


def test_first_note_diagnostics_are_collected_and_bounded(tmp_path, monkeypatch):
    from Tests.Backup_Recovery.run_platform_product import _collect_safe_logs

    private = tmp_path / "private"
    home = private / "product-pytest" / "fixture" / "home"
    home.mkdir(parents=True)
    record = _diagnostic_recorder(home, monkeypatch)
    for _ in range(40):
        record("blank_note_requested", True)
    artifacts = tmp_path / "artifacts"
    assert _collect_safe_logs(private, artifacts) == 1
    log = next(artifacts.rglob("first-note-state.json.log"))
    rows = json.loads(log.read_text())
    assert rows == [{"label": "blank_note_requested", "value": True}] * 32


def test_first_note_diagnostic_io_cannot_replace_original_error(tmp_path, monkeypatch):
    import os

    record = _diagnostic_recorder(tmp_path, monkeypatch)

    def failed(*args, **kwargs):
        raise OSError("synthetic diagnostic write failure")

    monkeypatch.setattr(Path, "open", failed)
    monkeypatch.setattr(os, "open", failed)
    original = RuntimeError("synthetic original callback failure")
    with pytest.raises(RuntimeError) as caught:
        try:
            raise original
        finally:
            record("blank_note_requested", True)
    assert caught.value is original
